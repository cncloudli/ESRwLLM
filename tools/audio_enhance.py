# -*- coding: utf-8 -*-
"""
Speech-gated gain for ASR input.

Why
---
Whisper's log-mel frontend applies no per-file loudness normalisation, so a
quiet speech track enters the network far below the level whisper was trained
on.  A whole-file peak/RMS normalisation is the wrong fix on videos with music:
the music sets the peak, the gain is spent on it, and pushing the mix to full
scale clips.

This module boosts *speech only*:

* frames where YAMNet reports music and no concurrent speech keep gain = 1.0 —
  they are left untouched (apart from the ~50 ms crossfade at the boundary
  where the gain resumes);
* the speech level is estimated per 30 s block, so a file whose level drifts
  (quiet intro, louder later) is brought to a consistent level instead of one
  compromise value; the block gains are interpolated and smoothed, so there is
  no pumping;
* a per-frame peak guard caps the gain wherever the mix is already loud, so no
  hard clipping is ever applied; a residual smoothing overshoot is handled by
  scaling the whole waveform down (see Limits);
* the gain curve is faded over ~50 ms at mask edges.

Limits: a time-domain gain cannot separate speech *over* music — inside an
overlap the gain raises both, so SNR there is unchanged.  Overlap regions are
safe but neutral; real separation would need a source-separation model.  After
smoothing, if the peak still exceeds 1.0, the entire waveform (music-only
frames included) is scaled down proportionally instead of being clipped.

Public API: :func:`enhance_speech`.
"""

import numpy as np

SR = 16000

HOP_S = 0.010            # gain-curve frame hop (seconds)
TARGET_DBFS = -20.0      # speech RMS target
MAX_BOOST_DB = 12.0      # never boost more than this
PEAK_CEIL = 0.95         # linear peak ceiling (~ -0.45 dBFS)
MASK_PAD = 0.25          # dilate the speech mask by this (seconds)
MUSIC_GUARD = 0.35       # shrink YAMNet music regions by this (seconds)
FADE_S = 0.05            # gain fade at mask edges
MIN_GAIN_DB = 0.5        # below this the file is treated as already on target

BLOCK_S = 30.0           # speech-level estimation block (seconds)
SMOOTH_S = 3.0           # gain-curve smoothing (seconds)
MIN_VOICED_S = 0.5       # minimum voiced audio required to trust a block

_YAMNET_SPEECH_GATE = 0.15   # YAMNet speech score counted as speech evidence
_MUSIC_LEVEL_MAX = 0.35      # gate frames above this music score are not used
                             # to estimate the speech level (mixture-dominated)
_PAUSE_DROP_DB = 25.0        # frames this far below loud speech are pauses


# ── Frame statistics ────────────────────────────────────────────────────────

def _frame_stats(audio, sr, hop_s):
    """Per-frame RMS and absolute peak on a ``hop_s`` grid.

    Computed in 60 s chunks so memory stays flat on long files (the hop becomes
    ``(n / hop)`` float64 arrays, not ``n x hop`` frame matrices).
    """
    hop = max(1, int(round(hop_s * sr)))
    n = len(audio)
    nb = (n + hop - 1) // hop
    rms = np.zeros(nb, dtype=np.float64)
    peak = np.zeros(nb, dtype=np.float64)

    chunk = sr * 60
    for start in range(0, n, chunk):
        seg = audio[start:start + chunk]
        pad = (-len(seg)) % hop
        if pad:
            seg = np.pad(seg, (0, pad))
        blocks = seg.reshape(-1, hop)
        i0 = start // hop
        i1 = i0 + len(blocks)
        rms[i0:i1] = np.sqrt(np.mean(np.square(blocks, dtype=np.float64), axis=1))
        peak[i0:i1] = np.max(np.abs(blocks), axis=1)
    return rms, peak, hop


# ── Region helpers ──────────────────────────────────────────────────────────

def _expand(regions, pad):
    """Grow every ``(start, end)`` interval by ``pad`` seconds."""
    return [(max(0.0, a - pad), b + pad) for a, b in regions or ()]


def _shrink(regions, pad):
    """Shrink every interval by ``pad`` seconds; drop intervals that vanish."""
    out = []
    for a, b in regions or ():
        if b - a > 2.0 * pad:
            out.append((a + pad, b - pad))
    return out


def _region_mask(times, regions, hop_s):
    """Boolean mask of frames whose time falls inside any interval."""
    mask = np.zeros(len(times), dtype=bool)
    for a, b in regions or ():
        i0 = max(0, int(np.floor(a / hop_s)))
        i1 = min(len(times), int(np.ceil(b / hop_s)))
        if i1 > i0:
            mask[i0:i1] = True
    return mask


def _dilate_mask(mask, k):
    """Grow a boolean mask by ``k`` frames on both sides."""
    if k <= 0 or not mask.any():
        return mask
    padded = np.pad(mask.astype(np.int32), (k, k), mode="edge")
    grown = np.convolve(padded, np.ones(2 * k + 1, dtype=np.int32), mode="same")
    return grown[k:k + len(mask)] > 0


# ── Speech level / gain ─────────────────────────────────────────────────────

def _voiced_db(vals, hop_s):
    """Speech-level estimate (dBFS) from frame levels, or ``None``.

    Frames far below the loud ones are pauses inside the mask and must not pull
    the estimate down.
    """
    if vals.size * hop_s < MIN_VOICED_S:
        return None
    loud_ref = float(np.percentile(vals, 90))
    voiced = vals[vals > loud_ref - _PAUSE_DROP_DB]
    if voiced.size == 0:
        return None
    return float(10.0 * np.log10(np.mean(10.0 ** (voiced / 10.0)) + 1e-12))


def _block_gain_db(db, level_mask, hop_s, target_dbfs, max_boost_db):
    """Per-frame gain curve from per-block speech levels.

    Each block's gain applies to that block; blocks without enough voiced audio
    are filled by linear interpolation over the block index, then the curve is
    smoothed over ``SMOOTH_S`` seconds (so level changes cross-fade instead of
    stepping).  Returns ``(frame_gain_db, block_gains_db, n_valid)``, or
    ``(None, ...)`` when no block has a usable estimate.
    """
    n = len(db)
    if n == 0:
        return None, np.array([]), 0
    block_idx = (np.arange(n) * hop_s / BLOCK_S).astype(np.int64)
    n_blocks = int(block_idx[-1]) + 1
    gains = np.full(n_blocks, np.nan)

    for b in range(n_blocks):
        sel = level_mask & (block_idx == b)
        if not sel.any():
            continue
        level = _voiced_db(db[sel], hop_s)
        if level is None:
            continue
        gains[b] = float(np.clip(target_dbfs - level, 0.0, max_boost_db))

    valid = ~np.isnan(gains)
    n_valid = int(valid.sum())
    if n_valid == 0:
        return None, gains, 0

    idx = np.arange(n_blocks)
    gains = np.interp(idx, idx[valid], gains[valid])
    return gains[block_idx], gains, n_valid


def _smooth(gain_db, hop_s):
    """Hann moving average of the gain curve (``SMOOTH_S`` seconds)."""
    if SMOOTH_S <= 0:
        return gain_db
    k = int(round(SMOOTH_S / hop_s))
    if k % 2 == 0:
        k += 1
    if k <= 1:
        return gain_db
    kernel = np.hanning(k)
    kernel /= kernel.sum()
    pad = k // 2
    padded = np.pad(gain_db, (pad, pad), mode="edge")
    return np.convolve(padded, kernel, mode="same")[pad:pad + len(gain_db)]


def _abs_peak(audio, chunk):
    """Max absolute sample, computed in chunks (no full-length temporary)."""
    peak = 0.0
    for start in range(0, len(audio), chunk):
        seg = audio[start:start + chunk]
        if seg.size:
            peak = max(peak, float(np.abs(seg).max()))
    return peak


# ── Main entry point ────────────────────────────────────────────────────────

def enhance_speech(audio, sr=SR, speech_regions=None, music_regions=None,
                   yamnet=None, target_dbfs=TARGET_DBFS,
                   max_boost_db=MAX_BOOST_DB, hop_s=HOP_S, inplace=False):
    """Return ``(out_audio, stats)`` with speech boosted and music untouched.

    Parameters
    ----------
    audio : np.ndarray
        Mono float waveform (``load_audio`` output).
    speech_regions : list[(start, end)] | None
        Precise speech intervals (Silero VAD).  Dilated by ``MASK_PAD``.
    music_regions : list[(start, end)] | None
        YAMNet music-only regions (no concurrent speech).  Shrunk by
        ``MUSIC_GUARD`` before gating, and never boosted.
    yamnet : YamNetScan | None
        Supplies frame-level speech scores as additional speech evidence.
    inplace : bool
        Apply the gain directly to *audio* instead of copying it first.  Saves
        a full-length buffer (641 MB for a 3-hour file); the input array is
        modified and returned, so the caller must not need the original
        samples afterwards.
    """
    audio = np.asarray(audio, dtype=np.float32)
    inplace = bool(inplace and audio.flags.writeable)
    stats = {
        "gain_db": 0.0, "gain_min_db": 0.0, "gain_max_db": 0.0,
        "speech_dbfs": float("nan"), "target_dbfs": target_dbfs,
        "max_boost_db": max_boost_db,
        "speech_pct": 0.0, "music_pct": 0.0, "capped_pct": 0.0,
        "blocks_valid": 0, "blocks_total": 0,
        "peak_before": 0.0, "peak_after": 0.0,
        "trimmed": False, "skipped": None,
    }
    if audio.size == 0:
        stats["skipped"] = "empty audio"
        return audio, stats

    rms, peak, hop = _frame_stats(audio, sr, hop_s)
    hop_s = hop / float(sr)
    # Per-block maxima cover every sample, so this is the global peak without
    # materialising a full-length |audio| array.
    stats["peak_before"] = float(peak.max()) if peak.size else 0.0
    stats["peak_after"] = stats["peak_before"]
    times = np.arange(len(rms)) * hop_s
    db = 20.0 * np.log10(np.maximum(rms, 1e-9))

    # Music-only frames: never boosted.  The regions are shrunk by MUSIC_GUARD
    # because YAMNet's 0.48 s frames can over-extend into a speech onset; the
    # guard strip is re-gated as music unless YAMNet still hears speech there,
    # so a music tail is not boosted just because it sits at the boundary.
    music_full = _region_mask(times, music_regions, hop_s)
    music_mask = _region_mask(times, _shrink(music_regions, MUSIC_GUARD), hop_s)

    # Speech evidence: precise VAD intervals ∪ coarse YAMNet speech frames.
    speech_mask = _region_mask(times, _expand(speech_regions, MASK_PAD), hop_s)
    music_score = None
    speech_score = None
    if yamnet is not None:
        try:
            y_hop, speech_s, music_s = yamnet.frame_scores()
            if y_hop > 0 and len(speech_s):
                idx = np.clip((times / y_hop).astype(np.int64), 0, len(speech_s) - 1)
                speech_score = speech_s[idx]
                music_score = music_s[idx]
                speech_mask |= speech_score >= _YAMNET_SPEECH_GATE
                speech_mask = _dilate_mask(
                    speech_mask, int(round(MASK_PAD / hop_s)))
                strip = music_full & ~music_mask
                music_mask = music_mask | (strip & (speech_score < _YAMNET_SPEECH_GATE))
        except Exception:  # pragma: no cover - defensive, scan is optional
            pass

    gate = speech_mask & ~music_mask
    stats["music_pct"] = 100.0 * float(music_mask.mean()) if len(music_mask) else 0.0
    stats["speech_pct"] = 100.0 * float(gate.mean()) if len(gate) else 0.0
    if not gate.any():
        stats["skipped"] = "no speech evidence"
        return audio, stats

    # Level-estimation frames: gate frames with a low music score when enough
    # exist (where speech sits under loud music the frame energy is the mixture,
    # and a mixture estimate would keep the gain at zero).
    level_mask = gate
    if music_score is not None:
        clean = gate & (music_score < _MUSIC_LEVEL_MAX)
        if clean.sum() >= max(1, int(0.05 * gate.sum())):
            level_mask = clean

    # Global estimate, used for the log only.
    speech_dbfs = _voiced_db(db[level_mask], hop_s)
    if speech_dbfs is None:
        stats["skipped"] = "no voiced frames"
        return audio, stats
    stats["speech_dbfs"] = speech_dbfs

    frame_gain, block_gains, n_valid = _block_gain_db(
        db, level_mask, hop_s, target_dbfs, max_boost_db)
    stats["blocks_total"] = len(block_gains)
    stats["blocks_valid"] = n_valid
    if frame_gain is None:
        stats["skipped"] = "no voiced frames"
        return audio, stats
    frame_gain = _smooth(frame_gain, hop_s)

    applied = frame_gain[gate]
    gain_max = float(applied.max()) if applied.size else 0.0
    gain_min = float(applied.min()) if applied.size else 0.0
    stats["gain_db"] = gain_max
    stats["gain_min_db"] = gain_min
    stats["gain_max_db"] = gain_max
    if gain_max < MIN_GAIN_DB:
        stats["skipped"] = "speech already at target"
        return audio, stats

    # Per-frame peak guard: never push a frame's peak past PEAK_CEIL.
    fade = max(1, int(round(FADE_S / hop_s)))
    room_db = 20.0 * np.log10(PEAK_CEIL / np.maximum(peak, 1e-9))
    gain = np.where(gate, np.minimum(frame_gain, np.maximum(room_db, 0.0)), 0.0)
    stats["capped_pct"] = 100.0 * float(
        np.mean(gate & (room_db < frame_gain))) if len(gate) else 0.0

    # Smooth the *linear* gain (a moving average in dB under-smooths small
    # values) and fade the edges; pad with the edge value so the first/last
    # frames are not pulled toward zero.
    gain_lin = 10.0 ** (gain / 20.0)
    kernel = np.hanning(2 * fade + 1)
    kernel /= kernel.sum()
    padded = np.pad(gain_lin, (fade, fade), mode="edge")
    gain_lin = np.convolve(padded, kernel, mode="same")[fade:fade + len(gain_lin)]

    # Re-apply the guard against the *local* peak maximum: the fade between a
    # quiet frame and an adjacent loud one can lift the loud one past the
    # ceiling even though every per-frame gain was individually legal.
    local_peak = peak.copy()
    for k in range(1, fade + 1):
        local_peak[k:] = np.maximum(local_peak[k:], peak[:-k])
        local_peak[:-k] = np.maximum(local_peak[:-k], peak[k:])
    room_lin = np.maximum(PEAK_CEIL / np.maximum(local_peak, 1e-9), 1.0)
    gain_lin = np.where(gain_lin > 1.0,
                        np.minimum(gain_lin, room_lin), gain_lin)

    # Apply in chunks: repeating the whole gain curve to sample resolution
    # would allocate a second full-length array (long files only), so each
    # 60 s chunk repeats just its own slice.  ``inplace`` reuses the input
    # buffer and avoids the second full-length array entirely.
    out = audio if inplace else audio.copy()
    chunk = sr * 60
    peak_after = 0.0
    for start in range(0, len(out), chunk):
        i0 = start // hop
        i1 = min(len(gain_lin), i0 + (chunk + hop - 1) // hop)
        g = np.repeat(gain_lin[i0:i1].astype(np.float32), hop)
        seg = out[start:start + len(g)]
        seg *= g[:len(seg)]
        if seg.size:
            peak_after = max(peak_after, float(np.abs(seg).max()))

    if peak_after > 1.0:
        # The guard works per frame; a smoothing overshoot is still possible, so
        # trim globally instead of clipping (which would distort).
        out /= peak_after
        stats["trimmed"] = True
        peak_after = _abs_peak(out, chunk)
    stats["peak_after"] = peak_after
    return out, stats
