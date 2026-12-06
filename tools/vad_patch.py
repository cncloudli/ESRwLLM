# -*- coding: utf-8 -*-
"""
Gap-aware + music-aware ``merge_chunks`` monkey-patch for whisperx.

Problem
-------
whisperx's ``Vad.merge_chunks`` merges VAD sub-segments greedily by length
(only cutting when the accumulated span exceeds ``chunk_size``).  On videos
with music between speech, a long music stretch can get packed together with
the surrounding speech into one ~28 s block, collapsing word timestamps to the
block start (SRT offsets) and producing music-hallucinated words.

Fix
---
Replace ``Vad.merge_chunks`` with a data-driven cutter.  A chunk is cut when:

* the gap exceeds the adaptive high cut line
  ``H = max(min_gap, 1.5 × median(all inter-subsegment gaps))``, or
* the gap is in ``(min_gap, H]`` and an adjacent sub-segment is very short
  (protects short utterances from being swallowed by a long window), or
* a YAMNet music region starts strictly inside a gap > 0.8 s (real content
  boundary), or
* a substantial music region (≥ 2 s) lies strictly inside the accumulated
  chunk and the next sub-segment crosses its end (cut at the music end).

``chunk_size`` remains an upper cap: a cap-forced cut overlaps the next window
back by ``_OVERLAP`` seconds so whisper re-decodes the dropped tail at its
reliable window start.  Both ``Silero`` and ``Pyannote`` subclasses delegate
to ``Vad.merge_chunks``, so this single patch covers both VAD paths.

Side effects consumed downstream:

* ``_OVERLAPS`` → ``tools.extract.dedup_overlap_words``
* ``_RETRIES`` (main + extended twin windows) →
  ``tools.extract.resolve_retry_segments`` / ``dedup_seam_words``
* ``_RECOVERIES`` (YAMNet speech evidence outside every merged window) →
  ``tools.extract.dedup_recovery_words``

Import this module **before** calling ``model.transcribe()`` (it patches the
class attribute at import time).
"""

from statistics import median

import numpy as np

from whisperx.vads.vad import Vad

# ── Configurable knobs ──────────────────────────────────────────────────────
# Cut hierarchy (per-video adaptive, to de-sensitize fixed thresholds):
#   * gap > H            → definite cut.  H = max(_MIN_GAP, _MULT × median of
#     all inter-subsegment gaps), so the cut line follows each video's natural
#     pause rhythm instead of sitting on a fixed value inside the densest part
#     of the gap distribution.
#   * gap in (_MIN_GAP, H] AND the adjacent subsegment is very short → cut.
#     Merging a short isolated subsegment into a longer window makes whisper
#     drop it (a short utterance is the first casualty of an over-long window).
#     Cutting is always the safe direction — this safeguard only *keeps* cuts,
#     never adds merges.
#   * gap > _LOW_GAP AND a YAMNet music region starts inside the gap → cut
#     (a music boundary is a real content boundary; the floor guards against
#     YAMNet's 0.48 s hop placing a boundary inside ~0-gap mid-speech).
#   * anything else → no cut; the cap (chunk_size) + _EXTEND_* gating decides.
_MIN_GAP = 2.0          # floor for H (seconds); also the "base" cut threshold
_MULT = 1.5             # H = max(_MIN_GAP, _MULT × median(gap))
_LOW_GAP = 0.8          # below this never cut (music floor / hysteresis low side)
_SHORT_SUB = 3.0        # ambiguous-band gap with an adjacent subsegment shorter
                        #   than this is cut anyway (protect short utterances)
_MUSIC = None           # list[(start, end)] of YAMNet music regions
_MUSIC_CUT_MIN = 2.0    # only cut at music regions longer than this (brief blips
                        #   stay inside the chunk; cutting at them over-fragments)
_OVERLAP = 2.0          # seconds the next window extends back into a cap-cut chunk,
                        #   so whisper re-decodes the dropped tail at its window START
                        #   (where it is reliable).  Only applied at cap-forced
                        #   mid-sentence cuts — the ones that drop window-tail words.
_OVERLAPS = []          # list[(start, end)] overlap regions created this run
                        #   (consumed by tools.extract.dedup_overlap_words)
# ── Island lead-in recovery (retry-and-keep) ──────────────────────────────
# A window that starts at a short speech island over/after music clips the
# island's leading words (Silero VAD lags the music-masked onset).  For such
# candidate windows the merge also emits an *extended* twin window starting
# ``_RETRY_LEAD`` earlier, so the masked audio enters the decode.  whisperx
# decodes both; ``resolve_retry_segments`` keeps the extended decode only when
# it is a token-superset that recovered extra leading words — a dead-band
# lead-in that *drops* words is discarded, so the mechanism never regresses.
_RETRY_LEAD = 1.2        # seconds the extended window starts before the island
_RETRY_GAP_MIN = 1.0     # candidate: preceding gap must exceed this (isolated island)
_RETRY_MUSIC_AFTER = 1.0 # candidate: island starts inside music, or ≤ this after music ends
_RETRY_MAX_WIN = 29.8    # extended window must stay under whisper's 30 s mel window
_RETRIES = []            # list[(main_start, main_end, ext_start, ext_end)]

# ── VAD-gap recovery (second decode pass over VAD-missed speech) ────────────
# Silero is precise but recalls poorly on dialogue buried in music/SFX: on a
# music-heavy film it can leave a third of the spoken words outside every
# decode window.  whisper itself decodes those spans fine, so the fix is to
# give it the audio: windows are emitted for frames where a second, independent
# detector (YAMNet AudioSet speech classes) hears speech that no decode window
# covers.  Acceptance is left to the existing Layer-2 filter, so the entry gate
# can be recall-oriented (wide) while the exit gate stays precision-oriented.
#
# whisperx assigns each window's own bounds to the segment it produces, so a
# recovery window must stay short — otherwise one segment spans the whole
# window and wav2vec2 smears the word timestamps.
_RECOVER_ENABLED = True
_RECOVER_SPEECH_THR = 0.15   # YAMNet speech-class score that marks a frame
_RECOVER_MIN_DUR = 0.48      # shortest candidate run (one YAMNet frame)
_RECOVER_SHORT_PEAK = 0.35   # single-frame runs need this peak score
_RECOVER_PAD = 0.40          # context kept around a candidate run
_RECOVER_BRIDGE = 1.2        # merge candidates closer than this
_RECOVER_MAX_WIN = 10.0      # per-window cap (one segment per window)
_RECOVER_MAX_PCT = 30.0      # total recovery audio, % of the file
_RECOVER_COVER_PAD = 0.25    # a decode window covers ± this for candidate tests
_SCAN = None                 # YamNetScan supplying frame-level speech scores
_RECOVERIES = []             # list[(start, end)] recovery windows this run


def set_min_gap(value):
    """Set the floor for the adaptive gap cut line ``H`` (seconds).

    The actual cut line is ``max(value, _MULT × median(inter-subsegment
    gaps))``; ``value`` is not itself a hard per-gap threshold.
    """
    global _MIN_GAP
    _MIN_GAP = float(value)


def set_music_regions(regions):
    """Provide YAMNet music regions to reinforce chunk boundaries.

    ``regions`` is an iterable of ``(start, end)`` tuples.  Passing ``None``
    disables the music reinforcement.
    """
    global _MUSIC
    _MUSIC = list(regions) if regions is not None else None


def get_overlap_regions():
    """Overlap decode regions created by the last merge (for word dedup).

    Each element is ``(start, end)``: audio that whisper decoded in *two*
    consecutive windows (a cap-cut chunk and the window that overlaps it to
    recover the dropped tail).  ``tools.extract.dedup_overlap_words`` uses this
    to drop the duplicated words without touching genuine repeats elsewhere.
    """
    return list(_OVERLAPS)


def get_retry_windows():
    """(main_start, main_end, ext_start, ext_end) pairs of overlapping windows
    emitted for island lead-in recovery (consumed by
    tools.extract.resolve_retry_segments)."""
    return list(_RETRIES)


def set_speech_scan(scan):
    """Provide the YAMNet scan used to locate VAD-missed speech.

    ``scan`` is a :class:`tools.music_detect.YamNetScan` (one pass over the same
    waveform).  ``None`` disables gap recovery.  Call before ``model.transcribe``
    — ``merge_chunks`` runs inside it.
    """
    global _SCAN
    _SCAN = scan


def set_recover_options(enabled=True):
    """Enable or disable VAD-gap recovery.

    The thresholds (``_RECOVER_SPEECH_THR``, ``_RECOVER_MAX_PCT`` and the
    window-shaping constants above) are hard-coded tuning values, not user
    settings.
    """
    global _RECOVER_ENABLED
    _RECOVER_ENABLED = bool(enabled)


def get_recovery_windows():
    """``[(start, end)]`` windows added for VAD-missed speech this run.

    Consumed by ``scripts/transcribe.py`` to tell recovery segments apart from
    the primary decode (they must not influence the adaptive confidence
    thresholds, and their words need overlap dedup).
    """
    return list(_RECOVERIES)


def _recovery_windows(merged):
    """Decode windows for YAMNet speech that no merged window covers.

    Candidate = YAMNet speech score >= ``_RECOVER_SPEECH_THR`` on a 0.48 s
    frame that is outside every decode window (padded by
    ``_RECOVER_COVER_PAD``).  Contiguous candidate frames form a run; runs are
    padded, bridged, capped at ``_RECOVER_MAX_WIN``, and the total is limited to
    ``_RECOVER_MAX_PCT`` of the file (highest speech score first) so a music-only
    file cannot double the decode time.
    """
    if not _RECOVER_ENABLED or _SCAN is None or not merged:
        return []
    try:
        hop, speech_s, _music_s = _SCAN.frame_scores()
    except Exception:  # pragma: no cover - scan is optional
        return []
    speech_s = np.asarray(speech_s, dtype=np.float64)
    n = len(speech_s)
    if n == 0 or hop <= 0:
        return []
    total = n * hop

    covered = np.zeros(n, dtype=bool)
    for w in merged:
        i0 = max(0, int((w["start"] - _RECOVER_COVER_PAD) / hop))
        i1 = min(n, int(np.ceil((w["end"] + _RECOVER_COVER_PAD) / hop)))
        if i1 > i0:
            covered[i0:i1] = True

    cand = (speech_s >= _RECOVER_SPEECH_THR) & ~covered

    runs = []
    i = 0
    while i < n:
        if not cand[i]:
            i += 1
            continue
        j = i
        while j < n and cand[j]:
            j += 1
        dur = (j - i) * hop
        peak = float(speech_s[i:j].max())
        # A single frame is only trusted when it scores clearly as speech.
        if dur >= _RECOVER_MIN_DUR and (dur > hop or peak >= _RECOVER_SHORT_PEAK):
            runs.append((i * hop, j * hop, peak))
        i = j
    if not runs:
        return []

    wins = []
    for start, end, peak in runs:
        start = max(0.0, start - _RECOVER_PAD)
        end = min(total, end + _RECOVER_PAD)
        if wins and start - wins[-1][1] <= _RECOVER_BRIDGE:
            wins[-1][1] = max(wins[-1][1], end)
            wins[-1][2] = max(wins[-1][2], peak)
        else:
            wins.append([start, end, peak])

    split = []
    for start, end, peak in wins:
        while end - start > _RECOVER_MAX_WIN:
            split.append((start, start + _RECOVER_MAX_WIN, peak))
            start += _RECOVER_MAX_WIN
        split.append((start, end, peak))

    cap = total * _RECOVER_MAX_PCT / 100.0
    budget = 0.0
    chosen = []
    for start, end, peak in sorted(split, key=lambda x: (-x[2], x[0])):
        if chosen and budget + (end - start) > cap:
            continue
        chosen.append((start, end, peak))
        budget += end - start
    chosen.sort()

    return [{"start": round(start, 3), "end": round(end, 3), "segments": []}
            for start, end, _peak in chosen]


def _music_boundary_between(a, b, music):
    """True if a music region starts strictly inside the gap (a, b)."""
    if not music:
        return False
    for ms, _me in music:
        if a < ms < b:
            return True
    return False


def _music_end_crossed(start, end, music):
    """End of the first substantial music region crossed by the window (start, end).

    Returns the region's end ``me`` when the window began before the region's
    start and a subsegment has now crossed past the region's end — i.e. the
    region is strictly *interior* to the accumulated chunk (speech on both
    sides).  A window with music in its interior is decoded correctly by
    whisper but then **compressed by wav2vec2 forced alignment** (post-music
    words get pulled back to before the music), so the chunk must be cut at
    ``me``: the post-music speech then starts a fresh window, where whisper is
    reliable.  ``None`` when no such region is crossed.

    The ``start < ms`` guard keeps this a no-op for the coarse pyannote
    layout: there the subsegment gaps already cut at the music edges, so the
    chunk start lands *after* the music start and ``start < ms`` fails.
    """
    if not music:
        return None
    for ms, me in music:
        if me - ms >= _MUSIC_CUT_MIN and start < ms and me < end:
            return me
    return None


def _high_cut_line(segments, min_gap):
    """H = max(min_gap, _MULT × median of all inter-subsegment gaps).

    The median is robust to 20-30 s music gaps, so H lands in the tail of the
    gap distribution for every video rather than in its dense core.  Moving the
    cut line with the video's own pause rhythm removes the fixed-threshold
    knife-edge: a ±1 s change in ``min_gap`` no longer flips a dozen cuts.
    """
    if len(segments) <= 1:
        return min_gap
    gaps = []
    prev = segments[0].start
    for seg in segments:
        gaps.append(seg.start - prev)
        prev = seg.end
    return max(min_gap, _MULT * median(gaps))


def _expand_retries(merged, subsegments, music):
    """Emit main + extended(lead-in) window pairs for isolated music islands.

    A window is a candidate when it starts exactly at its first absorbed
    sub-segment's onset (a fresh island, not a cap-overlap tail or a music-end
    jump), is preceded by a real gap, and begins inside — or just after — a
    music region: exactly the configuration where Silero VAD lags the true
    speech onset and the window clips the island's leading words.  The
    extended twin starts ``_RETRY_LEAD`` earlier so the masked audio is
    decoded; the pair is resolved downstream by ``resolve_retry_segments``.
    """
    out = list(merged)
    retries = []
    for w in merged:
        start, end = w["start"], w["end"]
        segs = w["segments"]
        if not segs:
            continue
        first_start = segs[0][0]
        if abs(start - first_start) > 0.01:
            continue  # window starts mid-speech (cap-overlap tail / music-end jump)
        prev_end = None
        for sg in subsegments:
            if sg.start < first_start - 1e-6:
                prev_end = sg.end if prev_end is None else max(prev_end, sg.end)
            else:
                break
        if prev_end is None or first_start - prev_end < _RETRY_GAP_MIN:
            continue
        in_music = any(ms <= first_start <= me for ms, me in (music or ()))
        after_music = any(0.0 <= first_start - me <= _RETRY_MUSIC_AFTER
                          for _ms, me in (music or ()))
        if not (in_music or after_music):
            continue
        ext_start = max(0.0, first_start - _RETRY_LEAD)
        if end - ext_start > _RETRY_MAX_WIN:
            continue  # stay under whisper's 30 s mel window (whisperx crashes past it)
        out.append({
            "start": round(ext_start, 3),
            "end": round(end, 3),
            "segments": segs,
            "retry_of": round(start, 3),
        })
        retries.append((round(start, 3), round(end, 3),
                        round(ext_start, 3), round(end, 3)))
    # Extended twins are appended *after* the sorted main windows; whisperx
    # decodes in list order and reports segments in the same order, so without
    # this sort a recovered island (e.g. 330 s) would land after windows that
    # occur minutes later — a start>end segment and a shuffled transcript.
    out.sort(key=lambda w: w["start"])
    return out, retries


def _merge_chunks(segments, chunk_size, onset, offset=None, min_gap=None):
    global _OVERLAPS, _RETRIES, _RECOVERIES
    _OVERLAPS = []
    _RETRIES = []
    _RECOVERIES = []
    gap = min_gap if min_gap is not None else _MIN_GAP
    if not segments:
        return []

    # Per-video high cut line: follows the video's pause rhythm, not a fixed
    # value sitting in the densest part of the gap distribution.
    H = _high_cut_line(segments, gap)

    merged = []
    seg_idxs = []
    curr_start = segments[0].start
    prev_end = segments[0].start
    prev_sub_start = segments[0].start
    for seg in segments:
        cut_gap = seg.start - prev_end
        too_long = (prev_end - curr_start) > 0 and (seg.end - curr_start) > chunk_size
        # Short-subsegment safeguard: within the adaptive band (2.0, H], keep
        # the cut when an adjacent subsegment is very short — merging it into a
        # longer window risks whisper dropping it.
        prev_sub_dur = prev_end - prev_sub_start
        next_sub_dur = seg.end - seg.start
        short_adjacent = (cut_gap > _MIN_GAP
                          and (prev_sub_dur < _SHORT_SUB or next_sub_dur < _SHORT_SUB))
        big_gap = cut_gap > H or short_adjacent
        music_cut = cut_gap > _LOW_GAP and _music_boundary_between(prev_end, seg.start, _MUSIC)
        # Music-interior cut: a substantial music region lies strictly inside the
        # accumulated chunk and this subsegment crosses past its end.  Cut the
        # chunk at the music END so post-music speech opens a fresh window —
        # without it, wav2vec2 alignment compresses the post-music words (see
        # _music_end_crossed).  Takes precedence over the cap/_EXTEND logic.
        music_end = _music_end_crossed(curr_start, seg.end, _MUSIC)
        # A music-end cut is only safe when it stays within whisper's 30 s mel
        # window: whisperx pads each chunk to N_SAMPLES and *crashes* on longer
        # input (negative padding → unequal batch tensors).  When the pre-music
        # speech + music span exceeds the cap, skip the music-end cut — the gap
        # logic then cuts at the last pre-music subsegment and the music falls
        # in the inter-chunk gap (never decoded, never interior to a window).
        if music_end is not None and music_end - curr_start > chunk_size:
            music_end = None
        # Prefer a *natural gap cut at the music* over the music-end cut: when
        # a real gap (big_gap) or a music-boundary gap already separates the
        # pre- and post-music speech, cutting at the last pre-music subsegment
        # leaves the music entirely in the inter-chunk gap (never decoded) and
        # whisper never hallucinates over a music tail.  The music-end cut is
        # needed only when dense speech *bridges* the music — Silero's tiny
        # gaps over music suppress big_gap/music_cut, leaving the music strict
        # interior to a window, which wav2vec2 then compresses.
        if music_end is not None and (big_gap or music_cut):
            music_end = None
        # A cap-forced cut with no natural boundary nearby: whisper's 30 s mel
        # window drops the chunk's tail words (~1-2 s) at exactly these cuts, so
        # the next window overlaps back into the tail and re-decodes it at its
        # (reliable) window START.  The overlap region is recorded so the
        # duplicated words are deduped downstream.  Natural-boundary cuts
        # (big_gap / music_cut / music_end) need no overlap — the tail there is
        # silence, not dropped speech.
        cap_cut = too_long and not big_gap and not music_cut
        if music_end is not None:
            last_sub_end = prev_end  # end of the last sub-segment absorbed into
                                     # this window (may extend *past* the music end)
            merged.append({
                "start": curr_start,
                "end": music_end,
                "segments": seg_idxs,
            })
            curr_start = music_end
            seg_idxs = []
            prev_end = music_end
            prev_sub_start = music_end
            # A long silence right after the music should not open a silence-only
            # window (whisper hallucinates on bare silence) — jump to the speech.
            # BUT when the last absorbed sub-segment already extends past the
            # music end, the audio right after the music is the *same utterance*
            # continuing (speech straddling the music) — starting at the music end
            # recovers the straddling words, while jumping past them loses content
            # (the old jump skipped the utterance's post-music tail entirely).
            # Only jump when the music is genuinely followed by silence.
            if seg.start - music_end > _LOW_GAP and last_sub_end <= music_end:
                curr_start = seg.start
        elif too_long or big_gap or music_cut:
            if cap_cut:
                # Clamp overshooting cap-forced chunks to the cap: a chunk past
                # 30 s exceeds whisper's mel window and silently drops the whole
                # tail (a 35 s chunk drops ~5 s of words).  Cut at the cap and
                # let the overlap re-decode the tail.
                cut_at = min(prev_end, curr_start + chunk_size)
                reached_cap = prev_end >= curr_start + chunk_size - _OVERLAP
            else:
                cut_at = prev_end
                reached_cap = False
            merged.append({
                "start": curr_start,
                "end": cut_at,
                "segments": seg_idxs,
            })
            if reached_cap and cut_at > _OVERLAP:
                _OVERLAPS.append((cut_at - _OVERLAP, cut_at))
                curr_start = cut_at - _OVERLAP
            else:
                curr_start = seg.start
            seg_idxs = []
        prev_end = seg.end
        prev_sub_start = seg.start
        seg_idxs.append((seg.start, seg.end))

    final_end = prev_end
    if final_end - curr_start > chunk_size:
        # Safety: never emit a chunk past whisper's 30 s mel window (whisperx
        # crashes on it — negative padding → unequal batch tensors).  A trailing
        # >30 s single subsegment is pathological (continuous speech with no
        # 0.36 s pause); clamp and accept the tail loss rather than crash.
        final_end = curr_start + chunk_size
    merged.append({
        "start": curr_start,
        "end": final_end,
        "segments": seg_idxs,
    })
    # Emit retry twin windows for music-masked islands (see _expand_retries).
    merged, retries = _expand_retries(merged, segments, _MUSIC)
    _RETRIES = retries
    # Emit windows for speech the VAD never saw (see _recovery_windows).
    recovered = _recovery_windows(merged)
    if recovered:
        _RECOVERIES = [(w["start"], w["end"]) for w in recovered]
        merged = sorted(merged + recovered, key=lambda w: w["start"])
    return merged


Vad.merge_chunks = staticmethod(_merge_chunks)
