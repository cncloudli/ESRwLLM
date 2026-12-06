# -*- coding: utf-8 -*-
"""
YAMNet (ONNX) speech/music analysis + hallucination filter.

Two jobs:

1. :class:`YamNetScan` — score a 16 kHz mono waveform with YAMNet (one logical
   pass, internally fed to the model in bounded chunks so ONNX Runtime's peak
   memory stays flat on multi-hour files) and keep the frame-level
   speech/music scores.  Two consumers:
   * :meth:`YamNetScan.music_regions` — high-confidence *music* intervals
     (no competing speech) that reinforce chunk boundaries (Layer 1).
   * :meth:`YamNetScan.speech_peak` — peak concurrent-speech score inside an
     interval, the discriminator for Layer 2 (see below).

2. :func:`filter_hallucinations` — drop whisper segments whose ``avg_logprob``
   is too low to trust, in two tiers: below ``conf_hard`` a segment is dropped
   unconditionally; between ``conf_hard`` and ``conf_sus`` it is dropped
   **unless** YAMNet sees concurrent speech in its span.  Real speech spoken
   over music has low whisper confidence but is still visible to YAMNet's
   speech classes, so it survives — the key property that protects genuine
   low-confidence speech from a fixed confidence threshold.

YAMNet model: the AudioSet 521-class monolithic ``yamnet.onnx`` classifier
(raw-waveform input, run through :mod:`onnxruntime`).  Output grid: 0.48 s
hop / 0.96 s window.  Class sets are a fixed property of YAMNet's AudioSet
ordering:
  speech = {0, 1, 2, 3, 5, 65}   (Speech, Child speech, Conversation, ...)
  music  = [132, 277)            (Music subtree: parent -> instruments -> genres)
"""

import os

import numpy as np
import onnxruntime as ort

from tools.config import get_bundle_dir

# ── YAMNet constants ────────────────────────────────────────────────────────
_SPEECH_CLS = {0, 1, 2, 3, 5, 65}
_MUSIC_START, _MUSIC_END = 132, 277
_HOP = 0.48                  # seconds per output frame
_WAVE_SR = 16000

# Inference chunking.  ONNX Runtime expands the whole input into a multi-GB
# mel/patch tensor when a multi-hour waveform is scored in one call (and its
# CPU arena then keeps that memory resident).  Scoring 60 s chunks produces
# bit-identical scores (the YAMNet window looks forward only, on a 0.48 s
# grid) while keeping peak memory independent of file length.
_SCORE_CHUNK_S = 60.0
_N_CLASSES = 521             # AudioSet classes (fixed by the model)
_SCORE_OUTPUT = "output_0"   # scores; output_1/2 (embeddings) are unused


# Default detector thresholds (tuned; mirrored as defaults in transcribe.py).
_MUSIC_THR = 0.30            # min music-class score to count a frame as music
_SPEECH_THR = 0.40           # max speech-class score still "no competing speech"
_MIN_DUR = 0.5               # drop music runs shorter than this
_MIN_GAP = 1.2               # target gap-fill width; quantised to 2 YAMNet
                             # frames (0.96 s) by _closing()

_session = None


def _session_path():
    """Path of the monolithic ``yamnet.onnx`` under the bundle models dir."""
    path = os.path.join(get_bundle_dir(), "models", "yamnet", "yamnet.onnx")
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"YAMNet model not found: {path}\n"
            "Run `python tools/download_models.py` (source install) or rebuild "
            "the package with models/yamnet/yamnet.onnx bundled."
        )
    return path


def _get_session():
    global _session
    if _session is None:
        # No CPU arena: with chunked scoring there is nothing worth caching
        # between calls, and disabling the arena returns each chunk's
        # intermediates to the OS instead of keeping them resident.
        opts = ort.SessionOptions()
        opts.enable_cpu_mem_arena = False
        _session = ort.InferenceSession(
            _session_path(), sess_options=opts,
            providers=["CPUExecutionProvider"])
    return _session


def _num_frames(n):
    """YAMNet output frames for an ``n``-sample waveform.

    YAMNet's frontend uses a 400-sample STFT window with a 160-sample hop,
    then groups 96 spectrogram frames with a 48-frame hop (the 0.96 s / 0.48 s
    output grid).  The final patch is zero-padded, so even a sub-window input
    yields one frame.  This mirrors the model exactly (verified against the
    ONNX session over many lengths) and lets the chunked pass stop at the same
    frame the single-call path would produce.
    """
    if n <= 0:
        return 0
    spec_frames = (n - 400) // 160 + 1
    # ceil((spec_frames - 96) / 48) + 1, clamped to at least one patch.
    return max(1, -((-(spec_frames - 96)) // 48) + 1)


def _run_scores(waveform, session, chunk_s=None):
    """[T, 521] YAMNet scores for a 16 kHz mono waveform.

    The waveform is scored in ``chunk_s`` chunks (60 s by default) rather than
    one call over the whole file.  YAMNet's window looks forward only and its
    frame grid is ``_HOP`` samples, so a chunk that starts on a frame boundary
    yields exactly the same frames as a single full-length pass (verified
    bit-identical).  Each chunk feeds ``chunk_frames + 2`` hops so its last
    kept frame still has a full 0.96 s window, and the loop stops at the frame
    count the full-length pass would produce (``_num_frames``).
    """
    n = len(waveform)
    total = _num_frames(n)
    if total == 0:
        return np.zeros((0, _N_CLASSES), dtype=np.float32)

    hop = int(round(_HOP * _WAVE_SR))
    chunk_frames = max(1, int(round((chunk_s or _SCORE_CHUNK_S) / _HOP)))

    parts = []
    produced = 0
    start_frame = 0
    while produced < total:
        take = min(chunk_frames, total - produced)
        end = min(n, (start_frame + take + 2) * hop)
        seg = np.asarray(waveform[start_frame * hop:end], dtype=np.float32)
        out = session.run([_SCORE_OUTPUT], {"waveform": seg})[0]
        got = min(take, len(out))
        if got <= 0:
            break
        parts.append(out[:got])
        produced += got
        start_frame += got

    if not parts:
        return np.zeros((0, _N_CLASSES), dtype=np.float32)
    return np.concatenate(parts, axis=0)


class YamNetScan:
    """One YAMNet pass (internally chunked) over a waveform.

    ``waveform`` is a float32 16 kHz mono numpy array.  The scan runs once on
    construction (about 0.5 s for a 6-minute video on CPU) and keeps only the
    per-frame speech/music scores, not the waveform.
    """

    def __init__(self, waveform, music_thr=None, speech_thr=None,
                 min_dur=None, min_gap=None):
        self._music_thr = _MUSIC_THR if music_thr is None else music_thr
        self._speech_thr = _SPEECH_THR if speech_thr is None else speech_thr
        self._min_dur = _MIN_DUR if min_dur is None else min_dur
        self._min_gap = _MIN_GAP if min_gap is None else min_gap

        scores = _run_scores(waveform, _get_session())
        if len(scores):
            self._music_s = scores[:, _MUSIC_START:_MUSIC_END].max(axis=1)
            self._speech_s = scores[:, list(_SPEECH_CLS)].max(axis=1)
        else:
            # Audio shorter than one YAMNet window: no frames.
            self._music_s = np.zeros(0, dtype=np.float32)
            self._speech_s = np.zeros(0, dtype=np.float32)

        mask = (self._music_s > self._music_thr) & (self._speech_s < self._speech_thr)
        self._regions = self._aggregate(self._closing(mask))

    # -- helpers -------------------------------------------------------------

    def _closing(self, mask):
        """Fill runs of unmasked frames shorter than min_gap (in frames)."""
        gap_frames = int(self._min_gap / _HOP)
        m = mask.copy()
        n = len(m)
        i = 0
        while i < n:
            if m[i]:
                i += 1
                continue
            j = i
            while j < n and not m[j]:
                j += 1
            if j - i <= gap_frames:
                m[i:j] = True
            i = j
        return m

    def _aggregate(self, m):
        """Turn a True/False frame mask into [(start, end), ...] regions."""
        regions = []
        n = len(m)
        i = 0
        while i < n:
            if not m[i]:
                i += 1
                continue
            j = i
            while j < n and m[j]:
                j += 1
            if (j - i) * _HOP >= self._min_dur:
                regions.append((round(i * _HOP, 3), round(j * _HOP, 3)))
            i = j
        return regions

    # -- public API ----------------------------------------------------------

    def music_regions(self):
        """Return ``[(start, end), ...]`` high-confidence music regions."""
        return self._regions

    def frame_scores(self):
        """Return ``(hop_seconds, speech_scores, music_scores)`` per frame.

        The raw per-frame scores behind :meth:`music_regions` and
        :meth:`speech_peak`, exposed so the speech-gated gain can reuse one
        YAMNet pass instead of running its own.  ``speech_scores`` is the max
        over the speech class set, ``music_scores`` the max over the music
        subtree (both 0..1).
        """
        return _HOP, self._speech_s, self._music_s

    def speech_peak(self, start, end):
        """Peak YAMNet speech-class score in [start, end) (0..1).

        Returns the max speech score over all frames overlapping the interval.
        Real speech frames score ~0.45-1.0; pure music / silence ~0.02-0.15.
        """
        i0 = max(0, int(start / _HOP))
        i1 = min(len(self._speech_s), int(end / _HOP) + 1)
        if i1 <= i0:
            return 0.0
        return float(self._speech_s[i0:i1].max())


# ── Confidence filter (Layer 2) ─────────────────────────────────────────────

_CONF_HARD = -0.60     # avg_logprob below this: dropped unconditionally (clear garbage)
_CONF_SUS = -0.35      # below this: suspicious — needs YAMNet speech evidence to survive
_SPEECH_EVIDENCE = 0.35  # min YAMNet speech_peak to treat a suspicious segment as real
_CONF_HARD_PCT = 2     # when adaptive: conf_hard = min(_CONF_HARD, P2 of logprobs)
_CONF_SUS_PCT = 15     # when adaptive: conf_sus  = min(_CONF_SUS,  P15 of logprobs)


def _adaptive_conf_thresholds(segments):
    """Only-lower confidence thresholds from this file's own logprob spread.

    The fixed -0.35/-0.60 were tuned on normal audio; on difficult videos the
    whole distribution shifts down, and a fixed threshold would drag real
    (low-confidence) speech into the suspicious/drop zones.  So we take the
    *minimum* of the fixed value and a low percentile of the file's own
    distribution — thresholds only get *lower*, never raised.  Measured
    normal videos (median logprob -0.07..-0.09, min > -0.53) are unaffected;
    only genuinely low-confidence files are protected.
    """
    lps = [s.get("avg_logprob") for s in segments]
    arr = np.array([lp for lp in lps if lp is not None], dtype=np.float64)
    if arr.size == 0:
        return _CONF_HARD, _CONF_SUS
    conf_hard = min(_CONF_HARD, float(np.percentile(arr, _CONF_HARD_PCT)))
    conf_sus = min(_CONF_SUS, float(np.percentile(arr, _CONF_SUS_PCT)))
    return conf_hard, conf_sus


def adaptive_conf_thresholds(segments):
    """Public wrapper around :func:`_adaptive_conf_thresholds`.

    Exposed so the transcription pipeline can derive the thresholds from the
    *primary* decode only — recovery windows sit in music-heavy audio and would
    otherwise drag the percentiles down, loosening the filter for the primary
    path.
    """
    return _adaptive_conf_thresholds(segments)


def filter_hallucinations(segments, scan, conf_hard=None, conf_sus=None,
                          speech_evidence=None):
    """Drop whisper segments that are probably hallucinated (returns kept list).

    Segments are whisperx transcription segments (dicts with ``start``, ``end``,
    ``avg_logprob``).  ``scan`` is a :class:`YamNetScan` for the same audio
    (``None`` disables the speech-evidence gate → hard floor only).

    * ``avg_logprob < conf_hard`` → dropped everywhere (too low to ever trust).
    * ``avg_logprob < conf_sus`` → dropped **unless** YAMNet detects concurrent
      speech in the segment's span (real speech over music is protected).

    ``conf_hard``/``conf_sus`` default to ``None`` → computed adaptively
    (only-lower percentiles, see :func:`_adaptive_conf_thresholds`).
    """
    if conf_hard is None or conf_sus is None:
        a_hard, a_sus = _adaptive_conf_thresholds(segments)
        conf_hard = a_hard if conf_hard is None else conf_hard
        conf_sus = a_sus if conf_sus is None else conf_sus
        print(f"[CONF] adaptive thresholds: conf_hard={conf_hard:.3f} "
              f"conf_sus={conf_sus:.3f} (from {len(segments)} segments)")
    speech_evidence = _SPEECH_EVIDENCE if speech_evidence is None else speech_evidence

    kept = []
    for seg in segments:
        lp = seg.get("avg_logprob")
        if lp is None:
            kept.append(seg)
            continue
        if lp < conf_hard:
            continue
        if lp < conf_sus:
            if scan is None or scan.speech_peak(seg["start"], seg["end"]) < speech_evidence:
                continue
        kept.append(seg)
    return kept
