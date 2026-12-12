"""
transcribe.py — WhisperX transcription + Wav2Vec2 alignment + LLM segmentation.

Pipeline:
  1. Load WhisperX ASR model (faster-whisper-large-v3) with Silero VAD
  2. YAMNet music-region scan → gap/music-aware chunk merging (Layer 1)
  3. Speech-gated gain (boost speech; music-only regions stay at 1.0)
  4. Transcribe audio to text segments (VAD-gap recovery + retry twins)
  5. Music-gated confidence filter drops hallucinations (Layer 2)
  6. Wav2Vec2 phoneme-level forced alignment for precise word timestamps
     (numeric tokens are verbalised first, then collapsed back)
  7. Seam repair: re-align segments stretched across a decode-window seam,
     then drop words duplicated at the boundary with the next segment
  8. Word dedup (overlap / seam / recovery) + timestamp post-processing
  9. LLM-based punctuation restoration and sentence segmentation
 10. Export to SRT + TXT, then print the post-export audit summary

Standalone usage:
  python transcribe.py -i input/test.mp4
  python transcribe.py -i input/test.mp4 -o output/test.srt
  python transcribe.py -i input/test.mp4 -seg_backend openai -seg_model gpt-6.1-terra
  python transcribe.py -i input/test.mp4 -gpu_layers 0 -no_cache
"""

import ast, hashlib, json, os, sys, warnings
from pathlib import Path

# ── Project root — must be on sys.path before tools imports ──────────────────
_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

# ══════════════════════════════════════════════════════════════════════════════
# Proxy / GPU environment — must run before any model download
# ══════════════════════════════════════════════════════════════════════════════
import tools.config  # noqa: F401  (sets HTTP_PROXY, NO_PROXY, CUDA_VISIBLE_DEVICES, exposes helpers)
from tools.config import get_app_dir, get_bundle_dir, configure_stdio

# UTF-8 stdout/stderr with errors="replace": a CP936 console cannot encode
# ñ / ø / đ / emoji, and an unhandled UnicodeEncodeError would abort the run.
configure_stdio()

# ── Patch transformers for frozen env (MUST be before any whisperx/transformers import) ──
import tools._patch_transformers  # noqa: F401

# Suppress spurious torchcodec warning from pyannote.audio (fallback to FFmpeg is fine)
warnings.filterwarnings("ignore", category=UserWarning, module="pyannote")

import whisperx
import torch  # noqa: E402  (needed for hub monkey-patch below)

"""
Torch hub offline patch — Silero VAD is already cached locally
but torch.hub._parse_repo_info on Windows connects to GitHub
to find the default branch and only catches HTTPError / URLError.
RemoteDisconnected (a ConnectionError, subclass of OSError) falls through and kills the pipeline.
This wrapper catches all network-level errors and falls back to cache.
"""
_orig_parse_repo_info = getattr(torch.hub, '_parse_repo_info', None)
if _orig_parse_repo_info:
    import os as _os
    def _patched_parse_repo_info(github):
        try:
            return _orig_parse_repo_info(github)
        except OSError as _e:
            # RemoteDisconnected, ConnectionResetError, etc. → check cache
            repo_info, ref = github.split(":") if ":" in github else (github, None)
            repo_owner, repo_name = repo_info.split("/")
            _hub_dir = torch.hub.get_dir()
            for _possible_ref in ("main", "master"):
                if _os.path.exists(f"{_hub_dir}/{repo_owner}_{repo_name}_{_possible_ref}"):
                    return repo_owner, repo_name, _possible_ref
            raise RuntimeError(
                "No internet connection and the repo is not in the torch hub cache "
                f"({_hub_dir})"
            ) from _e
    torch.hub._parse_repo_info = _patched_parse_repo_info

# ── Redirect torch hub cache to local models/hub/ ──
# Both Silero VAD (35 MB) and Wav2Vec2 checkpoints (360 MB) are
# pre-downloaded there so they ship with the packaged exe.
_HUB_DIR = get_bundle_dir() / "models" / "hub"
torch.hub.set_dir(str(_HUB_DIR))

# ── Redirect NLTK data path ──
# whisperx uses nltk punkt / punkt_tab tokenizers for sentence-aware
# forced alignment.  The data is bundled alongside the hub models.
import nltk
_NLTK_DIR = _HUB_DIR / "nltk_data"
if _HUB_DIR.exists() and _NLTK_DIR.exists():
    nltk.data.path.insert(0, str(_NLTK_DIR))

from tools.env_check import check_ffmpeg, check_cuda
from tools.cache import save_words_cache, load_words_cache, load_words_cache_meta
from tools.audio_enhance import enhance_speech
from tools.export import export_srt, export_txt
from tools.extract import extract_words_from_result, fix_word_timestamps, dedup_overlap_words, dedup_seam_words, dedup_recovery_words, resolve_retry_segments
from tools.number_align import expand_numbers, collapse_numbers
from tools.llm_call import BACKEND_CHOICES, load_api_config, api_key_for_backend
from tools.segment import segment_words

# ── VAD chunk merging (Layer 1) + YAMNet scan ──
# vad_patch replaces whisperx's Vad.merge_chunks with a gap-aware version
# that also cuts at YAMNet music boundaries; YamNetScan supplies the music
# regions (Layer 1) and the concurrent-speech evidence for Layer 2's
# hallucination filter.
import tools.vad_patch  # noqa: F401  (patches whisperx Vad.merge_chunks at import)
from tools.music_detect import (YamNetScan, filter_hallucinations,
                                adaptive_conf_thresholds)
from tools.vad_patch import (set_min_gap, set_music_regions, get_overlap_regions,
                             get_retry_windows, set_speech_scan,
                             set_recover_options, get_recovery_windows)
from whisperx.audio import load_audio

# ── Paths ───────────────────────────────────────────────────────────────────
BASE_DIR = get_app_dir()
MODEL_PATH = BASE_DIR / "models" / "faster-whisper-large-v3"


# =============================================================================
#  Main pipeline
# =============================================================================


def _inplace_progress(label):
    """whisperx progress_callback that rewrites one line in place.

    WhisperX's own ``print_progress`` emits one line per segment (spammy);
    this renders ``Progress: NN%`` on a single line, overwriting itself via
    ``\\r``.  The callback fires for both transcription and alignment, which
    then run with ``print_progress=False``.
    """
    last = -1
    def cb(percent):
        nonlocal last
        pct = int(percent)
        if pct != last:
            last = pct
            print(f"\r  {label}: {pct:3d}%", end="", flush=True)
    return cb


def _silero_speech_regions(model, audio, sr=16000):
    """Speech intervals from the Silero VAD instance whisperx already loaded.

    Feeds the precise half of the gain gate (YAMNet's 0.48 s frames supply the
    coarse half).  Returns ``None`` when the VAD model is unavailable, in which
    case the gate falls back to YAMNet's speech scores alone.
    """
    vad = getattr(model, "vad_model", None)
    get_ts = getattr(vad, "get_speech_timestamps", None)
    if get_ts is None:
        return None
    try:
        stamps = get_ts(audio, model=vad.vad_pipeline, sampling_rate=sr,
                        threshold=getattr(vad, "vad_onset", 0.5))
    except Exception as exc:  # pragma: no cover - guards VAD API drift
        print(f"[ENH] Silero gate unavailable ({exc}) — using YAMNet speech only")
        return None
    return [(t["start"] / sr, t["end"] / sr) for t in stamps]


def _print_enhance_stats(st):
    """One-line summary of the speech-gated gain run."""
    if st.get("skipped"):
        print(f"[ENH] skipped ({st['skipped']}) — audio unchanged")
        return
    gmin, gmax = st["gain_min_db"], st["gain_max_db"]
    gain_txt = (f"{gmin:+.1f}" if abs(gmax - gmin) < 0.05
                else f"{gmin:+.1f}..{gmax:+.1f}")
    print(f"[ENH] speech {st['speech_dbfs']:.1f} dBFS | gain {gain_txt} dB "
          f"({st['blocks_valid']}/{st['blocks_total']} blocks) | "
          f"speech {st['speech_pct']:.0f}% of frames, "
          f"music-only {st['music_pct']:.0f}% untouched | "
          f"peak {st['peak_before']:.2f} -> {st['peak_after']:.2f}"
          + (" | global trim applied" if st.get("trimmed") else ""))


def _align_with_numbers(segments, align_model, align_metadata, audio, device,
                        progress_cb=None):
    """Wav2Vec2-align decoded segments, verbalising numbers first.

    Wav2Vec2's CTC dictionary has no digit characters.  ``whisperx.align``
    maps every unknown character to a wildcard emission column built from the
    per-frame maximum non-blank score, i.e. a token that costs almost nothing
    to emit anywhere.  With a number in the transcript the forced-alignment
    path can consume those characters "for free" and finish the sentence
    early, compressing every following word into the audio before the number
    (this truncated SRT cues 8 and 20 of the Serum 2 video by 2.4 s and 0.7 s).

    So: expand each numeric token to its spoken form for alignment
    (``256`` -> ``two hundred and fifty six``), align, then collapse the
    aligned words back onto the original token.  Aligning one segment at a
    time costs the same as one combined call — whisperx already runs the
    alignment model once per segment — and keeps each expansion map local.

    Returns the flattened list of aligned subsegments (whisperx splits a
    decoded segment at sentence boundaries).
    """
    aligned_segments = []
    total = max(1, len(segments))
    for i, seg in enumerate(segments):
        spoken, plan = expand_numbers(seg.get("text", ""))
        if plan is None:
            aligned = whisperx.align(
                [seg], align_model, align_metadata, audio, device,
                return_char_alignments=False, print_progress=False,
            )["segments"]
        else:
            spoken_seg = dict(seg)
            spoken_seg["text"] = spoken
            aligned = whisperx.align(
                [spoken_seg], align_model, align_metadata, audio, device,
                return_char_alignments=False, print_progress=False,
            )["segments"]
            collapsed = collapse_numbers(aligned, plan)
            if collapsed is None:
                # Word counts did not line up — keep the pre-fix behaviour for
                # this segment rather than risk a shifted timeline.
                print(f"\n[ALIGN] number collapse mismatch at "
                      f"{seg.get('start')}s — aligning original text")
                aligned = whisperx.align(
                    [seg], align_model, align_metadata, audio, device,
                    return_char_alignments=False, print_progress=False,
                )["segments"]
            else:
                aligned = collapsed
        aligned_segments.extend(aligned)
        if progress_cb is not None:
            progress_cb((i + 1) * 100.0 / total)
    return aligned_segments


def _repair_seam_alignment(segments, align_model, align_metadata, audio,
                           device, min_overlap=0.5):
    """Re-align the earlier segment of a large decode-window seam inversion.

    Two overlapping decode windows can stretch the earlier segment's tail past
    the next segment's start (e.g. ``in C3.`` ending 1.7 s after the next cue
    begins).  Re-align that segment's text inside ``[start, next.start]``; the
    result is accepted only when it is monotonic and fits the window, so a bad
    alignment can never make the timeline worse.  Anything still overlapping
    afterwards is clamped by ``_finalize_segments``.
    """
    repaired = 0
    for i in range(len(segments) - 1):
        cur, nxt = segments[i], segments[i + 1]
        cur_end, next_start = cur.get("end"), nxt.get("start")
        if cur_end is None or next_start is None:
            continue
        if cur_end - next_start <= min_overlap:
            continue
        cur_start = cur.get("start")
        if cur_start is None or next_start - cur_start < 0.3:
            continue
        try:
            res = whisperx.align(
                [{"text": cur.get("text", ""),
                  "start": cur_start, "end": next_start}],
                align_model, align_metadata, audio, device,
                return_char_alignments=False, print_progress=False,
            )["segments"]
        except Exception:
            continue
        words = [w for sub in res for w in sub.get("words", [])]
        if not words:
            continue
        starts = [w.get("start") for w in words]
        ends = [w.get("end") for w in words]
        if any(v is None for v in starts + ends):
            continue
        if any(starts[k] > starts[k + 1] + 1e-6 for k in range(len(starts) - 1)):
            continue
        if starts[0] < cur_start - 0.05 or ends[-1] > next_start + 0.01:
            continue
        cur["words"] = words
        cur["start"] = min(cur_start, starts[0])
        cur["end"] = ends[-1]
        repaired += 1
    return repaired


def _word_key(token):
    """Punctuation-insensitive key for comparing two aligned words."""
    return token.strip().strip(",.;:!?\"'").lower()


def _dedup_cross_segment_words(segments, min_run=3, max_gap=0.5):
    """Drop a word run that the next segment also contains.

    Whisper's adjacent ASR segments overlap in text: segment N's transcript
    ends with the words segment N+1 starts with.  Alignment places both copies
    on real audio, so they become two back-to-back cues saying the same thing.
    The earlier build dropped those words (only the later copy survived); this
    restores that behaviour deterministically instead of relying on a truncated
    alignment.

    A run is removed from the earlier segment only when
      * it is at least ``min_run`` tokens long (so "I think" / "Okay." are not
        touched), and
      * the two segments are at most ``max_gap`` seconds apart (a repeated
        phrase after a real pause is kept).
    The later copy always survives, so the words are not lost -- they move to
    the following cue, matching the previous output.

    Returns the number of words removed.
    """
    removed = 0
    for i in range(len(segments) - 1):
        cur, nxt = segments[i], segments[i + 1]
        wa = cur.get("words") or []
        wb = nxt.get("words") or []
        if len(wa) < min_run or len(wb) < min_run:
            continue
        cur_end, next_start = cur.get("end"), nxt.get("start")
        if (cur_end is not None and next_start is not None
                and next_start - cur_end > max_gap):
            continue
        ta = [_word_key(w.get("word", "")) for w in wa]
        tb = [_word_key(w.get("word", "")) for w in wb]
        best_len, best_at = 0, 0
        for j in range(len(tb)):
            for k in range(len(ta)):
                n = 0
                while (k + n < len(ta) and j + n < len(tb)
                       and ta[k + n] == tb[j + n] and ta[k + n]):
                    n += 1
                if n > best_len:
                    best_len, best_at = n, k
        if best_len >= min_run:
            del wa[best_at:best_at + best_len]
            removed += best_len
    return removed


# ── Word-pipeline fingerprint ──────────────────────────────────────────────
# The cache holds the word list produced by ASR + alignment + dedup.  Its
# manual ``v`` numbers were not bumped when audio_enhance / extract / vad_patch
# changed, so a cache written by an older build was silently reused.  Hash the
# AST (not the raw text: comments and docstrings do not matter) of every module
# and function that shapes the words, plus the parameters that alter them.
_WORD_MODULES = [
    "tools/audio_enhance.py",
    "tools/extract.py",
    "tools/vad_patch.py",
    "tools/music_detect.py",
    "tools/number_align.py",
]
_WORD_FUNCS = [
    "_align_with_numbers",
    "_repair_seam_alignment",
    "_dedup_cross_segment_words",
]


def _strip_docstrings(tree):
    """Remove docstrings so comment/docstring edits do not change the hash."""
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.FunctionDef,
                             ast.AsyncFunctionDef, ast.ClassDef)):
            body = node.body
            if (body and isinstance(body[0], ast.Expr)
                    and isinstance(body[0].value, ast.Constant)
                    and isinstance(body[0].value.value, str)):
                node.body = body[1:] or [ast.Pass()]
    return tree


def _ast_digest(source):
    """Stable AST dump of *source* with docstrings removed."""
    return ast.dump(_strip_docstrings(ast.parse(source)),
                    annotate_fields=False, include_attributes=False)


def word_pipeline_fingerprint(params):
    """sha256 over the word-producing code and *params*.

    ``params`` must contain every option that changes the words (VAD gaps,
    confidence thresholds, enhancement/recovery flags, ASR model/settings).
    """
    h = hashlib.sha256()
    for rel in _WORD_MODULES:
        path = _PROJECT_ROOT / rel
        h.update(rel.encode("utf-8"))
        h.update(_ast_digest(path.read_text(encoding="utf-8")).encode("utf-8"))
    source = (_PROJECT_ROOT / "scripts" / "transcribe.py").read_text(
        encoding="utf-8")
    functions = {n.name: n for n in ast.parse(source).body
                 if isinstance(n, ast.FunctionDef)}
    for name in _WORD_FUNCS:
        node = functions.get(name)
        if node is None:
            continue
        _strip_docstrings(node)
        h.update(name.encode("utf-8"))
        h.update(ast.dump(node, annotate_fields=False,
                          include_attributes=False).encode("utf-8"))
    h.update(json.dumps(params, sort_keys=True, default=str).encode("utf-8"))
    return h.hexdigest()[:32]


def transcribe_file(video_path=None, output_dir=None, output_stem=None,
                 max_chars=100, max_dur=9.0, max_words=25,
                 min_words=4,
                 words_cache_path=None,
                 seg_backend="local", seg_model=None,
                 api_key="", base_url="", gpu_layers=None,
                 min_gap=2.0, conf_hard=None, conf_sus=None,
                 speech_evidence=0.35,
                 enhance=True, recover=True):
    """Full pipeline: transcribe → align → LLM segment → export SRT+TXT."""
    check_ffmpeg()
    cuda_ok = check_cuda()

    if video_path is None:
        video_path = BASE_DIR / "input" / "input.mp4"
    video_path = Path(video_path)
    if output_dir is None:
        output_dir = BASE_DIR / "output"
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    if output_stem is None:
        output_stem = f"{video_path.stem}"
    srt_output = output_dir / f"{output_stem}.srt"

    if not video_path.exists():
        print(f"[ERR] File not found: {video_path}")
        print()
        print("Usage:")
        print(f"  python {Path(__file__).name} -i <input_video> [-o <output_srt>]")
        print()
        print("Examples:")
        print(f"  python {Path(__file__).name} -i input/input.mp4")
        print(f"  python {Path(__file__).name} -i input/input.mp4 -o my_subtitles.srt")
        print(f"  python {Path(__file__).name} -i D:/videos/lecture.mp4 -o D:/output/lecture.srt")
        print()
        print("Supported formats: .mp4, .mkv, .avi, .mov, .wav, .mp3, .m4a, .flac, etc.")
        sys.exit(1)
    if not (MODEL_PATH / "config.json").exists():
        print("[ERR] Model incomplete or config.json missing")
        sys.exit(1)

    device = "cuda" if cuda_ok else "cpu"
    compute_type = "float16" if device == "cuda" else "int8"
    print(f"Loading WhisperX model: {MODEL_PATH.name} | {device.upper()} | {compute_type}")

    # ══════════════════════════════════════════════════════════════════════════
    #  Decide: cache hit → skip transcription + alignment
    # ══════════════════════════════════════════════════════════════════════════
    # Enhancement settings change the ASR output, so a cache written with
    # different settings must not be reused (legacy list caches have no meta
    # and are treated as stale for the same reason).
    enhance_sig = {
        "v": 2,
        "enabled": bool(enhance),
    }
    recover_sig = {
        # Bump when the recovery acceptance rules change: it invalidates caches
        # that were written before the rule existed.
        "v": 4,
        "enabled": bool(recover),
    }
    align_sig = {
        # Bump when the alignment output changes: caches written before the
        # number verbalisation fix hold compressed tail timestamps.
        "v": 2,
        "numbers": True,
    }
    # Every option below changes the words; they are part of the fingerprint.
    word_params = {
        "min_gap": min_gap,
        "conf_hard": conf_hard,
        "conf_sus": conf_sus,
        "speech_evidence": speech_evidence,
        "enhance": bool(enhance),
        "recover": bool(recover),
        "language": "en",
        "asr_model": MODEL_PATH.name,
        "beam_size": 5,
        "no_speech_threshold": 0.38,
        "compression_ratio_threshold": 2.4,
        "vad_onset": 0.500,
        "vad_offset": 0.363,
    }
    fingerprint = word_pipeline_fingerprint(word_params)

    use_cache = bool(words_cache_path and os.path.exists(words_cache_path))
    if use_cache:
        cached_meta = load_words_cache_meta(words_cache_path)
        if (cached_meta is None
                or cached_meta.get("fingerprint") != fingerprint
                or cached_meta.get("enhance") != enhance_sig
                or cached_meta.get("recover") != recover_sig
                or cached_meta.get("align") != align_sig):
            print("[CACHE] cached words came from different enhancement/recovery/"
                  "alignment settings — re-transcribing")
            use_cache = False

    if use_cache:
        raw_words = load_words_cache(words_cache_path)
        print(f"[CACHE] Loaded {len(raw_words)} words from cache — "
              f"skipping transcription + alignment")
        result = {}
    else:
        # ── Step 1: Load Whisper ASR model ──
        model = whisperx.load_model(
            str(MODEL_PATH),
            device=device,
            compute_type=compute_type,
            asr_options={
                "beam_size": 5,
                "temperatures": [0.0],
                "no_speech_threshold": 0.38,
                "compression_ratio_threshold": 2.4,
                "condition_on_previous_text": False,
                "word_timestamps": False,
            },
            language="en",
            vad_method="silero",
            vad_options={
                "vad_onset": 0.500,
                "vad_offset": 0.363,
            },
            download_root=str(BASE_DIR / "models"),
        )

        # ── Step 2: Load audio + YAMNet scan ──
        audio = load_audio(str(video_path))
        scan = YamNetScan(audio)
        music_regions = scan.music_regions()
        print(f"[YAMNet] {len(music_regions)} music regions "
              f"({sum(b - a for a, b in music_regions):.1f}s of audio)")

        # Layer 1: gap- and music-aware chunk merging (chunk_size kept as upper cap)
        set_min_gap(min_gap)
        set_music_regions(music_regions)
        # Layer 1b: windows for speech the VAD never saw.  The scan supplies
        # frame-level speech scores; merge_chunks runs inside model.transcribe.
        set_speech_scan(scan)
        set_recover_options(recover)

        # ── Step 2b: Speech-gated gain (ASR input only) ──
        # Boost speech, leave music-only frames sample-for-sample untouched.
        # The YAMNet scan above ran on the original levels (the model expects a
        # nominal [-1, 1] waveform), so its speech/music layout drives the gain.
        # The gain is applied in place: the scan keeps only per-frame scores,
        # so the raw waveform is no longer needed and a 3-hour file does not
        # need a second 641 MB copy.
        audio_asr = audio
        if enhance:
            speech_regions = _silero_speech_regions(model, audio)
            audio_asr, enh_stats = enhance_speech(
                audio,
                speech_regions=speech_regions,
                music_regions=music_regions,
                yamnet=scan,
                inplace=True,
            )
            _print_enhance_stats(enh_stats)
            if audio_asr is not audio:
                # Fallback copy path (read-only input): drop the raw buffer.
                del audio
        else:
            print("[ENH] disabled")

        # ── Step 3: Transcribe ──
        print("Transcribing with batched Whisper...")
        result = model.transcribe(
            audio_asr,
            batch_size=4,
            print_progress=False,
            progress_callback=_inplace_progress("Transcribing"),
        )
        print()  # end the in-place progress line
        print(f"  Language: {result['language']} | {len(result['segments'])} segments")

        # ── Island lead-in recovery (retry-and-keep) ──
        # The merge emitted main + extended twin windows for music-masked
        # islands (whisper decoded both).  Keep the extended decode only when
        # it recovered extra leading words without dropping any; a dead-band
        # lead-in that drops words is discarded (zero regression).
        retry_pairs = get_retry_windows()
        if retry_pairs:
            n_pre = len(result["segments"])
            result["segments"] = resolve_retry_segments(result["segments"], retry_pairs)
            print(f"[RETRY] island lead-in: {n_pre} -> {len(result['segments'])} segments")

        # ── Step 4a: VAD-gap recovery bookkeeping (before the confidence filter) ──
        # whisperx assigns each segment its decode-window bounds, so recovery
        # segments are identifiable by span after the retry resolve.
        recovery_spans = set(get_recovery_windows())
        if recovery_spans:
            n_rec = sum(1 for s in result["segments"]
                        if (s["start"], s["end"]) in recovery_spans)
            print(f"[RECOVER] {len(recovery_spans)} gap window(s) / "
                  f"{sum(e - s for s, e in recovery_spans):.1f}s of audio, "
                  f"{n_rec} decoded as segments")

        # ── Step 4b: Speech-evidence confidence filter (Layer 2) ──
        # Suspicious-low-confidence segments are dropped only when YAMNet sees
        # no concurrent speech (hallucinations live in pure music/silence);
        # real speech over music is protected.  Adaptive thresholds come from
        # the primary decode only: recovery windows sit in music-heavy audio and
        # would otherwise drag the percentiles down, loosening the primary path.
        primary_segments = [s for s in result["segments"]
                            if (s["start"], s["end"]) not in recovery_spans]
        if conf_hard is None or conf_sus is None:
            a_hard, a_sus = adaptive_conf_thresholds(primary_segments)
            conf_hard = a_hard if conf_hard is None else conf_hard
            conf_sus = a_sus if conf_sus is None else conf_sus
            print(f"[CONF] adaptive thresholds: conf_hard={conf_hard:.3f} "
                  f"conf_sus={conf_sus:.3f} (from {len(primary_segments)} segments)")

        n_pre = len(result["segments"])
        result["segments"] = filter_hallucinations(
            result["segments"], scan,
            conf_hard=conf_hard, conf_sus=conf_sus,
            speech_evidence=speech_evidence,
        )
        print(f"[CONF] hallucination filter: {n_pre} -> {len(result['segments'])} segments")

        # Indices shift when segments are dropped — recompute for word dedup.
        recovery_idx = {i for i, s in enumerate(result["segments"])
                        if (s["start"], s["end"]) in recovery_spans}
        if recovery_spans:
            print(f"[RECOVER] {len(recovery_idx)}/{len(recovery_spans)} window(s) "
                  f"survived the confidence filter")

        # ── Free Whisper model before loading alignment model ──
        print(f"Freeing Whisper model from {'GPU' if device == 'cuda' else 'CPU'}...")
        del model
        if device == "cuda":
            torch.cuda.synchronize()
        torch.cuda.empty_cache()

        # ── Step 5: Wav2Vec2 forced alignment ──
        print("Loading Wav2Vec2 alignment model...")
        align_model, align_metadata = whisperx.load_align_model(
            language_code=result["language"],
            device=device,
        )

        print("Aligning with Wav2Vec2 (phoneme-level)...")
        aligned_segments = _align_with_numbers(
            result["segments"], align_model, align_metadata, audio_asr, device,
            progress_cb=_inplace_progress("Aligning"),
        )
        print()  # end the in-place progress line
        n_seam = _repair_seam_alignment(
            aligned_segments, align_model, align_metadata, audio_asr, device)
        if n_seam:
            print(f"[ALIGN] re-aligned {n_seam} seam-stretched segment(s)")
        n_boundary = _dedup_cross_segment_words(aligned_segments)
        if n_boundary:
            print(f"[ALIGN] dropped {n_boundary} word(s) duplicated at "
                  f"segment boundaries")
        result = {"segments": aligned_segments}
        audio = audio_asr = None  # alignment has read it; drop both references

        # Cache word-level data
        raw_words = extract_words_from_result(result)

        # Overlap windows re-decode a chunk tail that the cap-cut dropped, so
        # the overlapping audio is transcribed twice; dedup before timestamp
        # fixing (fix_word_timestamps resolves overlaps and would choke on the
        # duplicated words).  No-op when the merge created no overlap regions.
        overlaps = get_overlap_regions()
        if raw_words and overlaps:
            n_pre = len(raw_words)
            raw_words = dedup_overlap_words(raw_words, overlaps)
            print(f"[DEDUP] overlap regions: {len(overlaps)} | "
                  f"words {n_pre} -> {len(raw_words)}")

        # Window-seam dedup: the kept retry window's last word is truncated at
        # its trailing edge, where the next window starts and re-decodes it
        # fully.  Only those known seam times are checked (seg_idx alone can't
        # tell a window seam from an intra-window sentence break).
        seam_times = {me for (_ms, me, _xs, _xe) in get_retry_windows()}
        if raw_words and seam_times:
            n_pre = len(raw_words)
            raw_words = dedup_seam_words(raw_words, seam_times)
            if len(raw_words) < n_pre:
                print(f"[SEAM] window-seam dedup: {n_pre} -> {len(raw_words)} words")

        # Recovery windows overlap the primary decode at their padded edges.
        if raw_words and recovery_idx:
            n_pre = len(raw_words)
            raw_words = dedup_recovery_words(raw_words, recovery_idx)
            if len(raw_words) < n_pre:
                print(f"[RECOVER] overlap dedup: {n_pre} -> {len(raw_words)} words")

        # ── Fix inflated word timestamps ──
        if raw_words:
            fix_word_timestamps(raw_words)
            print(f"Fixed word timestamps: {len(raw_words)} words")

        if raw_words and words_cache_path:
            save_words_cache(raw_words, words_cache_path,
                             meta={"enhance": enhance_sig,
                                   "recover": recover_sig,
                                   "align": align_sig,
                                   "fingerprint": fingerprint})
            print(f"Cached: {words_cache_path} ({len(raw_words)} words)")

        # ── Free alignment model before LLM segmentation ──
        print(f"Freeing alignment model from {'GPU' if device == 'cuda' else 'CPU'}...")
        del align_model, align_metadata
        if device == "cuda":
            torch.cuda.synchronize()
        torch.cuda.empty_cache()

    # ══════════════════════════════════════════════════════════════════════════
    #  Step 6: LLM Segmentation (shared path — cache hit or full pipeline)
    # ══════════════════════════════════════════════════════════════════════════
    print("Segmenting with LLM pipeline...")
    segments = segment_words(
        raw_words, seg_backend=seg_backend, seg_model=seg_model,
        api_key=api_key, base_url=base_url, gpu_layers=gpu_layers,
        max_chars=max_chars, max_dur=max_dur,
        max_words=max_words, min_words=min_words,
    )
    print(f"[OK] LLM pipeline: {len(raw_words)} words -> {len(segments)} segments")

    # Build result dict for export (cache path starts with empty result)
    result["segments"] = segments

    print(f"Exporting SRT: {srt_output}")
    export_srt(result, str(srt_output))
    print(f"[OK] SRT saved: {srt_output.resolve()}")
    txt_output = srt_output.with_suffix(".txt")
    export_txt(result, str(txt_output), pure_text=False)
    print(f"[OK] TXT saved: {txt_output}")

    # Post-export audit: every field failure in this project showed up in one
    # of these metrics, so print them on every run.
    try:
        from tools.audit import audit_srt, format_report
        report = audit_srt(str(srt_output), raw_words)
        line, warnings = format_report(report)
        print(line)
        for warning in warnings:
            print(f"[AUDIT] WARN: {warning}")
    except Exception as exc:  # audit must never break the export
        print(f"[AUDIT] skipped ({exc})")

    return str(srt_output), str(txt_output)


# =============================================================================
#  CLI entry point
# =============================================================================

def print_banner():
    print("=" * 55)
    print("English Subtitle Rebuilder with LLM")
    print("=" * 55)


def _str_to_bool(value):
    """argparse converter for ``true``/``false`` switches."""
    if isinstance(value, bool):
        return value
    s = str(value).strip().lower()
    if s in ("true", "1", "yes", "y", "t"):
        return True
    if s in ("false", "0", "no", "n", "f"):
        return False
    raise ValueError(f"expected true/false, got {value!r}")


def build_parser():
    import argparse
    parser = argparse.ArgumentParser(
        description="ESRwLLM: transcribe audio/video to SRT with WhisperX + LLM segmentation",
    )
    parser.add_argument("video", nargs="?", help="Path to input video file (positional)")
    parser.add_argument("-i", "--input", help="Path to input video file (default: input/input.mp4)")
    parser.add_argument("-o", "--output",
                        help="Output SRT/TXT file path (default: ./output/<input_stem>.srt and .txt)")
    parser.add_argument("-gpu_layers", "-gpu-layers", type=int, default=None,
                        help="Number of local LLM layers to offload to GPU "
                             "(default: auto-detect based on VRAM; 0 = CPU only)")
    parser.add_argument("-no_cache", "-no-cache", action="store_true",
                        help="Disable word-level caching (caching is enabled by default)")
    parser.add_argument("-recover_vad_gaps", type=_str_to_bool, default=True,
                        help="Add decode windows where YAMNet hears speech "
                             "outside every VAD window (true/false, default: true)")
    parser.add_argument("-seg_backend", default="local",
                        choices=BACKEND_CHOICES,
                        help="Segmentation backend (default: local)")
    parser.add_argument("-seg_model", default=None,
                        help="Model name for the segmentation backend "
                             "(default: per-backend default)")
    return parser


def main():
    parser = build_parser()
    args = parser.parse_args()

    video_path = args.input or args.video
    cache_path = None

    user_max_chars = 100
    user_max_dur = 9.0
    user_max_words = 25
    user_min_words = 4

    if args.output:
        output_path = Path(args.output)
        if output_path.suffix.lower() in ('.srt', '.txt'):
            stem = output_path.with_suffix('').name
        else:
            stem = output_path.name
        parent = output_path.parent
        if str(parent) in ('.', ''):
            kwargs = {"output_stem": stem}
        else:
            kwargs = {"output_stem": stem, "output_dir": str(parent.resolve())}
    else:
        kwargs = {}

    # Default: look in input/ directory if not a full path
    if video_path:
        p = Path(video_path)
        if not p.is_absolute() and not p.parent.exists():
            candidate = BASE_DIR / "input" / p
            if candidate.exists():
                video_path = str(candidate)
    else:
        video_path = str(BASE_DIR / "input" / "input.mp4")

    if not args.no_cache:
        cache_dir = BASE_DIR / "cache"
        cache_dir.mkdir(parents=True, exist_ok=True)
        cache_path = str(cache_dir / f"{Path(video_path).stem}_words.json")

    print_banner()
    print(f"  Input:  {video_path}")
    print("=" * 55)
    print()

    # Load API config for online backends
    api_cfg = load_api_config()
    api_key = api_key_for_backend(args.seg_backend, api_cfg)
    api_base = api_cfg.get("api_base_url", "")

    srt_path, txt_path = transcribe_file(
        video_path=video_path, words_cache_path=cache_path,
        max_chars=user_max_chars, max_dur=user_max_dur,
        max_words=user_max_words,
        min_words=user_min_words,
        seg_backend=args.seg_backend, seg_model=args.seg_model,
        api_key=api_key, base_url=api_base,
        gpu_layers=args.gpu_layers,
        recover=args.recover_vad_gaps,
        **kwargs)

    print()
    print("=" * 55)
    print(f"  [OK] Done!")
    print("=" * 55)


if __name__ == "__main__":
    main()
