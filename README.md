# English Subtitle Rebuilder with LLM

All-in-one subtitle generation tool integrating English transcription + subtitle segmentation + translation. All processing supports **fully offline operation**.

| Feature | Approach | Used in |
|---------|----------|---------|
| **ASR** | WhisperX (faster-whisper-large-v3) + Silero VAD | Transcription ([scripts/transcribe.py](scripts/transcribe.py)) |
| **Alignment** | Wav2Vec2 phoneme-level forced alignment | Transcription ([scripts/transcribe.py](scripts/transcribe.py)) |
| **Segment** | Local LLM via llama-server or online API | Transcription ([scripts/transcribe.py](scripts/transcribe.py)) |
| **Translate** | Local LLM via llama-server or online API | Translation ([scripts/translate.py](scripts/translate.py)) |

---

## File Reference

### Root directory

| File | Purpose |
|------|---------|
| [main.py](main.py) | **Orchestrator entry point.** Calls `scripts/transcribe.py` for transcription and/or `scripts/translate.py` for translation in a single run. |
| [batch.py](batch.py) | **Batch processing.** Iterates all matching files (one extension per run) in an input folder, spawning one `main.py` subprocess per file (each gets a clean CUDA context). |
| [translate_config.json](translate_config.json) | **Translation config.** Language, punctuation, glossary, merge limits & split tightness (`merge_fix_preset`), number mode (`number_mode`), CJK/Latin spacing, prompt overrides (`cache_prompt`), and the `overflow_fix` / `drift_fix` post-checks (shared `detect_threshold`) — edited by the user, read by `scripts/translate.py` at startup. Full field list: [transcription_n_translation.md](docs/transcription_n_translation.md) - "3.1 Translation Configuration". |
| [llm_config.json](llm_config.json) | **LLM backend & model config.** API keys, base URLs, default models, local model names, layer counts, chat templates, reasoning flags. Loaded by `tools/llm_call.py` at startup — edit to add/change backends or models. |
| [README_CN.md](README_CN.md) | Chinese (中文) documentation — setup guide, usage, and file reference. |
| [README.md](README.md) | This file — English documentation. |

### `scripts/` directory

| Script | Purpose |
|--------|---------|
| [scripts/transcribe.py](scripts/transcribe.py) | **Transcription pipeline.** WhisperX ASR → Wav2Vec2 alignment → LLM segmentation → SRT + TXT export. Can run standalone. |
| [scripts/translate.py](scripts/translate.py) | **Translation.** Translates existing SRT (preserving timecodes) or TXT files using a local or API-based LLM. Can run standalone. |

### `tools/` directory

| Module | Purpose |
|--------|---------|
| [tools/\_\_init\_\_.py](tools/__init__.py) | Package marker — module docstring only. |
| [tools/config.py](tools/config.py) | **System configuration.** Adds `*.pytorch.org` / `*.huggingface.co` / `github.com` / `s3.amazonaws.com` to `NO_PROXY` only when the user has **no** proxy configured (or set `ESRwLLM_FORCE_DIRECT=1`); a configured `HTTP(S)_PROXY` is never bypassed. Defaults `CUDA_VISIBLE_DEVICES` to `0` while respecting an existing value. Also provides `configure_stdio()` — UTF-8 stdout/stderr with `errors="replace"` so `ñ`/`ø`/emoji cannot crash a CP936 console (called by every entry point). Runs at import time, before any model download. |
| [tools/env_check.py](tools/env_check.py) | **Environment verification.** `check_ffmpeg()` — verifies FFmpeg is on PATH. `check_cuda()` — GPU detection + real kernel-launch test, returns `True`/`False`. |
| [tools/llm_call.py](tools/llm_call.py) | **Unified LLM call layer.** `create_llm_call()` factory with three backend classes (`LLMCallLocal`, `LLMCallOpenAI`, `LLMCallAnthropic`). Shared by both segmentation and translation pipelines. Loads [llm_config.json](llm_config.json) at startup. |
| [tools/music_detect.py](tools/music_detect.py) | **YAMNet music/speech analysis.** `YamNetScan` — one YAMNet pass over the waveform exposing high-confidence music regions (chunk boundaries), per-interval speech peaks, and raw frame scores (`frame_scores()`). `filter_hallucinations()` — Layer 2 confidence filter with two tiers: below `conf_hard` a segment is dropped unconditionally; between `conf_hard` and `conf_sus` it is dropped only when YAMNet sees no concurrent speech. |
| [tools/audio_enhance.py](tools/audio_enhance.py) | **Speech-gated gain.** `enhance_speech()` — boosts speech to a target level in 30 s blocks (3 s smoothing) while leaving music-only frames at unity gain, with a per-frame peak guard and edge fades. Music with no overlapping speech is not amplified; inside a speech/music overlap the time-domain gain raises both (SNR unchanged). If a smoothing overshoot still exceeds full scale, the whole waveform is scaled down instead of clipped. |
| [tools/extract.py](tools/extract.py) | **Word extraction, dedup & retry resolution.** `extract_words_from_result()` — pulls word dicts (`start`, `end`, `text`, `seg_idx`) from WhisperX result dicts. `dedup_overlap_words()` / `dedup_seam_words()` — drop words decoded twice across overlapping / seamed decode windows. `dedup_recovery_words()` — drops words from recovery windows that duplicate the primary decode (key + ±0.6s). `resolve_retry_segments()` — island lead-in recovery. `fix_word_timestamps()` — post-processing to correct inflated timestamps (skips numbers, which are one token but several spoken words). `sanitize_word_timings()` — repairs decode-window seam inversions and guarantees `end > start` (also run on cached words). |
| [tools/number_align.py](tools/number_align.py) | **Number verbalisation for forced alignment.** `expand_numbers()` rewrites numeric tokens to their spoken form for the Wav2Vec2 call (`256` → `two hundred and fifty six`); `collapse_numbers()` merges the aligned words back onto the original token. Wav2Vec2 has no digit characters, and WhisperX aligns them as free wildcards, which lets the CTC path finish a sentence early and compress every word after the number. |
| [tools/cache.py](tools/cache.py) | **Word-level caching.** `save_words_cache()` / `load_words_cache()` / `load_words_cache_meta()` — persist/restore extracted word data (including the enhancement/recovery meta block) as JSON for re-split debugging. |
| [tools/format.py](tools/format.py) | **SRT time formatting.** `format_srt_time()` — converts float seconds to `HH:MM:SS,mmm` SRT format. |
| [tools/export.py](tools/export.py) | **Subtitle export.** `export_srt()` — writes SRT with index + timestamps; cues with `end <= start` are clamped to `MIN_CUE_DUR` (40 ms) so an invalid cue can never make Premiere abort the import. `export_txt()` — writes plain text or SRT-format text. `export_word_level()` — debug-only word-level SRT/TXT _(currently commented out)_. |
| [tools/download_models.py](tools/download_models.py) | **Model pre-downloader.** One-shot script to download Silero VAD, Wav2Vec2, NLTK, and YAMNet data to local cache so the pipeline runs fully offline. |
| [tools/segment.py](tools/segment.py) | **LLM segmentation engine.** `segment_words()` runs the 10-phase algorithm (see [docs/segmentation_pipeline.md](docs/segmentation_pipeline.md)). Segments carry their global word range (`ws`/`we`), and every phase keeps that range (falling back to `_locate_words()` only when it is missing); Phase 8 splits (run-on re-punctuation + pause split); Phase 9 merges (branch A: conjunction fragments via LLM, batched by 20; branch B: sub-0.2 s cues glued to the next cue, rule-based); Phase 10 emergency-splits; `_finalize_segments()` enforces validity (`end <= start` → 40 ms), the 0.2 s display floor and no-overlap; cues still over the word/char/duration limits are only counted (`over_limit`) — Phase 10 does the splitting. |
| [tools/audit.py](tools/audit.py) | **Post-export audit.** `audit_srt()` reports invalid cues, overlaps, short/long cues, internal silence, duplicate cues, conjunction fragments and token coverage against the word cache; `transcribe.py` prints an `[AUDIT]` summary after every export, plus one `[AUDIT] WARN` line per warning (`[AUDIT] skipped (...)` if the audit itself fails). Standalone CLI: `python -m tools.audit <file.srt> [--words <cache.json>]` (exit code `1` when warnings are reported). |
| [tools/seg_rules.py](tools/seg_rules.py) | **Rule-based segmentation helpers.** `_comma_split()`, `_conjunction_split()`, and `_find_ambiguous_conjunctions()` — pure rule logic extracted from `tools/segment.py` (no LLM dependency). |
| [tools/seg_diff.py](tools/seg_diff.py) | **Character-diff for LLM punctuation.** `_build_char_to_word()`, `_find_new_breaks()`, `_find_new_commas()` — maps LLM-added punctuation back to input word indices using `difflib.SequenceMatcher`. |
| [tools/non_split_bigrams.py](tools/non_split_bigrams.py) | **Phrase protection.** `NON_SPLIT_BIGRAMS` set (~5700 entries) of fixed expressions, phrasal verbs, and collocations that must not be split across subtitle segments. `would_break_phrase()` look-up used by the Phase 4 break filter, Phase 7 conjunction split and Phase 8 recursive split (Phases 5/6/9/10 do not consult it). |
| [tools/vad_patch.py](tools/vad_patch.py) | **Gap- & music-aware VAD merge patch.** Replaces whisperx `Vad.merge_chunks` with a data-driven cutter (adaptive gap, music boundary, music-interior, cap-with-overlap). Emits overlap regions and retry twin windows for music-masked islands — consumed by `tools/extract.py` dedup — plus extra decode windows for speech the VAD never saw (YAMNet speech evidence minus decoded windows). |
| [tools/llama/](tools/llama/) | **llama.cpp binaries.** Pre-compiled `llama-server.exe` + CUDA 12 DLLs for local LLM inference. Excluded from git — see [Setup → llama.cpp Binary](#llamacpp-binary). |

### `docs/` directory

| File | Purpose |
|------|---------|
| [docs/segmentation_pipeline.md](docs/segmentation_pipeline.md) | **10-phase LLM segmentation algorithm doc (English).** Full algorithm flow chart and detailed description of all 10 phases, guard mechanisms, and LLM call summary. |
| [docs/segmentation_pipeline_CN.md](docs/segmentation_pipeline_CN.md) | **10-phase LLM segmentation algorithm doc (Chinese).** Same content as above in Chinese. |
| [docs/transcription_n_translation.md](docs/transcription_n_translation.md) | **Transcription & translation technical implementation (English).** Design rationale, parameter choices, and code walkthrough for the ASR-to-alignment-to-segmentation pipeline and the translation factory backend. |
| [docs/transcription_n_translation_CN.md](docs/transcription_n_translation_CN.md) | **Transcription & translation technical implementation (Chinese).** Same content as above in Chinese. |
| [docs/models_n_performance.md](docs/models_n_performance.md) | **Models & performance (English).** Hardware requirements, LLM selection guide, and benchmark status. |
| [docs/models_n_performance_CN.md](docs/models_n_performance_CN.md) | **Models & performance (Chinese).** Same content as above in Chinese. |

---

## Setup

### Prerequisites

| Category | Examples | Install method |
|----------|----------|---------------|
| **System tools** | NVIDIA driver (≥ CUDA 12.8), FFmpeg, Python venv | Manual (one-time) |
| **Python** | **3.10 (verified)**; 3.11–3.13 have wheels for every dependency; **do not use 3.14** (no cp314 wheel for torch 2.8.0+cu128) | Manual |
| **llama.cpp binary** | `llama-server.exe` | Download zip → extract to `tools/llama/` (see variant notes below) |
| **Pre-downloaded models** | faster-whisper-large-v3, Phi-4 GGUF | Manual download to `models/` |
| **Auto-downloaded models** | Silero VAD, Wav2Vec2, NLTK, YAMNet | `python tools/download_models.py` |

> **GPU vs CPU**: The entire pipeline (ASR + alignment + LLM) **auto-detects CUDA and falls back to CPU** if no GPU is available. No special flags needed — just choose the right llama.cpp variant below.

### NVIDIA Driver & CUDA

This project depends on PyTorch CUDA 12.8 (see `torch==2.8.0+cu128` in `requirements.txt`), which **requires a compatible NVIDIA driver** for GPU acceleration.

| Requirement | Notes |
|-------------|-------|
| **NVIDIA GPU** | Architecture ≥ Maxwell (GTX 900 series or newer), minimum 4 GB VRAM (8 GB+ recommended) |
| **NVIDIA Driver** | Version ≥ **R570** (or newer) |
| **CUDA Toolkit** | **Not required.** PyTorch ships its own CUDA runtime — `torch==2.8.0+cu128` includes the necessary `cudart` and `cublas` libraries. A sufficiently recent NVIDIA driver is all you need. |
| **No GPU / CPU mode** | The pipeline auto-detects CUDA and falls back to CPU when unavailable (slower). No additional configuration needed. |

To verify, run `nvidia-smi` and check the **CUDA Version** line at the top. If it's below 12.8 or `nvidia-smi` produces no output, update your driver from [NVIDIA Driver Downloads](https://www.nvidia.com/Download/index.aspx).

### FFmpeg

Required by Whisper for audio extraction.

```powershell
winget install Gyan.FFmpeg
# or: choco install ffmpeg
# or download from https://ffmpeg.org/download.html and add to PATH
# CN mirror: https://mirrors.tuna.tsinghua.edu.cn/ffmpeg/
```

Verify: `ffmpeg -version`

### Python Virtual Environment

```powershell
# Create .venv (Python 3.10; 3.11–3.13 also work, 3.14 does not)
python -m venv .venv
# Activate
.venv\Scripts\activate

# 0) Upgrade pip first: the pip 23.0.1 bundled with Python 3.10 decodes
#    requirements.txt with the system locale codec (GBK on a Chinese Windows)
#    and aborts on any non-ASCII byte. The file is pure ASCII by now; this is
#    belt and braces.
python -m pip install -U pip

# 1) Install the CUDA 12.8 build of PyTorch first (+cu128 is not on PyPI)
pip install torch==2.8.0+cu128 torchaudio==2.8.0+cu128 torchvision==0.23.0+cu128 `
  --index-url https://download.pytorch.org/whl/cu128

# 2) Then the rest (requirements.txt contains pure-PyPI packages only)
pip install -r requirements.txt
# CN mirror (optional, applies to step 2 only)
pip install -r requirements.txt --index-url https://mirrors.aliyun.com/pypi/simple/
```

> Do **not** put `--extra-index-url https://download.pytorch.org/whl/cu128` back into `requirements.txt`. pip merges candidates from every index and keeps the best version, and the pytorch index also lists sympy / networkx / typing_extensions pointing at `files.pythonhosted.org` — installing through a CN mirror then stalls on those unreachable links.

### Proxy (optional)

No proxy is configured by default. Set the standard environment variables before `pip`, `hf download`, or `python tools/download_models.py`:

```powershell
$env:HTTPS_PROXY = "http://127.0.0.1:7890"
$env:HTTP_PROXY  = "http://127.0.0.1:7890"
```

`download_models.py` prefers `ESRwLLM_HTTPS_PROXY` / `ESRwLLM_HTTP_PROXY`, then falls back to the standard variables above. The YAMNet hf-mirror URLs always go direct and only its official HuggingFace fallback uses the proxy; Silero, Wav2Vec2 and NLTK downloads follow the standard `HTTP(S)_PROXY` variables.

> The two NLTK tokenizer packages are fetched by `tools/download_models.py` itself (jsDelivr → ghfast.top → gh-proxy.com → ghproxy.net → official raw, the first four direct and the last one through the proxy) instead of calling `nltk.download()`. nltk ≥ 3.10.3 rejects a fetch as soon as `urllib.request.getproxies()` returns anything — and a lone `NO_PROXY` (`{'no': '127.0.0.1,...'}`, the default in many shells, IDEs and agent runtimes) already counts. Forcing `NLTK_ALLOW_PROXIED_URLOPEN=1` is not a fix either: with no real proxy configured nltk then opens a direct connection to `raw.githubusercontent.com` **without a socket timeout**, so on a network that blocks it the process hangs instead of failing. Downloading the ZIPs ourselves keeps the proxy choice, a 30 s per-mirror timeout and the mirror fallback under control.

```powershell
# Optional project-specific override
$env:ESRwLLM_HTTPS_PROXY = "http://127.0.0.1:7890"
python tools/download_models.py
```

### llama.cpp Binary

[llama.cpp](https://github.com/ggerganov/llama.cpp) provides the local LLM inference engine. Choose the variant matching your hardware:

| Your setup | Download zip |
|-----------|--------------|
| **NVIDIA GPU (CUDA 12.x)** | `llama-bNNNN-bin-win-cuda12.4-x64.zip` (e.g. [b9888](https://github.com/ggml-org/llama.cpp/releases/tag/b9888)) |
| **CPU only / no GPU** | `llama-bNNNN-bin-win-cpu-x64.zip` (same release page) |

1. Go to the [llama.cpp releases](https://github.com/ggerganov/llama.cpp/releases) page
   - CN accelerator proxy: `https://ghproxy.com/https://github.com/ggml-org/llama.cpp/releases`
2. Download the zip for your setup
3. Extract **all files** into `tools/llama/`

> **Note**: The release page also lists a **"CUDA 12.4 DLLs"** package (`cudart-llama-bin-win-cuda-12.4-x64.zip`, ~750 MB). This is an optional supplement — it provides NVIDIA's official cuBLAS libraries which can give slightly better GPU performance than `ggml-cuda.dll`'s built-in implementation. You don't need it; the standard CUDA build works fine on its own. If you do download it, extract the 3 DLLs into the same `tools/llama/` folder.

### Models

Place these in the `models/` directory:

```text
models/
├── faster-whisper-large-v3/     # ~3 GB, from HuggingFace
└── *.gguf                       # LLM models (Phi-4, etc.)
```

Download links for the LLM GGUF models: [docs/models_n_performance.md](docs/models_n_performance.md).

**faster-whisper-large-v3:**

```powershell
pip install huggingface-hub

# Method A — default download
hf download Systran/faster-whisper-large-v3 --local-dir models/faster-whisper-large-v3

# Method B — CN mirror (hf-mirror.com), faster in China
# Windows PowerShell:
$env:HF_ENDPOINT = "https://hf-mirror.com"
hf download Systran/faster-whisper-large-v3 --local-dir models/faster-whisper-large-v3

# Or manually download via mirror direct link:
# https://hf-mirror.com/Systran/faster-whisper-large-v3/tree/main
```

**YAMNet (music detection):** auto-downloaded by `tools/download_models.py` → `models/yamnet/` — see [Auto-download](#auto-download).

### Auto-download

```powershell
python tools/download_models.py
```

> If download is slow, set the mirror before running: `$env:HF_ENDPOINT = "https://hf-mirror.com"`

Downloads to `models/hub/` (Silero VAD, Wav2Vec2, NLTK) and `models/yamnet/` (YAMNet):

| Model | Size | Used by | Description |
|-------|------|---------|-------------|
| **Silero VAD** | ~35 MB | whisperx (VAD) | Voice Activity Detection — finds speech segments in audio |
| **Wav2Vec2 (base 960h)** | ~360 MB | WhisperX align | Phoneme-level word timestamp alignment |
| **NLTK punkt + punkt_tab** | ~64 MB on disk (~17 MB download) | WhisperX alignment (internal) | Sentence boundary detection for phoneme-level forced alignment |
| **YAMNet** | ~16 MB | music_detect (YAMNet scan) | Music-region detection + concurrent-speech evidence for the hallucination filter |

**YAMNet (music detection):**

The pipeline runs one YAMNet pass over the audio to locate music (used to cut chunks at real content boundaries) and concurrent-speech evidence (used to keep real speech spoken over music from the hallucination filter). `download_models.py` installs the monolithic `yamnet.onnx` into `models/yamnet/`; `tools/music_detect.py` runs it through `onnxruntime`.

The packaged exe already bundles YAMNet (under `_internal/models/yamnet/`), so this step is only needed for source installs.

---

## Quick Start

```powershell
# 1. Transcribe a single file (accepts mp4/mkv/avi/mov/wav/mp3/m4a/flac)
python scripts/transcribe.py -i input/input.mp4

# 2. Translate existing subtitles (auto-detects SRT or TXT)
python scripts/translate.py -i output/input.srt

# 3. Transcribe + translate in one command
python main.py -i input/input.mp4 -translate true

# 4. Transcribe + translate with different backends
python main.py -i input/input.mp4 -translate true -seg_backend local -transl_backend deepseek

# 5. Process all videos in a folder
python batch.py

# 6. Batch with translation
python batch.py -translate true
```

---

## Usage

### 1. LLM Backend & Shared Configuration

Both the **segmentation pipeline** (`scripts/transcribe.py`) and the **translation engine** (`scripts/translate.py`) share a unified LLM call layer. Available backends:

| Backend | API format | Default model | Auth |
|---------|-----------|---------------|------|
| `local` | llama-server subprocess | `phi-4` | — |
| `deepseek` | Auto-detect: OpenAI `/chat/completions` **or** Anthropic Messages | `deepseek-flash` | `openai_api_key` |
| `openai` | OpenAI-compatible | `gpt-6.1-terra` | `openai_api_key` |
| `qwen` | OpenAI-compatible | `qwen3.8-max` | `openai_api_key` |
| `gemini` | OpenAI-compatible | `gemini-3.8-flash` | `openai_api_key` |
| `anthropic` | Anthropic Messages | `claude-opus-5-5` | `anthropic_api_key` |

> **Local backend note:** `llama-server` always starts with `-c 4096` (context), `-t 12` (threads) and port `8088`. Before starting, the pipeline **kills any process already listening on that port** (`_free_port()`), so do not run another service there.

Backend URLs, default models, and local model definitions (GGUF filename, layer count, chat template, reasoning flag) are configured in [`llm_config.json`](llm_config.json) — see [transcription_n_translation.md](docs/transcription_n_translation.md) - "1.6 ``llm_config.json`` Configuration Reference" for the full field reference.

**API keys and custom base URL** sit at the top of [llm_config.json](llm_config.json) (structure sketch, `//` comments not present in the real file):

```jsonc
{
    "openai_api_key": "",
    "anthropic_api_key": "",
    "api_base_url": "",
    "backends": {
        // online API backends — see table above
    },
    "local_models": {
        // local GGUF models
    }
}
```

The API key fields (`openai_api_key`, `anthropic_api_key`, `api_base_url`) are **shared** — they apply to both segmentation backend and translation backend. Translation-specific fields (`target_lang`, `target_lang_code`, etc.) are configured in [translate_config.json](translate_config.json) and detailed in [transcription_n_translation.md](docs/transcription_n_translation.md) - "3.1 Translation Configuration".

Or use the `.env` file for API keys (place at project root as `.env`): **only takes effect when the corresponding key fields in `llm_config.json` are left empty**

```ini
# ── LLM backend API keys (shared by segmentation & translation) ──

OPENAI_API_KEY=sk-your-key-here

# Anthropic-specific (only needed when backend is anthropic)
ANTHROPIC_API_KEY=sk-ant-your-key-here

# Optional: custom OpenAI-compatible base URL (fallback for api_base_url)
API_BASE_URL=

```

`API_BASE_URL` follows the same rule: it is used only when `api_base_url` in `llm_config.json` is empty.

### 2. `scripts/transcribe.py` — Transcription pipeline

```powershell
python scripts/transcribe.py -i <input> [options]
```

Transcribes audio/video to aligned word-level timestamps via WhisperX + Wav2Vec2, then segments the words into subtitle blocks via LLM. Produces SRT + TXT.
On re-run loads a word-level JSON cache (`cache/<stem>_words.json`) to skip the transcription + alignment step. The cache records the enhancement/recovery/alignment signatures plus a word-pipeline fingerprint (AST of the word-producing code + every word-affecting parameter); any change discards it and the file is re-transcribed (`[CACHE] ... re-transcribing`). For more details see [transcription_n_translation.md](docs/transcription_n_translation.md) - "2. Transcription Pipeline".

#### Arguments

| Argument | Default | Description |
|----------|---------|-------------|
| `-i, --input <path>` | `input/input.mp4` | Input video or audio file (.mp4/.mkv/.avi/.mov/.wav/.mp3/.m4a/.flac) |
| *(positional)* | — | `python scripts/transcribe.py input/x.mp4` is equivalent to `-i input/x.mp4` |
| `-o, --output <path>` | `output/<stem>.srt` | Output SRT file path |
| `-seg_backend <name>` | `local` | Segmentation backend. See [1. LLM Backend & Shared Configuration](#1-llm-backend-shared-configuration) for available options. |
| `-seg_model <name>` | per-backend | Model for segmentation (e.g. `phi-4`, `gpt-6.1-terra`; default per backend) |
| `-gpu_layers, -gpu-layers <N>` | auto-detect | Number of local LLM layers to offload to GPU (0 = CPU only) |
| `-no_cache, -no-cache` | — | Disable word-level `.json` cache (caching is enabled by default) |
| `-recover_vad_gaps` | `true` | Add decode windows where YAMNet hears speech outside every VAD window (`true` / `false`) |

The cue limits are currently hard-coded in `scripts/transcribe.py`: `max_words` 25, `max_chars` 100, `max_dur` 9.0 s, `min_words` 4. There are no CLI flags for them.

#### Pipeline

```text
Input video
  │
  ├─ 1. Audio decoding + YAMNet music scan + speech-gated gain
  ├─ 2. WhisperX ASR (faster-whisper-large-v3 + Silero VAD, gap- & music-aware chunk merge + VAD-gap recovery)
  ├─ 3. Island lead-in recovery + speech-evidence hallucination filter
  ├─ 4. Wav2Vec2 phoneme-level forced alignment (numbers verbalised before alignment)
  ├─ 5. Word dedup (overlap-window + window-seam + VAD-gap recovery + cross-segment text overlap) & timestamp fixing
  ├─ 6. LLM punctuation & segmentation (configured via -seg_backend / -seg_model)
  │      Phase 1-3:   Rule-based grouping (native .?! groups, overlength marks, blocks)
  │      Phase 4:     LLM fill missing punctuation (chunked + context)
  │      Phase 5:     Build segments from all breaks (native .?! + LLM-added)
  │      Phase 6:     Comma-based force-split (segments ≥2 words; clause commas only, both sides ≥ min_words)
  │      Phase 7:     Conjunction split (rules for but/so/or/and+clause starter; LLM only for ambiguous and/so/or)
  │      Phase 8:     Split — run-on re-punctuation (recursive LLM) then pause split (>1.5 s silence)
  │      Phase 9:     Merge — (A) conjunction fragments (LLM classifier, batched)
  │                            (B) orphan cues <0.2 s glued to the next cue (rule-based)
  │      Phase 10:    Emergency split (words / chars / duration), then near-duplicate dedup
  └─ 7. Export SRT + TXT
```

#### Output files

| File | Description |
|------|-------------|
| `output/<stem>.srt` | Subtitle file with timestamps |
| `output/<stem>.txt` | SRT-format text (index + timecodes) |
| `cache/<stem>_words.json` | Cached ASR word data (reused on re-run) |

#### Examples

```powershell
# Default
python scripts/transcribe.py -i input/input.mp4

# Custom output path
python scripts/transcribe.py -i input/input.mp4 -o D:/output/lecture.srt

# GPU-free LLM segmentation (CPU only)
python scripts/transcribe.py -i input/input.mp4 -gpu_layers 0

# Use an online LLM for segmentation
python scripts/transcribe.py -i input/input.mp4 -seg_backend openai -seg_model gpt-6.1-terra

# No caching
python scripts/transcribe.py -i input/input.mp4 -no_cache
```

---

### 3. `scripts/translate.py` — Language translation

Translates SRT (preserving timecodes) or plain TXT files using a **local LLM** (via llama-server) or any of **5 online API backends**.
Auto-detects input format by content — SRT files keep their timecodes, TXT files are treated as plain text lines.

Two translation modes are available:
- **`accurate`** (default): **Recommended for local models**.
- **`flexible`**: **Recommended for online API backends**. `allow_flexible_word_order` and `allow_simplify_wording` are only effective in this mode.

For detailed mechanics and window parameters see [transcription_n_translation.md](docs/transcription_n_translation.md) - "3.3.1 Translation Mode".

```powershell
python scripts/translate.py -i <input> [options]
```

#### Arguments

| Argument | Default | Description |
|----------|---------|-------------|
| `-i, --input <path>` | **(required)** | Input `.srt` or `.txt` file (auto-detects format by content) |
| `-o, --output <path>` | auto | Output file path |
| `-transl_backend <name>` | `local` | Translation backend. Same options as scripts/transcribe.py. |
| `-transl_model <name>` | per-backend | Model for the selected backend. Same options as scripts/transcribe.py. |
| `-src_lang <name>` | `English` | Source language name (only English supported for now). Overrides `source_lang` in translate_config.json. |
| `-tgt_lang <name>` | `Chinese` | Target language name. Overrides `target_lang` in translate_config.json. Auto-completes `-tgt_lang_code` if omitted. |
| `-tgt_lang_code <code>` | `CN` | Language code for filename suffix. Overrides `target_lang_code` in translate_config.json. Auto-completes `-tgt_lang` if omitted. |
| `-mode <name>` | `accurate` | Translation mode: `accurate` (2 lines/batch) or `flexible` (4 lines/batch, with timecodes) |
| `-max_merge_chars <N>` | no limit | Maximum characters in a merged translation output (CJK characters count as 1 each). Overly long merges are rejected and repaired via the three-level fallback (time-ratio split → accurate 2-line → single-line); the middle level runs only in `flexible` mode. |
| `-max_merge_gap <N>` | no limit | Maximum time gap (seconds) between consecutive subtitles in a merged group. Merges with a larger inter-line gap are rejected. Timecoded input only. |
| `-gpu_layers, -gpu-layers <N>` | auto-detect | Number of local LLM layers to offload to GPU (0 = CPU only). Same as scripts/transcribe.py |

#### Examples

```powershell
# Local Phi-4 — Translate TXT to Chinese (default)
python scripts/translate.py -i output/input.txt
# → output/input_CN.txt

# Local Phi-4 — Translate SRT (preserves timecodes)
python scripts/translate.py -i output/input.srt
# → output/input_CN.srt + output/input_CN.txt

# Online backends
python scripts/translate.py -i output/input.srt -transl_backend deepseek
python scripts/translate.py -i output/input.srt -transl_backend openai -transl_model gpt-6.1-terra
python scripts/translate.py -i output/input.srt -transl_backend anthropic -transl_model claude-opus-5-5

# Translate to Japanese using DeepSeek (flexible mode)
python scripts/translate.py -i output/input.txt -transl_backend deepseek -tgt_lang Japanese -tgt_lang_code JP -mode flexible

# Custom output path (TXT input → .txt output; -o sets dir + filename stem, extension auto-selected)
python scripts/translate.py -i output/input.txt -o D:/output/lecture_JP

# Override source language
python scripts/translate.py -i output/input.txt -src_lang English -tgt_lang Chinese
```

---

### 4. `main.py` — Orchestrator (transcribe + translate)

```powershell
python main.py -i <input> [options]
```

`main.py` is the **orchestrator** that imports and calls `scripts.transcribe.transcribe_file()` and/or `scripts.translate.translate_file()` in a single run.
It does **not** re-implement the pipelines — it calls the same functions the standalone scripts expose.

| `-transcribe` | `-translate` | Behaviour |
| ------------ | ----------- | --------- |
| `true` (default) | `false` (default) | Transcribe only (ASR + segment → SRT/TXT) |
| `true` | `true` | Transcribe, then translate the SRT |
| `false` | `true` | Translate-only (input must be `.srt` or `.txt`) |
| `false` | `false` | Error: at least one must be enabled |

#### Arguments

| Argument | Default | Description |
|----------|---------|-------------|
| `-i, --input <path>` | `input/input.mp4` | Input file (video/audio for transcribe, `.srt`/`.txt` for translate-only) |
| *(positional)* | — | `python main.py input/x.mp4` is equivalent to `-i input/x.mp4` |
| `-o, --output <path>` | `output/<stem>.srt` / `output/<stem>_CN.srt` | Transcribe mode: same as scripts/transcribe.py. Translate-only mode: `-o` sets the directory + filename stem and is used **as-is** — the language suffix is **not** appended (write it into the stem, or omit `-o` to get `output/<stem>_CN.srt`) |
| `-transcribe` | `true` | Enable transcription (`true`/`false`) |
| `-translate` | `false` | Enable translation (`true`/`false`) |
| `-seg_backend <name>` | `local` | Same as scripts/transcribe.py |
| `-seg_model <name>` | per-backend | Same as scripts/transcribe.py |
| `-transl_backend <name>` | `local` | Same as scripts/translate.py |
| `-transl_model <name>` | per-backend | Same as scripts/translate.py |
| `-src_lang <name>` | `English` | Same as scripts/translate.py |
| `-tgt_lang <name>` | `Chinese` | Same as scripts/translate.py |
| `-tgt_lang_code <code>` | `CN` | Same as scripts/translate.py |
| `-mode <name>` | `accurate` | Same as scripts/translate.py |
| `-max_merge_chars <N>` | no limit | Same as scripts/translate.py |
| `-max_merge_gap <N>` | no limit | Same as scripts/translate.py |
| `-gpu_layers, -gpu-layers <N>` | auto-detect | Same as scripts/transcribe.py and scripts/translate.py |
| `-no_cache, -no-cache` | — | Same as scripts/transcribe.py |
| `-recover_vad_gaps` | `true` | Same as scripts/transcribe.py (VAD-gap recovery) |

> **Note:** `-mode` requires `-translate true`. Passing it without translation prints an error and exits.

#### Examples

```powershell
# Transcribe only (default)
python main.py -i input/input.mp4

# Transcribe + translate to Chinese (local Phi-4)
python main.py -i input/input.mp4 -translate true

# Transcribe + translate with online API (flexible mode)
python main.py -i input/input.mp4 -translate true -transl_backend deepseek -mode flexible

# Translate-only (existing subtitles)
python main.py -transcribe false -translate true -i output/lecture.srt

# Different models for segmentation vs translation
python main.py -i input/input.mp4 -translate true -seg_backend local -seg_model phi-4 -transl_backend openai -transl_model gpt-6.1-terra
```

---

### 5. `batch.py` — Batch processing

Process all matching files in a folder, one at a time in isolated subprocesses (each file gets its own CUDA context — no VRAM leak between files).

Supports both video (.mp4, .mkv, .avi, .mov) and audio (.wav, .mp3, .m4a, .flac) inputs via the `-ext` argument.

Only **one extension per run** is processed: `-ext` takes a single value, and files with other extensions in the same folder are skipped — the run prints `Skipped N file(s) not matching .mp4` so nothing is dropped silently. The scan is **not recursive**: subfolders are ignored, so point `-i` at the exact folder. Output names come from the file stem (`output/<stem>.srt`, `cache/<stem>_words.json`), so avoid two same-named files with different extensions in one folder.

```powershell
python batch.py [options]
```

#### Arguments

| Argument | Default | Description |
|----------|---------|-------------|
| `-i, --input <dir>` | `input/` | Input folder |
| `-o, --output <dir>` | `output/` | Output folder |
| `-ext <ext>` | `.mp4` / `.srt` / `.txt` | File extension to search for (e.g. `.mp3`, `.wav`, `.mkv`). Single value only — one extension per run. Defaults to `.mp4` when transcribe is on, `.srt` & `.txt` in translate-only mode. |
| `-transcribe` | `true` | Same as main.py |
| `-translate` | `false` | Same as main.py |
| `-seg_backend <name>` | `local` | Same as scripts/transcribe.py |
| `-seg_model <name>` | per-backend | Same as scripts/transcribe.py |
| `-transl_backend <name>` | `local` | Same as scripts/translate.py |
| `-transl_model <name>` | per-backend | Same as scripts/translate.py |
| `-src_lang <name>` | `English` | Same as scripts/translate.py |
| `-tgt_lang <name>` | `Chinese` | Same as scripts/translate.py |
| `-tgt_lang_code <code>` | `CN` | Same as scripts/translate.py |
| `-mode <name>` | `accurate` | Same as scripts/translate.py |
| `-max_merge_chars <N>` | no limit | Same as scripts/translate.py |
| `-max_merge_gap <N>` | no limit | Same as scripts/translate.py |
| `-gpu_layers, -gpu-layers <N>` | auto-detect | Same as scripts/transcribe.py and scripts/translate.py |
| `-no_cache, -no-cache` | — | Same as scripts/transcribe.py |
| `-recover_vad_gaps` | `true` | Same as scripts/transcribe.py (VAD-gap recovery) |

#### Examples

```powershell
# Process all MP4s in input/
python batch.py

# Custom folders
python batch.py -i D:/videos -o D:/output

# Handle MKV files
python batch.py -ext .mkv

# Process audio files (MP3, WAV)
python batch.py -ext .mp3
python batch.py -ext .wav

# Mixed audio + video in one folder: run once per extension
python batch.py -ext .mp4
python batch.py -ext .mp3

# Batch + translate all files (local Phi-4)
python batch.py -translate true

# Batch + translate with online API (flexible mode)
python batch.py -translate true -transl_backend deepseek -transl_model deepseek-flash -mode flexible

# Batch translate-only (existing subtitles). Pin .srt so stray .txt notes or
# manifests in the folder are not treated as subtitles.
python batch.py -transcribe false -translate true -i D:/subtitles/ -o D:/subtitles_translated/ -ext .srt -transl_backend deepseek

# Online segmentation + local translation (not recommended)
python batch.py -seg_backend openai -seg_model gpt-6.1-terra -translate true
```

## Supported input formats

`.mp4`, `.mkv`, `.avi`, `.mov`, `.wav`, `.mp3`, `.m4a`, `.flac`

---

## Directory structure

```text
RwLLM/
├── main.py                 # Orchestrator — transcribe + translate in one command
├── batch.py                # Batch processing entry
├── translate_config.json   # Translation user configuration
├── llm_config.json         # LLM backend & model configuration
├── README.md               # English documentation (This file)
├── README_CN.md            # Chinese documentation
├── requirements.txt
├── packaging.spec          # PyInstaller build (main.exe / translate.exe / batch.exe)
├── LICENSE
├── .gitignore
├── tests/                  # Unit tests (python -m unittest discover -s tests)
├── scripts/
│   ├── transcribe.py       # Transcription pipeline (ASR → align → segment → export)
│   └── translate.py        # Translation pipeline (6 backends, accurate/flexible modes)
├── models/
│   ├── hub/                        # Local model cache
│   │   ├── checkpoints/            # Wav2Vec2 alignment model (~360 MB)
│   │   ├── nltk_data/              # NLTK punkt tokenizers (~64 MB)
│   │   └── snakers4_silero-vad_master/  # Silero VAD (~35 MB)
│   ├── yamnet/                     # YAMNet model (~16 MB, from download_models.py)
│   ├── faster-whisper-large-v3/    # ASR model (~3 GB)
│   └── *.gguf           # LLM models for segmentation & translation (Phi-4, etc.)
├── docs/
│   ├── segmentation_pipeline.md           # 10-phase LLM segmentation algorithm (English)
│   ├── segmentation_pipeline_CN.md        # 10-phase LLM segmentation algorithm (Chinese)
│   ├── transcription_n_translation.md     # Transcription & translation technical implementation (English)
│   ├── transcription_n_translation_CN.md  # Transcription & translation technical implementation (Chinese)
│   ├── models_n_performance.md            # Models & performance (English)
│   └── models_n_performance_CN.md         # Models & performance (Chinese)
├── tools/
│   ├── llama/
│   │   └── llama-server.exe        # llama.cpp inference server (CUDA)
│   ├── __init__.py                 # Package marker
│   ├── config.py                   # Environment & GPU configuration
│   ├── env_check.py                # FFmpeg & CUDA verification
│   ├── llm_call.py                 # Unified LLM call layer (all backends)
│   ├── extract.py                  # Word extraction + dedup (overlap/seam/recovery)
│   ├── cache.py                    # Word-level JSON cache
│   ├── format.py                   # SRT time formatting
│   ├── export.py                   # SRT / TXT export
│   ├── download_models.py          # Auto-download script
│   ├── segment.py                  # LLM segmentation engine (10-phase)
│   ├── seg_rules.py                # Rule-based segmentation helpers
│   ├── seg_diff.py                 # Character-diff for LLM punctuation
│   ├── non_split_bigrams.py        # Phrase protection bigrams
│   ├── music_detect.py             # YAMNet music scan + two-tier hallucination filter
│   ├── audio_enhance.py            # Speech-gated gain (music not boosted unless overlapped)
│   ├── audit.py                    # Post-export SRT audit ([AUDIT] line)
│   ├── number_align.py             # Number verbalisation for Wav2Vec2 alignment
│   ├── vad_patch.py                # Gap-/music-aware VAD merge patch
│   └── _patch_transformers.py      # Transformers offline patch (internal)
├── input/                  # Default input folder
├── output/                 # Default output folder
└── cache/                  # Word-level ASR cache
```

### Tests

The repository ships with unit tests under `tests/` (alignment regression, cue policy, number alignment, segment index, Phase 9, timestamps, word pipeline):

```powershell
python -m unittest discover -s tests
# optional, if pytest is installed
pytest tests
```

### Packaging

`packaging.spec` builds a single `dist/ESRwLLM/` directory with three launchers sharing one `_internal/` folder:

```text
dist/ESRwLLM/
├── main.exe          # transcribe + translate
├── translate.exe     # translation only
├── batch.exe         # batch processing
└── _internal/        # shared dependencies (tools/, torch/, whisperx/, models/hub/)
```

```powershell
pyinstaller packaging.spec
```

`models/hub/` (Silero VAD, Wav2Vec2, NLTK) and `models/yamnet/yamnet.onnx` are bundled; the Whisper ASR model is copied next to the executables. `llm_config.json`, `translate_config.json`, `input/`, `output/` and `cache/` stay next to the `.exe` so users can edit them.

---

## FAQ

### `UnicodeEncodeError: 'gbk' codec can't encode ...` on a Chinese Windows console

Every entry point (`main.py` / `batch.py` / `scripts/transcribe.py` / `scripts/translate.py`) calls `configure_stdio()` from `tools/config.py`, which switches stdout/stderr to UTF-8 with `errors="replace"`, so this should no longer abort a run. If you call the project from another script, fall back to:

```powershell
chcp 65001
$env:PYTHONIOENCODING = "utf-8"
```

### `pip install` hangs on `files.pythonhosted.org`

`requirements.txt` deliberately contains no PyTorch index any more. If you re-add `--extra-index-url https://download.pytorch.org/whl/cu128`, pip merges candidates from both indexes and the pytorch index also lists `sympy` / `networkx` / `typing_extensions` pointing at `files.pythonhosted.org`, so a mirror-based install stalls on those unreachable links. Use the two-step install from [Python virtual environment](#python-virtual-environment) instead: install PyTorch with `--index-url https://download.pytorch.org/whl/cu128` first, then `pip install -r requirements.txt`.

### Transcription runs on CPU although an NVIDIA GPU is installed

`pip install -r requirements.txt` on its own never gets the CUDA build: `+cu128` does not exist on PyPI, whisperx only asks for `torch~=2.8.0`, and pip is happy to satisfy that with the CPU-only wheel — no warning, no error, silent CPU. `tools/env_check.py` now detects exactly this case (`torch.version.cuda is None` while `nvidia-smi -L` lists a GPU) and prints the reinstall command. The fix is step 1 of the two-step install above.

### `UnicodeDecodeError: 'gbk' codec can't decode byte 0xNN` while installing requirements

pip ≤ 23.x (including the 23.0.1 bundled with Python 3.10) decodes a requirements file with the **system locale** encoding instead of UTF-8, so a single em dash in a comment aborts the whole install on a Chinese Windows. `requirements.txt` is kept strictly ASCII for this reason; still run `python -m pip install -U pip` first, as the install guide says.

### The proxy is set but model downloads still fail

`tools/config.py` only adds `github.com` / `huggingface.co` / `pytorch.org` to `NO_PROXY` when no proxy is configured. Set `$env:ESRwLLM_FORCE_DIRECT = "1"` to force direct connections; otherwise check whether another tool already wrote those hosts into `NO_PROXY`.

### `python tools/download_models.py` reports `3 / 4 models ready`

NLTK download and verification are now confined to `models/hub/nltk_data` (no more scanning `C:\nltk_data`, `D:\nltk_data`, `E:\nltk_data`), and a healthy `punkt.zip` is no longer deleted and re-downloaded. When offline with the data already extracted, the script keeps what is there and reports success.

---

## License

This project is licensed under the [MIT License](LICENSE).
