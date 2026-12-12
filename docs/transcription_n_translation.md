# Transcription & Translation Technical Implementation

This document describes the technical implementation details of speech transcription (ASR → alignment → post-processing) and translation (local/online LLM) in this project. Usage instructions already covered in the README are not repeated.

---

## 1. LLM Backend Infrastructure

Both the segmentation pipeline and the translation engine share a unified LLM call layer. This section describes the backends, the call interface, and shared configuration — everything related to how LLM inference is performed, regardless of the consumer.

### 1.1 Overall Architecture

All LLM interaction in the project is delegated to [`tools/llm_call.py`](../tools/llm_call.py), which provides a common `chat()` interface across three backend types:

```
tools/llm_call.py              # Unified LLM call layer
  ├─ LLMCallLocal              # Local llama-server subprocess
  ├─ LLMCallOpenAI             # OpenAI-compatible API (DeepSeek, OpenAI, Qwen, Gemini)
  └─ LLMCallAnthropic          # Anthropic Messages API

tools/segment.py               # Segmentation pipeline (10-phase)
  └─ segment_words()           # Punctuation infill + conjunction classification
       └─ llm_call.chat()      # via create_llm_call() factory

scripts/translate.py           # Translation engine
  └─ translate()               # Sliding-window translation
       └─ llm_call.chat()      # via create_llm_call() factory
```

The `LLMCall.chat()` interface accepts `system`, `user`, `max_tokens`, `temperature`, and `cache_prompt` parameters, normalising the differences across backends internally.

[`create_llm_call()`](../tools/llm_call.py) factory selects the appropriate class based on the backend name:

```python
def create_llm_call(backend, model=None, api_key="", base_url="", gpu_layers=None):
    if backend == "local":
        m = model or "phi-4"
        return LLMCallLocal(model=m, gpu_layers=gpu_layers)
    if backend not in BACKEND_DEFAULTS:
        raise ValueError(f"Unknown backend: {backend!r}. "
                         f"Available: local, {', '.join(BACKEND_DEFAULTS)}")
    cfg = BACKEND_DEFAULTS[backend]
    m = model or cfg["default_model"]
    if backend == "anthropic":
        if not api_key:
            print("  [WARN] anthropic_api_key is not set")
        return LLMCallAnthropic(model=m, api_key=api_key, base_url=base_url)
    if backend == "deepseek":
        base = base_url or cfg["base_url"]  # from llm_config.json
        if "anthropic" in base.lower():
            return LLMCallAnthropic(model=m, api_key=api_key, base_url=base)
    return LLMCallOpenAI(backend=backend, model=m, api_key=api_key, base_url=base_url)
```

### 1.2 Local Backend

#### 1.2.1 Available Models

Available local models and their GGUF files, layer counts, chat templates, and reasoning flags are listed in [1.6 ``llm_config.json`` Configuration Reference](#16-llm_configjson-configuration-reference).

#### 1.2.2 llama-server Subprocess Management

`LLMCallLocal` manages the lifecycle of a `llama-server.exe` child process:

**Start** — [`LLMCallLocal.start()`](../tools/llm_call.py):
```python
cmd = [
    self.server_path, "-m", self.model_path,    # GGUF model path
    "--port", str(self.port),
    "-t", str(self.num_threads),                 # CPU threads
    "-c", str(self.context_size),                # Context length
    "--cont-batching",                            # Continuous batching
    "-ngl", str(self.gpu_layers),                 # GPU layers
]
self.server_proc = subprocess.Popen(..., creationflags=subprocess.CREATE_NO_WINDOW)
```

After launch, it polls the `/health` endpoint, waiting up to 120s for the service to become ready.

**Inference** — [`LLMCallLocal.chat()`](../tools/llm_call.py):
```python
r = requests.post(
    f"{self.server_url}/completion",
    json={
        "prompt": prompt,           # Formatted full prompt
        "n_predict": n_pred,        # Dynamic prediction length (mapped from max_tokens param)
        "temperature": temperature,  # Low temperature → deterministic output
        "cache_prompt": cache_prompt,  # KV-cache reuse (optional)
    },
    proxies=NO_PROXY,               # Bypass system proxy for local server
    timeout=120,                    # Single inference timeout
)
```

> **Note:** `temperature` defaults to `0`; consumers pass their own value at call time. `n_predict` falls back to `max(64, len(user) // 4 + 30)` when `max_tokens` is unspecified, but consumers such as the translation engine always pass an explicit value.
>
> **Note (thinking suppression):** When using a reasoning model (a model in `_REASONING_MODELS`, currently only `qwen3.5-9b`), [`LLMCallLocal.chat()`](../tools/llm_call.py) automatically appends a thinking/chain-of-thought suppression instruction to the system prompt **before** template wrapping. This mirrors the API-level `body["thinking"] = {"type": "disabled"}` used for online backends (see [1.3.1 OpenAI-Compatible Backend](#131-openai-compatible-backend-llmcallopenai)), but works at the prompt level since the `/completion` endpoint has no API parameter for thinking control. The same model list also drives `strip_reasoning()` post-processing (see [3.3.4 LLM Call](#334-llm-call)).

**Stop** — [`LLMCallLocal.stop()`](../tools/llm_call.py): Four-level shutdown:
1. `proc.terminate()` + 5s wait
2. If that fails → `proc.kill()` + 3s wait
3. If still alive → `taskkill /F /PID` force terminate
4. If the port is still occupied → `taskkill /F /T /PID` force terminate the process tree

#### 1.2.3 Automatic GPU Layer Detection: [`auto_gpu_layers()`](../tools/llm_call.py)

```python
def auto_gpu_layers(model="phi-4"):
    try:
        import torch
    except ImportError:
        return 0
    if not torch.cuda.is_available():
        return 0

    n_layers = _MODEL_LAYERS.get(model, 0)
    if n_layers == 0:
        return 0
    model_file = _MODEL_REGISTRY.get(model)
    if not model_file:
        return 0
    model_path = os.path.join(_APP_DIR, "models", model_file)
    if not os.path.exists(model_path):
        return 0

    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.free",
             "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=10,
            creationflags=subprocess.CREATE_NO_WINDOW,
        )
        free_mib = int(out.stdout.strip().splitlines()[0].strip())
        available = free_mib / 1024.0 - 1.2   # GB, minus 1.2 GB buffer
    except Exception:
        try:
            props = torch.cuda.get_device_properties(0)
            available = props.total_memory / 1e9 - 1.5
        except Exception:
            return 0
    model_size = os.path.getsize(model_path) / 1e9
    if available <= 0 or model_size <= 0:
        return 0
    per_layer = model_size / n_layers * 1.1
    return max(0, min(n_layers, int(available / per_layer)))
```

First queries actual free VRAM via nvidia-smi (minus 1.2 GB buffer for CUDA context + KV cache), falling back to CUDA total_memory estimate (minus 1.5 GB).

### 1.3 Online Backends

#### 1.3.1 OpenAI-Compatible Backend: [`LLMCallOpenAI`](../tools/llm_call.py)

Uses the `/chat/completions` endpoint uniformly, constructing the standard `system` + `user` message format:

```python
headers = {"Content-Type": "application/json"}
if self.api_key:
    headers["Authorization"] = f"Bearer {self.api_key}"

body = {
    "model": self.model,
    "messages": [
        {"role": "system", "content": system},
        {"role": "user", "content": user},
    ],
    "temperature": temperature,
    "max_tokens": max_tokens,
}
# DeepSeek defaults to thinking mode which eats the token budget;
# explicitly disable it when using DeepSeek.
if self.backend == "deepseek":
    body["thinking"] = {"type": "disabled"}

r = requests.post(
    f"{self.base_url}/chat/completions",
    json=body,
    headers=headers,
    timeout=120,
    proxies=NO_PROXY,
)
```

**Compatibility handling:** DeepSeek V4 enables thinking mode by default, which consumes the token budget and results in an empty `content` field. It automatically adds `body["thinking"] = {"type": "disabled"}` to disable it.

All supported backends share a single client implementation, differing only in `base_url` and default model. See [1.6 ``llm_config.json`` Configuration Reference](#16-llm_configjson-configuration-reference) for the full backend list and their base URLs.

#### 1.3.2 Anthropic Backend: [`LLMCallAnthropic`](../tools/llm_call.py)

Uses the Anthropic Messages API format, which differs from the OpenAI-compatible format:

```python
r = requests.post(
    f"{self.base_url}/v1/messages",
    json={
        "model": self.model,
        "system": system,                    # Top-level system parameter
        "messages": [{"role": "user", "content": user}],
        "temperature": temperature,
        "max_tokens": max_tokens,
        "thinking": {"type": "disabled"},
    },
    headers={
        "x-api-key": self.api_key,
        "anthropic-version": "2023-06-01",
        "Content-Type": "application/json",
    },
    timeout=120,
    proxies=NO_PROXY,
)
```

**Special handling:** DeepSeek supports two API formats; the code automatically determines whether to use OpenAI format or Anthropic Messages format based on whether `api_base_url` contains `"anthropic"` (see the [`create_llm_call()`](../tools/llm_call.py) DeepSeek branch). Backend base URLs and default models are listed in [1.6 ``llm_config.json`` Configuration Reference](#16-llm_configjson-configuration-reference).

### 1.4 Prompt Template Formatting

For local inference, the `system` and `user` strings must be wrapped in the model-specific chat template before being sent to `/completion`. This is handled by [`_fmt_prompt()`](../tools/llm_call.py), which dispatches via the `_MODEL_TEMPLATES` dictionary by model name:

```python
# Template mappings are loaded from llm_config.json at startup:
# {"phi-4": "phi", "qwen3.5-9b": "qwen", "ministral-3-8b": "ministral", ...}
_MODEL_TEMPLATES = _LLM_CONFIG["model_templates"]

def _fmt_prompt(system, user, model="phi-4"):
    tmpl = _MODEL_TEMPLATES.get(model, "phi")
    # ...
```

**Phi-4 template** (default fallback):
```
<|system|>
{system}
<|end|>
<|user|>
{user}
<|end|>
<|assistant|>
```

**Qwen ChatML template** (qwen3.5-9b):
```
<|im_start|>system
{system}
<|im_end|>
<|im_start|>user
{user}
<|im_end|>
<|im_start|>assistant
```

**Ministral template** (ministral-3-8b, ministral-3-14b-instruct):
```
[SYSTEM_PROMPT]{system}[/SYSTEM_PROMPT]
[INST]{user}[/INST]
```

For online API backends, system/user messages are passed through native API fields and do not go through this function.

### 1.5 Shared Configuration

The following fields sit at the top of [`llm_config.json`](../llm_config.json) and configure the LLM backend connection. They are shared across both the segmentation and translation pipelines:

| Field | Type | Default | Description |
| ----- | ---- | ------- | ----------- |
| `openai_api_key` | string | `""` | API key for OpenAI-compatible backends (deepseek, openai, qwen, gemini). Can also be set via `OPENAI_API_KEY` in `.env`. |
| `anthropic_api_key` | string | `""` | API key for the Anthropic backend. Can also be set via `ANTHROPIC_API_KEY` in `.env`. |
| `api_base_url` | string | `""` | Custom API base URL. When empty, uses each backend's official default endpoint. Can also be set via `API_BASE_URL` in `.env`. |

### 1.6 ``llm_config.json`` Configuration Reference

[``llm_config.json``](../llm_config.json) stores all LLM backend and local model definitions in a single file, loaded by [``tools/llm_call.py``](../tools/llm_call.py) at startup. The shared API credential fields (`openai_api_key`, `anthropic_api_key`, `api_base_url`) sit at the top of the file — see [1.5 Shared Configuration](#15-shared-configuration). Edit this file to add or change backends and models without modifying source code or re-packaging.

**``backends``** — Online API backends:

| Key | ``base_url`` | ``default_model`` |
|-----|-------------|-------------------|
| ``deepseek`` | ``https://api.deepseek.com`` | ``deepseek-flash`` |
| ``openai`` | ``https://api.openai.com/v1`` | ``gpt-6.1-terra`` |
| ``qwen`` | ``https://dashscope-intl.aliyuncs.com/compatible-mode/v1`` | ``qwen3.8-max`` |
| ``gemini`` | ``https://generativelanguage.googleapis.com/v1beta/openai`` | ``gemini-3.8-flash`` |
| ``anthropic`` | ``https://api.anthropic.com`` | ``claude-opus-5-5`` |

To add a new backend, add a key under ``backends`` with its ``base_url`` and ``default_model``.
The backend name then becomes usable wherever a ``-seg_backend`` / ``-transl_backend`` argument is accepted.

**``local_models``** — Local GGUF models (served via llama-server):

| Key | ``gguf`` | ``layers`` | ``template`` | ``reasoning`` |
|-----|---------|----------|------------|--------------|
| ``phi-4`` | ``phi-4-Q4_K_M.gguf`` | 40 | ``phi`` | ``false`` |
| ``qwen3.5-9b`` | ``Qwen3.5-9B-Q8_0.gguf`` | 32 | ``qwen`` | ``true`` |
| ``ministral-3-8b`` | ``Ministral-3-8B-Instruct-2512-Q8_0.gguf`` | 34 | ``ministral`` | ``false`` |
| ``ministral-3-14b-instruct`` | ``Ministral-3-14B-Instruct-2512-Q5_K_M.gguf`` | 40 | ``ministral`` | ``false`` |

| Field | Description |
|-------|-------------|
| ``gguf`` | GGUF filename, looked up in the ``models/`` directory relative to the project root. |
| ``layers`` | Total transformer layers in the model — used by GPU layer auto-detection (see [1.2.3 Automatic GPU Layer Detection](#123-automatic-gpu-layer-detection-auto_gpu_layers)). |
| ``template`` | Chat template family name, maps to a prompt formatter in ``tools/llm_call.py`` (see [1.4 Prompt Template Formatting](#14-prompt-template-formatting)). Supported values: ``phi``, ``qwen``, ``ministral``. |
| ``reasoning`` | Whether this model is a reasoning/thinking model. For the **local** backend it injects a suppression instruction into the system prompt. Online backends ignore the flag: suppression is decided by backend type (DeepSeek sends ``thinking: {"type": "disabled"}``, Anthropic always does), so a reasoning model served through OpenAI/Qwen/Gemini gets none. |

To add a new local model: place its GGUF file in ``models/``, then add an entry under
``local_models`` with the correct layer count and an appropriate chat template.

---

## 2. Transcription Pipeline

### 2.1 Overall Flow

```
Input audio/video
  │
  ├─ FFmpeg audio decoding ([check_ffmpeg()](../tools/env_check.py))
  ├─ YAMNet music scan ([YamNetScan()](../tools/music_detect.py))
  ├─ Speech-gated gain ([enhance_speech()](../tools/audio_enhance.py))
  ├─ VAD-gap recovery windows (YAMNet speech minus decoded windows, see [2.3.1 VAD-Gap Recovery])
  ├─ WhisperX batch transcription (faster-whisper-large-v3 + Silero VAD,
  │    gap- & music-aware chunk merging via [vad_patch.py](../tools/vad_patch.py))
  ├─ Island lead-in recovery ([resolve_retry_segments()](../tools/extract.py))
  ├─ Speech-evidence hallucination filter ([filter_hallucinations()](../tools/music_detect.py), adaptive thresholds from the primary decode)
  ├─ Wav2Vec2 phoneme-level forced alignment (numbers verbalised first)
  ├─ Seam re-alignment ([_repair_seam_alignment()](../scripts/transcribe.py)) + cross-segment dedup ([_dedup_cross_segment_words()](../scripts/transcribe.py))
  ├─ Word dedup ([dedup_overlap_words()](../tools/extract.py) + [dedup_seam_words()](../tools/extract.py) + [dedup_recovery_words()](../tools/extract.py))
  ├─ Timestamp post-processing ([fix_word_timestamps()](../tools/extract.py))
  ├─ LLM segmentation (10 phases, see [segmentation_pipeline.md](segmentation_pipeline.md))
  └─ Export SRT + TXT
```

### 2.2 Audio Decoding & YAMNet Music Scan

[`transcribe_file()`](../scripts/transcribe.py) decoding + scan section — converts the video to a waveform, runs one YAMNet pass, and feeds the music layout into the merge patch:

```python
audio = load_audio(str(video_path))
scan = YamNetScan(audio)
music_regions = scan.music_regions()

set_min_gap(min_gap)
set_music_regions(music_regions)
set_speech_scan(scan)
set_recover_options(recover)
```

`load_audio()` decodes the input to a 16 kHz mono float waveform (via FFmpeg). [`YamNetScan`](../tools/music_detect.py) then runs a single YAMNet pass over it — the AudioSet 521-class YAMNet classifier, evaluated on CPU with a 0.48 s hop / 0.96 s window — and exposes three outputs:

- **`music_regions()`** — high-confidence *music* intervals (`[(start, end)]`): frames whose music-class score exceeds 0.30 while no competing speech class exceeds 0.40, aggregated into runs of at least 2 frames (0.96 s) with interior gaps of at most 2 frames (0.96 s) filled. These reinforce chunk boundaries (Layer 1, see [2.3 VAD Chunk Merging (gap- & music-aware)](#23-vad-chunk-merging-gap--music-aware)).
- **`speech_peak(start, end)`** — the peak YAMNet speech-class score inside an interval (0..1). Real speech frames score ~0.45–1.0; pure music/silence ~0.02–0.15. This is the discriminator for Layer 2's hallucination filter (see [2.6 Speech-Evidence Hallucination Filter (Layer 2)](#26-speech-evidence-hallucination-filter-layer-2)).
- **`frame_scores()`** — the raw `(hop_seconds, speech_scores, music_scores)` arrays behind the two methods above. The speech-gated gain and VAD-gap recovery reuse this same pass instead of running YAMNet again.

YAMNet runs as the **monolithic** `yamnet.onnx` model (raw-waveform input) through `onnxruntime` on CPU. `download_models.py` installs it under `models/yamnet/`; the packaged exe bundles the same file under `_internal/models/yamnet/`.

`set_min_gap()`, `set_music_regions()`, `set_speech_scan()`, and `set_recover_options()` configure the merge patch (see [2.3 VAD Chunk Merging (gap- & music-aware)](#23-vad-chunk-merging-gap--music-aware)) before transcription, so the music layout, speech scan data, and recovery options are known when the decode windows are assembled.

### 2.2.1 Speech-Gated Gain

Whisper's log-mel frontend applies no per-file loudness normalisation, so a quiet speech track enters the network below the level the model was trained on. Whole-file peak/RMS normalisation is the wrong fix on videos with music: the music sets the peak, the gain is spent on it, and pushing the mix to full scale clips.

[`enhance_speech()`](../tools/audio_enhance.py) therefore boosts **speech only**:

| Step | Behaviour |
|------|-----------|
| Speech gate | Silero VAD intervals ∪ YAMNet speech frames (score ≥ 0.15); VAD intervals are expanded by 0.25 s and the combined mask is dilated by another 0.25 s (VAD edges ≈ 0.5 s, YAMNet-only frames 0.25 s), minus music-only regions shrunk by 0.35 s |
| Gain | Speech level is estimated **per 30 s block** (voiced frames only) toward `-20 dBFS`, capped at `+12 dB`; block gains are smoothed over 3 s, so a file whose level drifts is evened out without pumping |
| Music-only frames | gain = 1.0 — untouched apart from a ~50 ms crossfade where the gain resumes; the 0.35 s guard strip is re-gated as music unless YAMNet still hears speech there. A residual peak above 1.0 after smoothing scales the whole waveform down (music included) |
| Peak guard | Per-frame cap (`PEAK_CEIL = 0.95`), re-applied against the local peak maximum after smoothing, so a fade into a loud neighbour cannot clip |
| Edges | Gain curve smoothed in the linear domain, with a 50 ms fade at mask edges |

The CLI runs the gain on every transcription; `transcribe_file(enhance=False)` remains available for programmatic callers. All of its tuning values (`TARGET_DBFS`, `MAX_BOOST_DB`, `BLOCK_S`, `SMOOTH_S`) are code constants, not CLI options — the same policy as the VAD and confidence thresholds.

**Limits:** a time-domain gain cannot separate speech *over* music — inside an overlap the gain raises both, so SNR there is unchanged. Overlap regions are safe (peak-guarded) but neutral. If the smoothed gain still leaves a peak above 1.0, the whole waveform is scaled down proportionally (`stats["trimmed"]`, logged as `| global trim applied`) instead of being clipped.

YAMNet still runs on the **original** levels (it expects a nominal `[-1, 1]` waveform), and the gain is derived from that scan. The enhanced array is what Whisper decodes and what `whisperx.align()` receives — passing the file path to `align()` would re-read the unenhanced audio. A file whose speech already sits at the target is left untouched; the run prints `[ENH] skipped (speech already at target)`.

### 2.3 VAD Chunk Merging (gap- & music-aware)

whisperx's stock `Vad.merge_chunks` merges VAD sub-segments *greedily by length* — it only cuts a chunk when the accumulated span exceeds `chunk_size` (30 s). On videos with music between speech, a long music stretch can get packed together with the surrounding speech into one ~28 s block, collapsing word timestamps to the block start and producing music-hallucinated words. [`tools/vad_patch.py`](../tools/vad_patch.py) replaces `merge_chunks` with a version that also cuts on data-driven boundaries:

| Cut condition | Meaning |
|---------------|---------|
| **Gap > H** (adaptive high cut line) | `H = max(min_gap, 1.5 × median(all inter-subsegment gaps))`. The median is robust to 20–30 s music gaps, so H lands in the *tail* of each video's gap distribution rather than its dense core — the cut line follows the video's own pause rhythm, removing the fixed-threshold knife-edge (a ±1 s change in `min_gap` no longer flips a dozen cuts). |
| **Short adjacent sub-segment** | Gap in `(min_gap, H]` with a very short adjacent sub-segment is still cut: merging a short isolated utterance into a longer window makes whisper drop it (a short utterance is the first casualty of an over-long window). This safeguard only ever *keeps* cuts, never adds merges. |
| **Music boundary in the gap** | A YAMNet music region starts strictly inside a gap > 0.8 s → real content boundary. The 0.8 s floor guards against YAMNet's 0.48 s hop placing a boundary inside ~0-gap mid-speech. |
| **Music interior to the chunk** | A substantial music region (≥ 2 s) lies strictly *inside* the accumulated chunk and the next sub-segment crosses past its end → cut at the music *end*, so post-music speech opens a fresh window. Without it, wav2vec2 forced alignment compresses the post-music words. Skipped when the pre-music span already exceeds the cap, and pre-empted when a natural gap already separates the music. |

`chunk_size` is kept purely as an upper cap — whisper's 30 s mel window crashes whisperx on longer input. The patch is installed at import time (`import tools.vad_patch` before `model.transcribe()`), and because both the Silero and Pyannote subclasses delegate to `Vad.merge_chunks`, one patch covers both VAD paths.

Two side-effects of this merge matter for word dedup (see [2.8 Word Deduplication](#28-word-deduplication)):

- **Overlap windows**: at a cap-forced mid-sentence cut, whisper's window drops the chunk's *tail* words (~1–2 s). The next window overlaps back into that tail by `_OVERLAP = 2.0` s, so whisper re-decodes the dropped words at its (reliable) window START. The overlap regions are recorded (`get_overlap_regions()`) and consumed by `dedup_overlap_words()`. Natural-boundary cuts need no overlap — the tail there is silence.
- **Retry twins**: a window that starts at a short speech island over/after music clips the island's leading words (Silero VAD lags the music-masked onset). For such candidates the merge also emits an *extended* twin window starting `_RETRY_LEAD = 1.2` s earlier, so the masked audio enters the decode. A twin is only emitted when the window starts exactly at its first sub-segment (±0.01 s), the previous window ends more than `_RETRY_GAP_MIN = 1.0` s earlier, the start lies inside music or within `_RETRY_MUSIC_AFTER = 1.0` s of its end, and the extended span stays under `_RETRY_MAX_WIN = 29.8` s. The pairs are recorded (`get_retry_windows()`) and resolved downstream (see [2.5 Island Lead-in Recovery (retry-and-keep)](#25-island-lead-in-recovery-retry-and-keep)).

### 2.3.1 VAD-Gap Recovery

Silero is precise but recalls poorly on dialogue buried in music or SFX: on a music-heavy film a large share of the spoken words can sit outside every decode window. Whisper itself decodes those spans correctly, so this pass does not enhance anything — it gives the decoder audio it never saw.

The candidate mask is the disagreement between two independent detectors, both already running:

| Signal | Answers | Role |
|--------|---------|------|
| Silero VAD | which audio is already being decoded? | coverage = merged window spans, padded by 0.25 s |
| YAMNet speech classes | where does a second model hear speech? | candidate frames, score ≥ 0.15 |

Candidate frames (0.48 s grid) outside coverage are grouped into runs, padded by 0.4 s on each side, then bridged when the padded gap is at most 1.2 s (i.e. raw gaps up to 2.0 s), and capped at 10 s per window — whisperx assigns a window's own bounds to the single segment it produces, so a long window would smear word timestamps. A run shorter than `_RECOVER_MIN_DUR = 0.48` s (one YAMNet frame) is discarded, and a single-frame run is kept only when its peak score reaches `_RECOVER_SHORT_PEAK = 0.35`. Total recovery audio is budgeted at 30% of the file (highest speech score first); the first/highest-scoring window is always kept even if it alone exceeds the cap, so a music-only file cannot double the decode time in practice.

The windows are appended inside `merge_chunks`, so they are decoded in the same batched pass as the VAD windows; the retry-pair bookkeeping is untouched (`_RECOVERIES` is a separate list). Acceptance reuses the Layer-2 filter with thresholds derived from the **primary** decode only (recovery segments sit in music-heavy audio and would otherwise loosen the primary path): `conf_hard` always applies, and a segment below `conf_sus` is kept only when YAMNet `speech_peak ≥ 0.35`. Words duplicated at the padded edges of primary windows are removed by `dedup_recovery_words()`.

`-recover_vad_gaps false` disables the pass; the candidate threshold and cost cap are code constants (`_RECOVER_SPEECH_THR`, `_RECOVER_MAX_PCT`).

### 2.4 WhisperX Transcription

[`transcribe_file()`](../scripts/transcribe.py) model loading section — calls `whisperx.load_model()` to load faster-whisper-large-v3:

```python
model = whisperx.load_model(
    str(MODEL_PATH), device=device, compute_type=compute_type,
    asr_options={
        "beam_size": 5,              # Beam search width
        "temperatures": [0.0],        # Deterministic decoding (no temperature sampling)
        "no_speech_threshold": 0.38,  # Skip threshold for silent segments
        "compression_ratio_threshold": 2.4,  # Prevent repetitive output
        "condition_on_previous_text": False,  # Decode each segment independently
        "word_timestamps": False,     # Don't use Whisper's built-in word timestamps (use Wav2Vec2 instead)
    },
    language="en",                   # Fixed to English
    vad_method="silero",             # Use Silero VAD for voice activity detection
    vad_options={
        "vad_onset": 0.500,          # Speech start sensitivity
        "vad_offset": 0.363,         # Speech end sensitivity
    },
    download_root=str(BASE_DIR / "models"),
)
```

Transcription runs in batches (`batch_size=4`); the VAD sub-segments produced with these options are merged by the patched, gap-/music-aware `merge_chunks` (see [2.3 VAD Chunk Merging (gap- & music-aware)](#23-vad-chunk-merging-gap--music-aware)).

**Design Rationale:**

- **Silero VAD** replaces Whisper's built-in VAD. Silero is a lightweight (~35 MB) PyTorch model that slides a window over audio to detect voice activity. WhisperX splits VAD-detected speech segments into chunks and feeds each independently to Whisper, yielding more precise results than processing the entire audio at once.
- **`word_timestamps=False`** — Whisper can output word-level timestamps natively, but accuracy is poor (typically off by hundreds of milliseconds). The project disables built-in timestamps and uses Wav2Vec2 for dedicated forced alignment to achieve phoneme-level precision.
- **`condition_on_previous_text=False`** — Each decoding chunk is processed independently, preventing errors from propagating backward from earlier segments.

### 2.5 Island Lead-in Recovery (retry-and-keep)

Both the main window and its extended twin (see [2.3 VAD Chunk Merging (gap- & music-aware)](#23-vad-chunk-merging-gap--music-aware)) are decoded by whisper; [`resolve_retry_segments()`](../tools/extract.py) resolves each pair to the better decode:

```python
retry_pairs = get_retry_windows()
if retry_pairs:
    n_pre = len(result["segments"])
    result["segments"] = resolve_retry_segments(result["segments"], retry_pairs)
    print(f"[RETRY] island lead-in: {n_pre} -> {len(result['segments'])} segments")
```

whisperx reports each decoded segment's start/end exactly as the window bounds, so segments are matched to a pair by their (rounded) span. The extended decode wins **only** when `_retry_prefer_ext()` is satisfied:

* it has strictly more normalized tokens than the main decode,
* every main token still appears in order (nothing dropped — the recovered block is a *superset*),
* the recovered leading block is short (`max_extra_words=10`) — a 1–2 s phrase, not a hallucinated music-lyric run,
* its confidence is not markedly worse (`avg_logprob` within 0.3 of the main decode).

Normalization is token-based (`_retry_tokens()`): lowercased, punctuation-stripped, with spoken-word equivalences ("going to"→"gonna", number words→digits) matching the eval harness — so a re-decode that merely re-punctuates or re-orders the same words is still recognized as the same content. A dead-band lead-in that *drops* words fails the subset check and is discarded, so the mechanism never regresses the baseline.

### 2.6 Speech-Evidence Hallucination Filter (Layer 2)

Whisper occasionally emits confident-sounding but hallucinated segments over music or silence. [`filter_hallucinations()`](../tools/music_detect.py) drops those whose `avg_logprob` is too low to trust, in two tiers: below `conf_hard` a segment is dropped unconditionally; between `conf_hard` and `conf_sus` it is dropped **unless** YAMNet sees concurrent speech in its span:

```python
result["segments"] = filter_hallucinations(
    result["segments"], scan,
    conf_hard=conf_hard, conf_sus=conf_sus,
    speech_evidence=speech_evidence,
)
```

Two thresholds gate a segment:

| Threshold | Default (adaptive) | Behaviour |
|-----------|--------------------|-----------|
| `conf_hard` | `-0.60` (or P2) | `avg_logprob` below this → dropped everywhere (clear garbage). |
| `conf_sus` | `-0.35` (or P15) | below this → dropped **unless** YAMNet's `speech_peak` over the segment's span ≥ 0.35 (real speech spoken over music is protected). |

**Adaptive thresholds (only-lower):** when no explicit thresholds are passed, both are computed as the *minimum* of the fixed value and a low percentile (P2 / P15) of this file's own `avg_logprob` distribution. Normal videos (median ~ −0.07…−0.09, min > −0.53; measured on this machine's test footage) are unaffected; on difficult audio a fixed threshold would drag real low-confidence speech into the suspicious/drop zones. Thresholds only ever get *lower*, never raised.

### 2.7 Wav2Vec2 Phoneme-Level Forced Alignment

[`transcribe_file()`](../scripts/transcribe.py) alignment section:

```python
aligned_segments = _align_with_numbers(
    result["segments"], align_model, align_metadata, audio_asr, device,
    progress_cb=_inplace_progress("Aligning"),
)
n_seam = _repair_seam_alignment(
    aligned_segments, align_model, align_metadata, audio_asr, device)
n_boundary = _dedup_cross_segment_words(aligned_segments)
result = {"segments": aligned_segments}
```

**How it works:**

Wav2Vec2 (base 960h, ~360 MB) is a self-supervised speech model pre-trained on LibriSpeech 960h. The `align()` function in WhisperX operates as follows:

1. Decomposes each Whisper output text segment into a phoneme sequence
2. Generates a phoneme-level probability matrix over the corresponding audio segment using Wav2Vec2
3. Applies **Viterbi decoding** to find the most likely phoneme boundaries
4. Maps phoneme boundaries back to word boundaries (words are sequences of consecutive phonemes)

The resulting word timestamps are accurate to the phoneme level (~10-30ms precision), far exceeding Whisper's native output.

> **NLTK's role**: Before alignment, WhisperX uses NLTK's `punkt` tokenizer to split each ASR segment into individual sentences, then aligns each sentence as a whole against the audio. Sentence-level alignment provides more phoneme context than word-by-word alignment, improving boundary accuracy.

**Numbers are verbalised before alignment.** Wav2Vec2's CTC dictionary has no digit characters, and WhisperX maps unknown characters to a *wildcard* emission column built from the per-frame maximum non-blank score. A digit token therefore costs almost nothing to emit anywhere: the Viterbi path can consume it early and finish the sentence before the speech ends, compressing every following word into the audio before the number. Measured on the Serum 2 video:

- `… up to 256 frames in a wavetable.` ended at **25.55 s**, although `frames in a wavetable` is spoken **26.3–28.0 s**;
- `We go up to 256.` ended at **64.13 s**, cutting the final "six" (**~64.2–64.8 s**).

[`tools/number_align.py`](../tools/number_align.py) expands each numeric token to its spoken form for the alignment call (`256` → `two hundred and fifty six`), then merges the aligned words back onto the original token (first start, last end, mean score). With that, the same two segments end at **28.07 s** and **64.79 s**. The expansion is conservative: plain integers, decimals, percentages, ordinals, decades and years are rewritten; anything else (e.g. `MP3`, `20-30`) is left alone. Because one original token can cover several spoken words, [`fix_word_timestamps()`](../tools/extract.py) skips words containing digits.

**Seam repair after alignment.** Two overlapping decode windows can stretch the earlier segment's tail past the start of the next segment (observed: `in C3.` ending 1.7 s after `the first slice…` begins). [`_repair_seam_alignment()`](../scripts/transcribe.py) re-aligns a segment whose end exceeds the next segment's start by more than `min_overlap = 0.5` s (segments shorter than 0.3 s are skipped). The new timing is accepted only when the words are non-empty, monotonic, start no earlier than the segment start − 0.05 s and end no later than the next start + 0.01 s; otherwise the original timing is kept. Successful repairs print `[ALIGN] re-aligned N seam-stretched segment(s)`.

### 2.8 Word Deduplication

The overlap windows, retry twins, and VAD-gap recovery windows re-decode audio that was already decoded once (a cap-cut chunk's tail, a kept retry window's trailing edge, or the padded edge of a primary window), so the same spoken words can appear twice in the word stream with different timestamps. Three passes remove the duplicates. Overlap and seam duplicates keep the **later** copy (it came from the overlapping window's reliable START); recovery-window dedup instead always keeps the **primary** decode and drops the recovered copy. A fourth pass ([2.8.5 Cross-Segment Text-Overlap Dedup](#285-cross-segment-text-overlap-dedup)) removes words that Whisper repeated at the boundary between two adjacent segments. Genuine repeats (including disfluencies inside a single window) are never touched.

#### 2.8.1 Comparison Key: [`_dedup_key()`](../tools/extract.py)

```python
def _dedup_key(text):
    """Punctuation-stripped token used to compare two words for duplication."""
    return "".join(_WORD_RE.findall(unicodedata.normalize("NFKC", text).lower()))
```

A plain lowercased comparison keeps punctuation, so `"spread."` vs `"spread"` — the same spoken word, one copy with trailing punctuation — never matched and the duplicate survived. Stripping punctuation aligns the comparison with retry's `_retry_tokens`; the apostrophe is preserved so `it's` / `its` still differ.

#### 2.8.2 Overlap-Window Dedup: [`dedup_overlap_words()`](../tools/extract.py)

Runs only inside the recorded overlap regions ± 0.35 s (from `get_overlap_regions()`), pairwise comparing words whose start times are within tolerance. When two words in a region share the same punctuation-stripped key, the **earlier** copy (window-1 tail) is dropped.

**Window-start hallucination fill:** the overlap re-decode can begin *mid-word*; whisper then pads the window START with a short invented phrase ("and you") that duplicates nothing real. The region's words are split into win1-tail / win2-head at the decode-window boundary — win2 overlaps *back* into win1, so its first word starts EARLIER than win1's last word: a backward jump in the otherwise-monotonic word stream (`seg_idx` is the whisper TEXT-segment index, not the window index, so it can't mark the boundary). Block2's leading unmatched words, up to its first word that matches a block1 word (the **anchor**), are that fill — they are dropped. The guard is the anchor itself: only when a block2 word matches a block1 word (win1's tail survived the cap cut) is anything dropped, so a region where win1 dropped its tail — win2's words are real recoveries — is untouched.

#### 2.8.3 Window-Seam Dedup: [`dedup_seam_words()`](../tools/extract.py)

The retry twins' trailing edge is a back-to-back window seam: the kept retry window ends exactly where the next window starts, so its last word is truncated at that edge and the next window decodes the same word *fully* at its reliable window START. A word duplicated across such a seam is dropped.

`seg_idx` alone can't tell a window seam from an intra-window sentence break (a single window can hold several text segments, split at sentence boundaries — a real "forgot about it." | "It was like…" break is NOT a seam and must survive). So this pass is **restricted to known seam times**: only a `seg_idx` change whose boundary lies within 0.5 s of a retry pair's trailing-end time (the `me` of each `(ms, me, xs, xe)` pair) is checked. At a matched seam, the earlier (edge-truncated) copy is dropped when the two words agree on punctuation-stripped text:

```python
seam_times = {me for (_ms, me, _xs, _xe) in get_retry_windows()}
if raw_words and seam_times:
    n_pre = len(raw_words)
    raw_words = dedup_seam_words(raw_words, seam_times)
```

#### 2.8.4 Recovery-Window Dedup: [`dedup_recovery_words()`](../tools/extract.py)

VAD-gap recovery windows are padded by 0.4 s on each side, so their words can duplicate a primary window's tail or head. The pass receives the `seg_idx` set of segments produced by recovery windows (recomputed after the hallucination filter, because dropping segments shifts the indices) and drops a recovered word when a primary word with the same punctuation-stripped key starts within 0.6 s. Primary words are never dropped, and recovered words are not compared with each other, so a genuine repeat inside a recovery window survives.

```python
if raw_words and recovery_idx:
    raw_words = dedup_recovery_words(raw_words, recovery_idx)
```

#### 2.8.5 Cross-Segment Text-Overlap Dedup

Whisper's adjacent ASR segments overlap in text: segment N's transcript ends with the words segment N+1 starts with. Alignment places both copies on real audio, so they become two back-to-back cues saying the same thing (the earlier build dropped them only because its stretched alignment could not fit them; keeping both produced 20+ duplicate cues).

[`_dedup_cross_segment_words()`](../scripts/transcribe.py) runs right after the seam repair and removes such a run from the **earlier** segment when

- the shared run is at least 3 tokens long (a 1–2 token overlap such as `I think` is left alone), and
- the two segments are at most 0.5 s apart (a phrase repeated after a real pause is kept).

The later copy always survives, so the words are not lost — they simply appear in the following cue, which is the behaviour of the previous build. The run prints `[ALIGN] dropped N word(s) duplicated at segment boundaries`.

### 2.9 Timestamp Post-processing: [`fix_word_timestamps()`](../tools/extract.py)

Wav2Vec2 forced alignment has a common issue: when a word is followed by a long pause or breath, the alignment algorithm sometimes includes the pause in the word's duration, inflating its timestamp.

**Algorithm (three-pass, split across two functions):**

```
Pass 1 — Trim abnormally long words:
  For each word i:
    - Take 10 words before and after as the local window
    - Compute the local median word duration in the window
    - Threshold = max(local_median × 5, 1.0s)
    - If current word duration > threshold:
        Clip end time to max(local_median × 3, 0.5s)
        And not beyond the next word's start time
    (words containing digits are skipped: "256" is one token but several
     spoken words, so its legitimate duration is far above the median)

Pass 2 — Resolve overlaps and decode-window seam inversions:
  If word i starts after word i+1 (small inversion ≤ 0.5 s):
      move word i back to finish where word i+1 starts
  elif word i starts after word i+1 (large inversion):
      keep its start, give it MIN_WORD_DUR; log as unreliable
  elif word i's end > word i+1's start:
      word i's end = word i+1's start (never before its own start)

Pass 3 — Validity floor:
  Every word with end <= start gets end = start + MIN_WORD_DUR (40 ms)
```

Passes 2 and 3 (and the `n < 3` special cases) live in `sanitize_word_timings()`, which `fix_word_timestamps()` calls; `segment_words()` also runs it on cached words, so a cache written by an older version is repaired without re-transcribing.

Pass 2 previously set `end = next.start` unconditionally. Across a decode-window seam (a recovery/retry window overlapping the primary window) the next word can start *before* the current word, so that clamp produced a negative duration — and Premiere refuses to import an SRT containing `00:24:36,758 --> 00:24:36,738`, dropping every later caption. The same guarantee is applied again at the segment level (`_finalize_segments()`) and in the SRT writer (`_cue_times()`), so a broken cue can never reach the file.

Benefits:
- Uses **local median** instead of a global fixed threshold, adapting to speech rate changes (narrow window during fast speech, wide window during slow speech)
- The 5× local median threshold ensures normal speech rate variation isn't incorrectly clipped
- Pass 2/3 guarantee a valid per-word duration; a large inversion (> 0.5 s) keeps its start and is only made valid, so the word-level timeline is not strictly monotonic there. Strict monotonicity is enforced at cue level by `_finalize_segments()` and in the SRT writer

### 2.10 Segmentation

After timestamp post-processing, the word list undergoes LLM-based segmentation to group words into subtitle segments. Every segment carries its global word index range (`ws`/`we`); phases keep that range and fall back to `_locate_words()` (timestamp match) only when it is missing, because word times are not monotonic across decode-window seams. `_check_partition()` logs when the ranges do not cover the word list exactly once (it does not abort), and it runs **before** the near-duplicate dedup, so the final SRT is a subsequence of the word list. `_finalize_segments()` applies, in order: validity (`end <= start` → 0.04 s), the 0.2 s display floor, overlap removal, and a **count** of cues still over `max_words`/`max_chars`/`max_dur` (Phase 10 does the splitting). The complete algorithm, guard mechanisms, and parameters are documented in [segmentation_pipeline.md](segmentation_pipeline.md).

Usage parameters (`-seg_backend`, `-seg_model`, `-gpu_layers`) are covered in the README.

### 2.11 Word-Level Data Cache

[`save_words_cache()` / `load_words_cache()` / `load_words_cache_meta()`](../tools/cache.py):

```python
def save_words_cache(all_words, cache_path, meta=None):
    payload = all_words if meta is None else {"meta": meta, "words": all_words}
    with open(cache_path, 'w', encoding='utf-8') as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
```

The ASR + alignment output is deterministic for the same audio file **and the same enhancement/recovery/alignment settings**, so caching avoids redundant re-computation. The `meta` block records three versioned signatures — `enhance{v, enabled}`, `recover{v, enabled}`, `align{v, numbers}` — plus a **word-pipeline fingerprint**. The fingerprint is a SHA-256 over the AST of every module and function that shapes the word list (`tools/audio_enhance.py`, `tools/extract.py`, `tools/vad_patch.py`, `tools/music_detect.py`, `tools/number_align.py`, and `_align_with_numbers` / `_repair_seam_alignment` / `_dedup_cross_segment_words` in `scripts/transcribe.py`) and over every parameter that changes the words (`min_gap`, `conf_hard`, `conf_sus`, `speech_evidence`, `enhance`, `recover`, the ASR model and its settings); the digest is truncated to its **first 32 hex characters (128 bit)** for storage. Comments and docstrings are excluded, so documentation edits do not invalidate a cache. When the fingerprint or any signature differs, the cache is ignored and the pipeline re-transcribes instead of silently reusing words produced by an older build. A cache written before this field existed is always rebuilt once. Legacy caches (plain word lists, no `meta`) are treated as stale for the same reason. The `-no_cache` flag controls whether to skip caching:
- First run: extracted word data is saved to `cache/<stem>_words.json`
- Subsequent runs (cache hit): skip ASR and alignment, load cached data directly into LLM segmentation

This saves minutes per run when debugging segmentation parameters without re-running ASR.

### 2.12 Export

[`export_srt()` / `export_txt()`](../tools/export.py) and [`format_srt_time()`](../tools/format.py):

- **`export_srt()`**: Iterates over the segments list, using `format_srt_time()` to convert float seconds to `HH:MM:SS,mmm` format. Any cue with `end <= start` is clamped to `MIN_CUE_DUR` (40 ms) so Premiere can never reject the rest of the file
- **`export_txt()`**: When `pure_text=False`, outputs full SRT format (with timecodes); when `pure_text=True`, outputs only the text for each segment
- **`format_srt_time()`**: Rounds the total time to whole milliseconds, so a value like `1.9999 s` becomes `00:00:02,000` instead of the invalid `00:00:01,1000`
- Both writers use `utf-8-sig` (UTF-8 with BOM) so Windows players detect the encoding
- **`audit_srt()`** ([tools/audit.py](../tools/audit.py)) runs after every export and prints an `[AUDIT]` summary line (plus one `[AUDIT] WARN` per warning; `[AUDIT] skipped (...)` if the audit itself fails): invalid cues, overlaps, <40 ms/<100 ms cues, >9 s cues, cues bridging >2 s of silence, conjunction fragments, near-duplicate cues and token coverage against the word cache. It is also runnable standalone (`python -m tools.audit file.srt --words cache/..._words.json`).

---

## 3. Translation Pipeline

### 3.1 Translation Configuration

[`translate_config.json`](../translate_config.json) fields that control translation behaviour:

| Field | Type | Default | Description |
| ----- | ---- | ------- | ----------- |
| `source_lang` | string | `"English"` | Source language name (only English supported for now; used in LLM prompts). Lower priority than CLI `-src_lang`. |
| `target_lang` | string | `"Chinese"` | Target language name (used in LLM prompts). Lower priority than CLI `-tgt_lang`. |
| `target_lang_code` | string | `"CN"` | Target language code (used in output filename suffix, e.g. `_CN.srt`). Lower priority than CLI `-tgt_lang_code`. |
| `add_punctuation` | bool | `false` | Whether to add sentence-ending punctuation to translations. When `false`, post-processing strips only sentence-ending punctuation (`。？！.!?`) from the end of each line — commas, colons, ellipsis, and internal punctuation are kept. |
| `allow_flexible_word_order` | bool | `false` | Whether to allow cross-line word reordering. **Only effective in `flexible` mode** — not passed to the LLM in `accurate` mode (cross-line reordering is disabled, but merging adjacent short lines is still allowed). Strongly recommended **for online API backends only** — may cause unstable line index shifts with local models. |
| `allow_simplify_wording` | bool | `false` | Whether to allow simplifying colloquial expressions. **Only effective in `flexible` mode** — not passed to the LLM in `accurate` mode. Strongly recommended **for online API backends only** — local models have limited ability to follow this instruction reliably. |
| `number_mode` | string | `"auto"` | Number format control. Options: `"auto"` (no special handling), `"src_lang"` (preserve original number formatting), `"digits"` (all numbers use Arabic digits), `"tgt_lang"` (numbers converted to target language native form). Available in all modes; local models may not always follow this instruction reliably due to performance limitations. For `"digits"` and `"tgt_lang"` with an English source, post-processing additionally rewrites standalone English number words (0–20) to the requested form (e.g. `"Episode twenty"` → `"Episode 20"`), guaranteeing cross-line consistency even when the LLM leaves a number untranslated — most often right after a glossary term preserved verbatim. |
| `space_between_cjk_and_latin` | bool / string | `"auto"` | CJK-Latin spacing control. `true`: insert spaces; `false`: strip spaces (override LLM habits); `"auto"`: leave LLM output unchanged. Only affects output formatting. |
| `glossary` | array | `[]` | Glossary terms — these words **must not** be translated and must be kept as-is. Available in all modes; local models may not always follow this instruction reliably due to performance limitations. |
| `custom_system_prompt` | string or null | `null` | Custom system prompt override. When non-null, fully replaces the auto-built system prompt. |
| `cache_prompt` | bool | `false` | Whether to enable LLM KV-cache reuse. Only the local llama-server backend supports it — API backends ignore the flag. May cause instruction drift in local models during long tasks — keep `false` for local. Mode-independent. |
| `overflow_fix` | bool | `true` | Enable overflow repair. When the LLM declares a merge whose range crosses the current translate window (`m_n >= actual_tr`), the affected pair is checked against `detect_threshold`; real overlaps are re-translated. Runs **before** drift. |
| `drift_fix` | bool | `false` | Enable content-drift repair. When the similarity gap between adjacent translations and their sources exceeds `detect_threshold`, the flagged lines are re-translated individually. Runs **after** overflow repair. |
| `detect_threshold` | number | `0.15` | Shared similarity-gap threshold for **both** overflow and drift detection. Always a number — enable/disable is controlled by `overflow_fix` / `drift_fix`, not by this value. When `translation_sim − source_sim` for a flagged pair exceeds this value, content is judged to genuinely overlap and single-line re-translation is triggered. Lower values are more sensitive. |
| `max_merge_chars` | number or null | `null` | Maximum character count for a merged translation output (`[N-M]`). When the LLM merges adjacent lines and the combined translation exceeds this limit, the merge is rejected and the lines are re-translated via a **three-level fallback** (time-ratio split first, accurate-mode 2-line groups second, single-line third). `null` disables the limit. Applies to all input types. Uses Python ``len()`` — CJK characters count as 1 each, same as ASCII. |
| `max_merge_gap_seconds` | number or null | `null` | Maximum time gap (seconds) for a merged subtitle group. The gap is measured as the **largest inter-line gap** between consecutive merged subtitles (not total span), so back-to-back subtitles don't trigger false positives. When the merged group's max gap exceeds this limit, the merge is rejected and lines are re-translated via three-level fallback. `null` disables the limit. Applies to timecoded input only; plain-text input is unaffected. |
| `merge_fix_preset` | string | `"strict"` | Tightness preset for the **Level-1 time-ratio split** (see [3.6 Merge Constraint Enforcement](#36-merge-constraint-enforcement)). `"strict"`: historical behavior — the punctuation search window is ±15% of the merged text length (bounded by `search_ratio`; `max_deviation` never engages); `"lenient"`: search window widened to ±30%, capped by `max_deviation` at ±25% — more over-length / over-gap merges split successfully at Level 1 (zero API cost), reducing how many lines fall through to Level 2/3 LLM re-translation. Unknown values fall back to `"strict"`. Only meaningful when at least one of `max_merge_chars` / `max_merge_gap_seconds` is set — with both `null` there are no merge violations and this preset has no effect. |

> **Note:** Enabling `overflow_fix`, `drift_fix`, `max_merge_chars`, or `max_merge_gap_seconds` makes the pipeline ask the LLM to re-translate previously translated text, which carries a risk of localized translation-quality degradation.

API credential fields (`openai_api_key`, `anthropic_api_key`, `api_base_url`) are documented in [1.5 Shared Configuration](#15-shared-configuration).

Model & backend configuration is stored in the external [``llm_config.json``](../llm_config.json) file — see [1.6 ``llm_config.json`` Configuration Reference](#16-llm_configjson-configuration-reference) for the complete field reference.

### 3.2 Input Parsing

[`parse_srt()` / `rebuild_srt()`](../scripts/translate.py)

**Parsing** `parse_srt()`: Scans line by line, matching index → timestamp line (`HH:MM:SS,mmm --> HH:MM:SS,mmm`) → text block, building a list of `{start, end, text}` dictionaries.

### 3.3 Sliding-Window Translation Engine

In [`translate()`](../scripts/translate.py) → [`_translate_impl()`](../scripts/translate.py), to avoid excessive context length, the source text is processed in a sliding window. The translate section uses configurable `tr_size` lines, with surrounding context lines passed as read-only reference.

#### 3.3.1 Translation Mode

[`translate()`](../scripts/translate.py) supports two sliding-window modes, controlled by the `-mode` CLI argument:

| Parameter | `accurate` (default) | `flexible` |
| --------- | ------------------- | ---------- |
| `tr_size` (translate window) | 2 lines | 4 lines |
| `ctx_size` (context window) | 4 lines | 8 lines |
| `first_step` | 1 line | 2 lines |
| `later_step` | 2 lines | 4 lines |
| `show_timecodes` | False | True |

- **`accurate`** — Smaller windows produce strictly line-by-line translations with minimal risk of timeline misalignment. **Recommended for local Phi-4 models** — slower local inference benefits from the smaller window for stable latency and lower resource usage.
- **`flexible`** — Larger windows with timecode context give the LLM more room to produce natural-sounding phrasing, including cross-line word reordering. **Better suited for online API backends** — high-speed APIs can take full advantage of the larger context window.

#### 3.3.2 System Prompt Construction

Dynamically assembles the system prompt from multiple optional instruction blocks based on configuration:

```
"Translate each line of {src_lang} text below to {tgt_lang}."
+ "CRITICAL — Output language: every [N] line must be written entirely in {tgt_lang}."
+ [add_punctuation? "Add appropriate punctuation"]
+ [flexible_word_order? "Allow cross-line word order adjustment" / "Translate each line independently"]
+ [simplify_wording? "Simplify colloquial expressions"]
+ [glossary? "Do not translate the following terms: term1, term2"]
+ [number_mode? "Number formatting rules"]
+ [max_merge_chars? "Merge length limit: max N characters"]
+ [max_merge_gap_seconds? "Merge time gap limit: max N seconds"]
+ Output format requirement: output lines numbered as `[N]`, e.g. `[1] Translation of source line 1.`
```

#### 3.3.3 Window User Prompt Construction

```python
def _build_window_user_prompt(ctx_lines, tr_start_idx, tr_end_idx, show_timecodes=False):
```

Context-only lines are prefixed with `(BEFORE)` / `(AFTER)`. The translate section numbers its lines **from 1** as `1`, `2`, etc. (bare numbers), with the header instructing the LLM to output `[1]`, `[2]` format.

The model-specific template wrapping (Phi-4 / Qwen / Ministral) is handled by the LLM call layer itself — see [1.4 Prompt Template Formatting](#14-prompt-template-formatting).

#### 3.3.4 LLM Call

Each sliding window makes a single LLM call via `llm_call.chat()`:

```python
response = llm_call.chat(system, user,
                          max_tokens=get_min_tokens(
                              getattr(llm_call, 'model', ''),
                              len(user)),
                          temperature=0.1, cache_prompt=CACHE_PROMPT)
if response:
    response = strip_reasoning(response)
```

**Parameters:**

- **`temperature=0.1`** — Low temperature produces stable, consistent translation output. The segmentation engine uses `temperature=0`, while the translation engine uses `temperature=0.1` — deliberately kept low to prevent hallucination that could shift line indices.
- **`max_tokens=get_min_tokens(model, len(user))`** — Dynamic prediction length. `get_min_tokens()` returns `max(512 if reasoning_model else 200, int(len(user) * 1.5))`; the local backend then truncates `n_predict` to fit `context_size` (returning `None` for an over-long prompt), so the effective limit can be lower.
- **`cache_prompt=CACHE_PROMPT`** — Whether to enable KV-cache reuse (controlled by `cache_prompt` in `translate_config.json`). Only the local llama-server backend supports it — API backends ignore the flag. On local models cache reuse may cause instruction drift during long tasks — keep `false` for local.
- **`strip_reasoning(response)`** — Strips thinking chain preamble. Handles three XML-style thought tags (`<think>`, `<reason>`, `<reasoning>`) as well as prose reasoning preamble before the first structured `[N]` line. Note that DeepSeek's default thinking mode is disabled at the API request layer (`body["thinking"] = {"type": "disabled"}`), not stripped post-hoc. `strip_reasoning()` is applied to every response from every model; `_REASONING_MODELS` only drives the local prompt guard and the `get_min_tokens()` floor.

**Retry on empty response:** If the LLM returns `None` (network timeout / server error) or an empty string, retry with the fixed delays 5 s → 15 s → 30 s (three retries after the first call, so at most four requests per sliding window; this is not exponential). Falls back to the original text after all retries fail.

#### 3.3.5 Response Parsing

Parsing happens in [`_parse_llm_response()`](../scripts/translate.py), called from `_translate_impl()`. It expects `[N] text` or `[N-M] merged text` and also tolerates a `Line N:` prefix and a bare `N text` prefix:

```python
m = re.match(
    r"\[(\d+)(?:\s*-\s*(\d+))?\]\s*"
    r"(?:\[([\d:,]+\s*-->\s*[\d:,]+)\]\s*)?"
    r"(.+)",
    resp_line,
)
if m:
    n = int(m.group(1)) - 1       # 0-based index
    m_n = int(m.group(2)) - 1 if m.group(2) else n  # merge end
    llm_tc = m.group(3)           # timecode (optional)
    text = m.group(4).strip()
```

When the LLM merges adjacent lines (e.g. `[2-3]`), the timecodes are automatically combined during SRT reconstruction.

#### 3.3.6 CJK Window-Level Auto-Retry

**Target-script auto-retry (Layer 1 — per-window):** Some models occasionally echo source text verbatim instead of translating. After each window's LLM response is parsed, the engine checks whether ANY output line uses the target language's writing system (`_has_target_script()`: Chinese, Japanese, and Korean each get their own check; non-CJK targets pass unconditionally). If none do, it retries with a reinforced system prompt, temperature=0, cache_prompt=False (up to 2 retries per window). A second window-level retry fires when **every** line in the window is judged to be in the wrong East-Asian language (`_is_wrong_language()`), again up to 2 attempts.

### 3.4 Post-processing Pipeline

[`post_process()`](../scripts/translate.py) and its dependent functions

Each translation result goes through the following post-processing steps:

```
Raw LLM output
  │
  ├─ 1. [_strip_template_tokens()](../scripts/translate.py) — Remove <|end|> and other template tokens
  ├─ 2. [_strip_end_punct()](../scripts/translate.py)       — If add_punct=False, strip sentence-ending punctuation
  ├─ 3. [_normalize_numbers()](../scripts/translate.py)     — Enforce number_mode: rewrite standalone English number words (0–20) to digits / target numerals
  ├─ 4. [_normalize_commas()](../scripts/translate.py)      — Context-aware comma normalization (, ， 、) for CJK languages
  ├─ 5. [_normalize_quotes()](../scripts/translate.py)      — Replace quotes in CJK content with ""
  └─ 6. [_add_cjk_latin_spacing()](../scripts/translate.py) — Insert / strip / keep spaces between CJK and Latin characters
```

**Punctuation stripping** [`_strip_end_punct()`](../scripts/translate.py): When `add_punct=False`, removes sentence-ending punctuation using `rstrip("。？！.!?")`. The benefit of this approach is that it doesn't impose punctuation constraints on the LLM during generation — translation quality is unaffected, and the user gets punctuation-free output through post-processing.

**Number normalization** [`_normalize_numbers()`](../scripts/translate.py): Output-side enforcement of `number_mode`. With an English source and `number_mode` = `"digits"` or `"tgt_lang"`, standalone English number words (0–20) are rewritten to the requested form ("twenty" → "20" or "二十"). Matching is full-word only — "one" inside "drone", "twenty-one", or compound phrases like "twenty one" / "one hundred" is left untouched. This guarantees consistency even when the LLM leaves a number in the source form, which most often happens right after a glossary term that was preserved verbatim.

**Context-aware comma normalization** [`_normalize_commas()`](../scripts/translate.py): For CJK target languages, each comma-family character (`,` `，` `、`) is judged by the nearest non-space, non-quote character on either side. In CJK context a half-width `,` becomes `，` and any space around it is removed (fullwidth punctuation takes no surrounding whitespace); in English context any of the three becomes a half-width comma plus a space — keeping commas inside preserved English text (e.g. a glossary list "A, B, C") and thousands separators ("1,000") half-width, and repairing the full-width forms ("A、B" → "A, B") the LLM emitted inside English terms.

**Smart quote replacement** [`_normalize_quotes()`](../scripts/translate.py): Determines whether to use full-width or half-width quotes based on whether the quoted content contains CJK characters — English terms within the same text keep half-width quotes, while Chinese content uses full-width quotes.

### 3.5 Overflow Merge Protection

When the LLM merges content from beyond the current translate window into its output, the merge "overflows" — for example, with `tr_size=2`, the LLM might output `[2-3]`, meaning it translated line 2 together with content from line 3 (which belongs to the next batch). Smaller windows (accurate mode) make this more likely, but it can occur in flexible mode too.

This is handled through two complementary mechanisms:

**1. Clamp fix (all backends):**
Instead of discarding output where `m_n >= actual_tr`, the merge range is clamped to `min(m_n, actual_tr - 1)`, ensuring the current window's translation is still stored. The merged content is preserved; overlapping content will be re-translated when its own window arrives.

**2. Overflow repair (all backends):**
When `m_n >= actual_tr`, the pair `(merged_idx, overflowed_idx)` is recorded. After all batches complete, `_fix_overflow()` decides whether the declared overflow is *real* using the same relative similarity gap as drift detection: `trans_sim − src_sim`. Because adjacent English source lines naturally share many characters, a low gap means the merged line is no more similar to the overflowed line than their sources are — a declaration false positive, so both lines are kept untouched (this is the common case). Only when the gap exceeds `detect_threshold` does the merged line genuinely contain the overflowed line's content; the **entire affected block** (merged line + absorbed in-window lines + first overflowed line) is then re-translated, each line *individually* from its own source via `_retranslate_single()` — the same reliable primitive drift uses. Absorbed lines are resurrected instead of being dropped.

```
[Overflow] Checking 14 declared overflow merge(s)...
  [Overflow] Lines 8 & 9: no content overlap (trans_sim=0.179 src_sim=0.652 gap=-0.474) — keeping original
  [Overflow] Lines 12–14: real overlap (gap=+0.190), re-translating each line...
  ...
```

### 3.6 Merge Constraint Enforcement

When the LLM outputs a merged translation `[N-M]` that covers multiple source lines, the engine checks two optional constraints before accepting the merge:

**Constraint checks** (in [`_translate_impl()`](../scripts/translate.py), during response parsing):

1. **Character limit** (`max_merge_chars`): if the merged text exceeds the limit, the merge is rejected.
2. **Time gap limit** (`max_merge_gap_seconds`): if the largest gap between consecutive subtitles in the merged group exceeds the limit, the merge is rejected (timecoded input only).

**Two-layer enforcement:**

| Layer | Mechanism | Reliability |
|-------|-----------|-------------|
| **Prompt-level (soft)** | When constraints are configured, specific instructions are injected into the system prompt telling the LLM not to merge lines that would violate the limits. | Medium — the LLM usually complies, but may ignore instructions. |
| **Post-parse (hard)** | After parsing the LLM response, each `[N-M]` merge is validated against the configured limits. Violations are collected and all affected lines are re-translated via [`_fix_merge_violations()`](../scripts/translate.py) using a **three-level fallback**. | Programmatic — the LLM cannot bypass the check, but a violation can still survive all three levels; leftovers are counted and printed (`N line(s) still violating`). |

**Three-level re-translation behavior:**

Level 1 — **Time-ratio split** (both modes; needs SRT timecodes — pure TXT input skips to Level 2/3):

- Splits the existing merged translation by punctuation, using each subtitle's duration as a guide for where to cut.
- Zero LLM cost — preserves the original translation quality.
- The width of the punctuation search window is set by `merge_fix_preset` (see [3.1 Translation Configuration](#31-translation-configuration)): `"strict"` searches within ±15% of the target position; `"lenient"` widens to ±30%, capped at ±25% by `max_deviation` — cuts deviating too far are rejected. The looser the split, the more over-length merges finish at Level 1 and the fewer lines fall through to Level 2/3.
- If no suitable punctuation is found near the target position, falls through to Level 2.

Level 2 — **Accurate re-translate** (flexible mode only):

- Groups consecutive remaining violated indices into 2-line windows.
- Re-transmits each group with the accurate-mode system prompt (allows up to 2-line merges, includes constraint reminders).
- Lines where the LLM still produces a violating merge fall through to Level 3.
- **Skipped when the original mode was already `accurate`** — re-running accurate on the same lines is redundant.

Level 3 — **Single-line** (both modes):

- Each remaining line is sent individually with `flexible_word_order=False` and a strict "translate only this single line, do not merge" instruction.
- Last resort — no further fallback.

This three-level approach preserves multi-line context for most borderline cases, avoiding the quality loss of wholesale single-line re-translation. Normal translation with zero violations incurs no extra LLM calls.

```
    [Merge Fix] Lines 42-43: split by time ratio
      New [42]: 这个版本更依赖参数控制，并在之后加入了轻微变化
      New [43]: 而那个版本则将变化放在参数之前，从而产生更柔和的效果
    [Merge Fix] Lines 86-87: split by time ratio
      New [86]: 我们可以在这里添加一个前置处理，
      New [87]: 我们可以在这里添加一个后置处理
  [Merge] Done — all 18 line(s) fixed
```

Level 1 succeeded for all violations in this example — no Level 2 or Level 3 calls needed. When Level 1 cannot find suitable split points, the output shows the remaining count and proceeds to Level 2:

```
  [Merge] 3 line(s) remaining after Level 1, re-translating 2 window(s) in accurate mode (Level 2)...
```

If Level 2 still has unresolved lines, Level 3 handles them individually:

```
  [Merge] 2 line(s) still violating, falling back to single-line re-translation (Level 3)...
    [Merge Fix] Line 8: re-translated individually
      Old: <translation that still violates constraints>
      New: <individual re-translation>
  [Merge] Done — 2 line(s) fixed, 1 line(s) still violating
```

> **Note:** Both limits default to `null` (no limit) in `translate_config.json`; they can also be overridden per run with `-max_merge_chars` / `-max_merge_gap`.
>
> **Note:** `merge_fix_preset` only affects the tightness of **Level-1 splitting** above, never the constraints themselves. Setting `"lenient"` significantly reduces how many lines are re-translated by the LLM at Level 2/3.

---

### 3.7 Content Drift Detection

When an LLM merges content from adjacent lines into a single output, "content drift" can occur — the translation has the correct line number, but its content has been copied from or mixed with a neighbouring line's information. This mechanism detects and fixes such issues using Jaccard character-set similarity.

#### Similarity Calculation

String similarity uses **Jaccard character-set similarity** ([`_char_sim()`](../scripts/translate.py)):

```
_char_sim(a, b) = len(set(a) ∩ set(b)) / len(set(a) ∪ set(b))
```

This is the **intersection-over-union** of the two strings' character sets (after deduplication). It cares about *which* characters appear, not their order.

Examples:

- `"你好世界"` (set `{你, 好, 世, 界}`) vs `"你好"` (set `{你, 好}`) = 2/4 = 0.5
- `"filter"` (set `{f, i, l, t, e, r}`) vs `"滤波器"` (set `{滤, 波, 器}`) = 0/9 ≈ 0.0

#### Drift Detection Logic

[`_detect_drift_pairs()`](../scripts/translate.py) checks adjacent line pairs:

1. Compute translation similarity `trans_sim = _char_sim(translation[i], translation[i+1])`
2. Compute source similarity `src_sim = _char_sim(source[i], source[i+1])`
3. Compute the gap `gap = trans_sim - src_sim`
4. If `gap > threshold`, both lines are flagged as drift

**Rationale:** When the source lines talk about different things (`src_sim` is low) but the translations are suspiciously similar (`trans_sim` is high), the LLM likely copied content from one line into the other.

#### Fix Procedure

Each flagged line is sent individually to the LLM with a strict single-line prompt:

```
CRITICAL: Translate ONLY the single line provided below.
Do NOT combine it with any other text.
Output format: [1] <translation>
```

If the isolated re-translation differs from the original, it replaces it; otherwise the original is kept.

#### Configuration

Controlled via three fields in `translate_config.json` — the `overflow_fix` and `drift_fix` switches, plus the shared `detect_threshold`:

| Setting            | Default | Behaviour                                                           |
|:-------------------|:--------|:--------------------------------------------------------------------|
| `overflow_fix`     | `true`  | Set `false` to disable overflow repair (keeps the clamp fix only)   |
| `drift_fix`        | `false` | Set `true` to enable drift detection over all adjacent line pairs   |
| `detect_threshold` | `0.15`  | Sensitivity for both detectors — see table below                    |

`detect_threshold` sensitivity:

| Value  | Behaviour                                                              |
|:-------|:-----------------------------------------------------------------------|
| `0.05` | Very sensitive — small character-set overlaps trigger detection; may produce false positives |
| `0.15` | Balanced — recommended default                                        |
| `0.30` | Loose — only catches extreme cases where adjacent lines are near-identical in translation but dissimilar in source; may miss subtle drift |

### 3.8 CJK Per-Line Post-Processing

[`_translate_impl()`](../scripts/translate.py) performs a fourth post-processing pass after overflow merge protection, merge constraint enforcement, and content drift detection — per-line target-script detection and fix. It catches two failure modes that slip past the window-level check ([3.3.6 CJK Window-Level Auto-Retry](#336-cjk-window-level-auto-retry)), which only verifies that at least ONE line in the window contains the target script:

- individual lines that passed only because a window-mate had the target script, but are themselves still in English (`_has_target_script()` fails);
- individual lines in the wrong East-Asian language — e.g. simplified Chinese inside a Japanese translation (`_is_wrong_language()` succeeds).

**Detection:** Scans all result lines, flagging those that either lack the target script or are in the wrong language:
1. Translation result is not `None`
2. Either `_has_target_script(text, tgt_lang)` fails (for a Chinese target this means no CJK characters, regex `[一-鿿㐀-䶿　-〿＀-￯]`), or `_is_wrong_language(text, tgt_lang)` succeeds
3. Contains at least one alphabetic character (excludes pure punctuation/number/symbol lines)
4. For the no-script check only: either a preserved original text line (`results[i] == text_lines[i]`), or length ≥ 3 words (excludes short noise)

**Fix procedure:** Each flagged line is sent independently to the LLM with a strict context-free single-line prompt:

```
CRITICAL: Translate ONLY the single line below.
Output format: [1] <translation>.
The translation MUST contain Chinese characters.
```

Retry parameters are `temperature=0, cache_prompt=False`, isolated from the original line's context. The character requirement is built from the target language — `Chinese characters`, `Japanese characters`, or `Korean characters`. If the new translation contains the target script and is not in the wrong language, it replaces the old value; otherwise the original is kept.

```
  [Lang Fix] 3 line(s) lack the target script or are in the wrong language, re-translating individually...
    [Lang Fix] Line 5: fixed
      Old: This is the original English subtitle text.
      New: 这是原始英文字幕文本。
    [Lang Fix] Line 12: new output still lacks the target script, keeping original
  [Lang Fix] Done — 3 line(s) processed
```

### 3.9 SRT Reconstruction & File Output

```python
def rebuild_srt(blocks, translated_texts):
    out = []
    i = 0
    seq = 1
    while i < len(blocks):
        # Skip blocks absorbed by a neighbor (None translation)
        if i < len(translated_texts) and translated_texts[i] is None:
            i += 1
            continue
        text = translated_texts[i] if i < len(translated_texts) else blocks[i]["text"]
        start = blocks[i]["start"]
        # Look ahead: absorb trailing Nones into this block's timecode
        end = blocks[i]["end"]
        j = i + 1
        while j < len(blocks):
            if j < len(translated_texts) and translated_texts[j] is not None:
                break
            end = blocks[j]["end"]
            j += 1
        out.append(str(seq))
        seq += 1
        out.append(f"{start} --> {end}")
        out.append(text)
        out.append("")
        i = j
    return "\n".join(out)
```

When the LLM merges adjacent lines (e.g. `[2-3]` means lines 2 and 3 are merged), `translated_texts[2]` (0-based index 2) is set to `None`, and `rebuild_srt()` automatically absorbs that block's timecode into the preceding valid block, ensuring the timeline is preserved.

### 3.10 Integration into main.py

In [`main.py`](../main.py)'s CLI `__main__` block, translation is now a one-liner via [`translate_file()`](../scripts/translate.py):

```python
if args.translate and srt_path and os.path.exists(srt_path):
    translate_file(
        srt_path,
        output_dir=str(Path(srt_path).parent),
        transl_backend=args.transl_backend, transl_model=transl_model,
        api_key=transl_api_key, base_url=api_base,
        gpu_layers=args.gpu_layers,
        mode=transl_mode,
        tgt_lang=args.tgt_lang,
        tgt_lang_code=args.tgt_lang_code,
        src_lang=args.src_lang,
        max_merge_chars=args.max_merge_chars,
        max_merge_gap_seconds=args.max_merge_gap,
    )
```

[`translate_file()`](../scripts/translate.py) wraps `read_input()` → `translate()` → `write_output()` in a single call, so `main.py` doesn't need to repeat file I/O logic. Translation runs in-process (direct function call, not subprocess), sharing the same `LLMCall` layer used by segmentation.
