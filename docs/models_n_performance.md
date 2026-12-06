# Models & Performance

This document covers three aspects of the ESRwLLM pipeline: **hardware requirements** for running transcription, segmentation, and translation; **LLM selection** guidance for the LLM-powered tasks; and the current status of **LLM inference benchmarks**.

---

## Part 1 — Hardware Requirements

### 1.1 WhisperX Transcription (Local ASR + Alignment)

If you only run transcription locally and use online APIs for segmentation and translation, the following models are the only ones that need local compute:

| Model | Disk Size | GPU Requirement | CPU Fallback |
| :----- | :--------- | :--------------- | :------------ |
| **faster-whisper-large-v3** | ~3 GB | NVIDIA GPU, 4 GB+ VRAM recommended | Works on CPU (significantly slower) |
| **Silero VAD** | ~2 MB (weights; ~35 MB with the cached repo) | Optional (GPU not needed) | CPU is fine |
| **Wav2Vec2 (base 960h)** | ~360 MB | Optional (GPU preferred for speed) | CPU is fine |
| **YAMNet** | ~16 MB | Optional (GPU not needed) | CPU is fine |

> **YAMNet:** The monolithic AudioSet 521-class `yamnet.onnx` model (raw-waveform input, ~16 MB) is run through `onnxruntime` on CPU. It is downloaded by `tools/download_models.py` and bundled with the packaged exe.

> **Recommendation:** A dedicated NVIDIA GPU (4 GB+ VRAM) is recommended for acceptable transcription throughput. The entire transcription pipeline can run on CPU alone, but ASR will be noticeably slower than on a GPU.

> **API-only scenario:** If you use online APIs for **both** segmentation and translation, no local LLM hardware is needed beyond what transcription requires above.

### 1.2 Local LLM Inference

For users running LLM-based segmentation and/or translation locally (instead of via online APIs), the default model is **Phi-4 (14B, Q4_K_M GGUF ~8.4 GiB)**. The following hardware is recommended:

| Scenario | System RAM | GPU Requirement | Notes |
| :------- | :---------- | :--------------- | :----- |
| **CPU only** (no GPU) | 32 GB+ | None | Phi-4 14B (Q4_K_M ~8.4 GiB) loads entirely into system memory. Inference is slower, but sufficient for batch processing. |
| **CPU + GPU** (hybrid) | 16 GB+ | NVIDIA GPU, 6 GB+ VRAM | Omit `-gpu_layers` to auto-detect; pass `-gpu_layers N` to force N layers (0 = CPU only). When `nvidia-smi` and the CUDA fallback both fail, when the registered GGUF file is missing, or when `llm_config.json` gives the model no `layers` value, detection silently yields 0 layers (pure CPU). An unregistered model name raises `ValueError` (see the note at the end of 2.1). The [`auto_gpu_layers()`](../tools/llm_call.py) function queries actual free VRAM via `nvidia-smi` and reserves a 1.2 GB buffer for CUDA context + KV cache, then fits as many LLM layers into the remaining VRAM as possible. |

### 1.3 Test Platform

The performance observations in this document were collected on the following hardware:

| Component | Spec |
| :-------- | :---- |
| **CPU** | AMD Ryzen AI 7 H 350 |
| **RAM** | 32 GB LPDDR5 |
| **GPU** | NVIDIA RTX 5060 Laptop (8 GB VRAM) |
| **OS** | Windows 11 |

Results within the same run are directly comparable; cross-run comparisons vary with system load.

---

## Part 2 — LLM Selection

This section covers the LLM models available for the two LLM-powered tasks in the pipeline:

- **Segmentation** — a 10-phase segmentation pipeline that splits raw transcription into subtitle segments; Phases 4/7/8/9 use the LLM, the rest are rule-based (see [segmentation_pipeline.md](segmentation_pipeline.md))
- **Translation** — a sliding-window translation engine that translates SRT/TXT files while preserving timecodes (see [transcription_n_translation.md](transcription_n_translation.md) - "3. Translation Pipeline")

> The smaller, non-LLM models — **faster-whisper-large-v3** (ASR), **Silero VAD** (voice activity detection), **Wav2Vec2** (phoneme alignment), and **YAMNet** (music-region detection) — are documented in [transcription_n_translation.md](transcription_n_translation.md) - "2. Transcription Pipeline".

### 2.1 Local Models

All local models are loaded via llama.cpp (llama-server.exe) as GGUF quantized files (see quantization format in the Size column).

| Model | Size (GiB, GGUF) | RAM/VRAM (rough) | Model Source & Download Link | Notes |
| :----- | :------------ | :-------- | :--------------------------- | :----- |
| **Phi-4 14B** (default) | 8.4 GiB (Q4_K_M) | 10–16 GB | **Source:** [unsloth/phi-4-GGUF](https://huggingface.co/unsloth/phi-4-GGUF)<br>**Mirror:** `hf-mirror.com/unsloth/phi-4-GGUF`<br>**Download:** `phi-4-Q4_K_M.gguf` | Strong overall reasoning, performs well for both segmentation and translation; ideal when using a single LLM for all tasks |
| **Qwen3.5-9B** | 8.9 GiB (Q8_0) | 12–16 GB | **Source:** [unsloth/Qwen3.5-9B-GGUF](https://huggingface.co/unsloth/Qwen3.5-9B-GGUF)<br>**Mirror:** `hf-mirror.com/unsloth/Qwen3.5-9B-GGUF`<br>**Download:** `Qwen3.5-9B-Q8_0.gguf` | Average translation quality, but worst segmentation performance (not recommended for segmentation) |
| **Ministral-3-8B-Instruct 8B** | 8.4 GiB (Q8_0) | 12–16 GB | **Source:** [unsloth/Ministral-3-8B-Instruct-2512-GGUF](https://huggingface.co/unsloth/Ministral-3-8B-Instruct-2512-GGUF)<br>**Mirror:** `hf-mirror.com/unsloth/Ministral-3-8B-Instruct-2512-GGUF`<br>**Download:** `Ministral-3-8B-Instruct-2512-Q8_0.gguf` | Smallest model; translation speed and quality both below Phi-4 and Qwen3.5 (not recommended for translation) |
| **Ministral-3-14B-Instruct 14B** | 9.0 GiB (Q5_K_M) | 12–16 GB | **Source:** [mistralai/Ministral-3-14B-Instruct-2512-GGUF](https://huggingface.co/mistralai/Ministral-3-14B-Instruct-2512-GGUF)<br>**Mirror:** `hf-mirror.com/mistralai/Ministral-3-14B-Instruct-2512-GGUF`<br>**Download:** `Ministral-3-14B-Instruct-2512-Q5_K_M.gguf` | Translation quality nearly identical to the 8B variant, but inference too slow |

> Sizes are GiB (Windows display value). The RAM/VRAM column is rough guidance — weights plus KV cache and runtime overhead — not a computed requirement; models with a similar file size need similar memory.

> **Additional testing note (historical):** We also evaluated **DeepSeek-R1-Distill-Llama-8B (Q8_0)** and **DeepSeek-Coder-V2-Lite-Instruct (16B, Q4_K_M)**; both have since been removed from `llm_config.json`. Both produced unsatisfactory results — the R1-distill variant struggled with instruction following, and the Coder variant exhibited format drift and content repetition during translation. For alternative models, prefer **Instruct-tuned models designed for natural language processing** rather than code-oriented or reasoning-distilled variants.

GGUF files must live in `models/` next to the executable, and `-seg_model` / `-transl_model` accept only the registry keys above (`phi-4`, `qwen3.5-9b`, `ministral-3-8b`, `ministral-3-14b-instruct`). Any other name raises `ValueError` listing the valid keys (it used to fall back to Phi-4 silently). The full configuration reference is [transcription_n_translation.md](transcription_n_translation.md) - "1.6 llm_config.json Configuration Reference".

### 2.2 API Models

All API backends require an internet connection and API key (configured via [`llm_config.json`](../llm_config.json) or `.env`). See [transcription_n_translation.md](transcription_n_translation.md) - "1.6 llm_config.json Configuration Reference" for the full list of backends and their base URLs.

### 2.3 When to Use Which

| Scenario | Recommended Choice |
| :------- | :----------------- |
| **Fully offline, sensitive content** | Local: Phi-4 |
| **Best speed & quality, API budget available** | API: DeepSeek (`deepseek-flash`) |
| **Best quality, not cost-sensitive** | API: Anthropic (`claude-opus-5-5`) |
| **Hybrid — local ASR + mixed LLM** | Local Phi-4 for segmentation, DeepSeek API for translation (recommended; both backends default to `local`, so pass `-transl_backend deepseek` explicitly) |
| **Budget hardware (4 GB GPU or less)** | Use APIs for segmentation and translation; transcription still needs local compute (or start from an existing SRT/TXT and use translate-only) |

---

## Part 3 — LLM Inference Benchmark (TODO)