# 模型与性能

本文档从三个方面介绍 ESRwLLM 流水线：**硬件需求**（转录、切分、翻译的运行条件）；**LLM 选型**（各 LLM 模型的对比与选择建议）；以及 **LLM 推理基准测试**的当前状态。

---

## 第一部分 — 硬件需求

### 1.1 WhisperX 转录（本地 ASR + 对齐）

如果你只在本机运行转录，切分和翻译使用在线 API，那么以下模型是唯一需要本地算力的：

| 模型 | 磁盘空间 | GPU 要求 | CPU 回退 |
| :----- | :--------- | :---------- | :--------- |
| **faster-whisper-large-v3** | ~3 GB | NVIDIA GPU，推荐 4 GB+ 显存 | 可用 CPU（速度明显变慢） |
| **Silero VAD** | ~2 MB（权重；含缓存仓库约 35 MB） | 可选（不需要 GPU） | CPU 足够 |
| **Wav2Vec2 (base 960h)** | ~360 MB | 可选（GPU 加速效果明显） | CPU 足够 |
| **YAMNet** | ~16 MB | 可选（不需要 GPU） | CPU 足够 |

> **YAMNet：** 单体 AudioSet 521 类 `yamnet.onnx` 模型（raw-waveform 输入，~16 MB），在 CPU 上通过 `onnxruntime` 运行。由 `tools/download_models.py` 下载，并随打包版 exe 一起分发。

> **建议：** 推荐配备专用 NVIDIA GPU（4 GB+ 显存）以获得可接受的转录速度。整个转录流水线可以纯 CPU 运行，但 ASR 速度会明显慢于 GPU。

> **纯 API 场景：** 如果你的切分**和**翻译都使用在线 API，则除了转录所需的硬件外，不需要额外的 LLM 本地算力。

### 1.2 本地 LLM 推理

对于在本机运行 LLM 切分和/或翻译（而非使用在线 API）的用户，默认模型为 **Phi-4（14B，Q4_K_M GGUF ~8.4 GiB）**。推荐硬件配置如下：

| 场景 | 系统内存 | GPU 要求 | 说明 |
| :------- | :---------- | :--------- | :----- |
| **仅 CPU**（无 GPU） | 32 GB+ | 不需要 | Phi-4 14B（Q4_K_M ~8.4 GiB）完全载入系统内存。推理速度较慢，但对批处理来说够用。 |
| **CPU + GPU**（混合） | 16 GB+ | NVIDIA GPU，6 GB+ 显存 | 不传 `-gpu_layers` 为自动探测；传 `-gpu_layers N` 可强制 N 层（0 = 仅 CPU）。当 `nvidia-smi` 与 CUDA 回退都失败、登记的 GGUF 文件缺失、或 `llm_config.json` 未给该模型写 `layers` 时，会静默得到 0 层（纯 CPU）。模型名未登记则直接抛出 `ValueError`（见 2.1 末的说明）。[`auto_gpu_layers()`](../tools/llm_call.py) 函数通过 `nvidia-smi` 查询实际空闲显存，预留 1.2 GB 作为 CUDA 上下文 + KV 缓存的 buffer，然后在剩余显存中尽可能多地载入 LLM 层。 |

### 1.3 测试平台

本文档中的性能观察均在以下硬件上采集：

| 组件 | 规格 |
| :-------- | :---- |
| **CPU** | AMD Ryzen AI 7 H 350 |
| **内存** | 32 GB LPDDR5 |
| **GPU** | NVIDIA RTX 5060 笔记本电脑（8 GB 显存） |
| **操作系统** | Windows 11 |

**同轮测试结果可直接对比**；跨轮对比会随系统负载波动。

---

## 第二部分 — LLM 选型

本节介绍流水线中两个 LLM 驱动任务可用的模型：

- **切分** — 10 阶段切分流水线，将原始转录拆分为字幕段；其中阶段 4/7/8/9 使用 LLM，其余为规则（见 [segmentation_pipeline_CN.md](segmentation_pipeline_CN.md)）
- **翻译** — 滑动窗口翻译引擎，翻译 SRT/TXT 文件的同时保留时间码（见 [transcription_n_translation_CN.md](transcription_n_translation_CN.md) - "三、翻译流水线"）

> 四个较小的非 LLM 模型——**faster-whisper-large-v3**（ASR）、**Silero VAD**（语音活动检测）、**Wav2Vec2**（音素对齐）和 **YAMNet**（音乐区域检测）——在 [transcription_n_translation_CN.md](transcription_n_translation_CN.md) - "二、转录流水线" 中介绍。

### 2.1 本地模型

所有本地模型均通过 llama.cpp（llama-server.exe）加载，使用 GGUF 量化格式（量化参数见大小列）。

| 模型 | 大小（GiB，GGUF） | 内存/显存（经验值） | 模型源和下载链接 | 说明 |
| :----- | :------------ | :-------- | :--------------------------- | :----- |
| **Phi-4 14B**（默认） | 8.4 GiB（Q4_K_M） | 10–16 GB | **模型源：** [unsloth/phi-4-GGUF](https://huggingface.co/unsloth/phi-4-GGUF)<br>**国内镜像：** `hf-mirror.com/unsloth/phi-4-GGUF`<br>**下载：** `phi-4-Q4_K_M.gguf` | 综合推理能力强，兼顾字幕切分和翻译；适用于只用一种 LLM 解决所有问题的情况 |
| **Qwen3.5-9B** | 8.9 GiB（Q8_0） | 12–16 GB | **模型源：** [unsloth/Qwen3.5-9B-GGUF](https://huggingface.co/unsloth/Qwen3.5-9B-GGUF)<br>**国内镜像：** `hf-mirror.com/unsloth/Qwen3.5-9B-GGUF`<br>**下载：** `Qwen3.5-9B-Q8_0.gguf` | 翻译质量中等，但切分效果最差（不推荐用于切分） |
| **Ministral-3-8B-Instruct 8B** | 8.4 GiB（Q8_0） | 12–16 GB | **模型源：** [unsloth/Ministral-3-8B-Instruct-2512-GGUF](https://huggingface.co/unsloth/Ministral-3-8B-Instruct-2512-GGUF)<br>**国内镜像：** `hf-mirror.com/unsloth/Ministral-3-8B-Instruct-2512-GGUF`<br>**下载：** `Ministral-3-8B-Instruct-2512-Q8_0.gguf` | 模型体积最小，翻译速度与质量均不如 Phi-4 和 Qwen3.5（不推荐用于翻译） |
| **Ministral-3-14B-Instruct 14B** | 9.0 GiB（Q5_K_M） | 12–16 GB | **模型源：** [mistralai/Ministral-3-14B-Instruct-2512-GGUF](https://huggingface.co/mistralai/Ministral-3-14B-Instruct-2512-GGUF)<br>**国内镜像：** `hf-mirror.com/mistralai/Ministral-3-14B-Instruct-2512-GGUF`<br>**下载：** `Ministral-3-14B-Instruct-2512-Q5_K_M.gguf` | 翻译质量和 8B 版本几乎一致，推理太慢 |

> 大小按 GiB 计（Windows 显示值）。内存/显存列是经验值——权重 + KV 缓存 + 运行时开销，不是计算得出的硬性要求；文件大小相近的模型所需内存也相近。

> **说明（历史测试，已移除）：** 我们还测试了 **DeepSeek-R1-Distill-Llama-8B（Q8_0）** 和 **DeepSeek-Coder-V2-Lite-Instruct（16B，Q4_K_M）**；这两个模型已从 `llm_config.json` 中移除。效果均不理想——R1 蒸馏变体在指令跟随上表现不佳，Coder 变体在翻译中存在格式漂移和内容重复问题。如想尝试其他模型，建议选用**更偏向自然语言处理的 Instruct 模型**，而非面向代码或推理蒸馏的变体。

GGUF 文件必须放在可执行文件旁的 `models/` 目录，`-seg_model` / `-transl_model` 只接受上表的登记键（`phi-4`、`qwen3.5-9b`、`ministral-3-8b`、`ministral-3-14b-instruct`）。其它名称会抛出 `ValueError` 并列出合法键（以前会静默回退到 Phi-4）。完整配置参考见 [transcription_n_translation_CN.md](transcription_n_translation_CN.md) - "1.6 llm_config.json 配置参考"。

### 2.2 API 模型

所有 API 后端需要互联网连接和 API 密钥（通过 [`llm_config.json`](../llm_config.json) 或 `.env` 配置）。完整的后端列表及 base_url 见 [transcription_n_translation_CN.md](transcription_n_translation_CN.md) - "1.6 llm_config.json 配置参考"。

### 2.3 何时选择哪个方案

| 场景 | 推荐方案 |
| :------- | :----------------- |
| **完全离线，敏感内容** | 本地：Phi-4 |
| **追求速度与质量，有 API 预算** | API：DeepSeek (`deepseek-flash`) |
| **追求最佳质量，不敏感成本** | API：Anthropic (`claude-opus-5-5`) |
| **混合模式——本地 ASR + 混合 LLM** | 本地 Phi-4 执行字幕切分，DeepSeek API 执行翻译（推荐；两个后端默认都是 `local`，需显式传 `-transl_backend deepseek`） |
| **低配置硬件（4 GB 或更少显存）** | 切分与翻译使用 API；转录仍需本地算力（或从已有 SRT/TXT 直接走纯翻译） |

---

## 第三部分 — LLM 推理基准测试 (TODO)
