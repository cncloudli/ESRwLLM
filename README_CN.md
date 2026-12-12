# 基于LLM的英文字幕重建工具
**(English Subtitle Rebuilder with LLM / ESRwLLM)**

集成英语转录 + 字幕切分 + 翻译的一站式字幕生成工具，所有处理流程支持**完全离线运行**

| 功能 | 方案 | 使用场景 |
|------|------|----------|
| **语音识别 (ASR)** | WhisperX (faster-whisper-large-v3) + Silero VAD | 转录 ([scripts/transcribe.py](scripts/transcribe.py)) |
| **对齐 (Alignment)** | Wav2Vec2 音素级强制对齐 | 转录 ([scripts/transcribe.py](scripts/transcribe.py)) |
| **切分 (Segment)** | 通过 llama-server 调用 本地 LLM 或使用在线 API | 转录 ([scripts/transcribe.py](scripts/transcribe.py)) |
| **翻译 (Translate)** | 通过 llama-server 调用 本地 LLM 或使用在线 API | 翻译 ([scripts/translate.py](scripts/translate.py)) |

---

## 文件参考

### 根目录

| 文件 | 用途                                                                                  |
|------|-------------------------------------------------------------------------------------|
| [main.py](main.py) | **编排入口。** 在一个命令中调用 `scripts/transcribe.py` 转录和/或 `scripts/translate.py` 翻译。         |
| [batch.py](batch.py) | **批处理。** 遍历输入文件夹中所有匹配的文件（每次运行一种扩展名），为每个文件启动一个独立的 `main.py` 子进程（每个进程拥有独立的 CUDA 上下文）。              |
| [translate_config.json](translate_config.json) | **翻译配置。** 语言、标点、术语表、合并限制与切分松紧（`merge_fix_preset`）、数字模式（`number_mode`）、中英混排空格、提示词覆盖（`cache_prompt`），以及 `overflow_fix` / `drift_fix` 后置校验（共用 `detect_threshold`）——由用户编辑，`scripts/translate.py` 启动时读取。完整字段清单见 [transcription_n_translation_CN.md](docs/transcription_n_translation_CN.md) - "3.1 翻译配置"。 |
| [llm_config.json](llm_config.json) | **LLM 后端与模型配置。** API 密钥、Base URL、默认模型、本地模型名、层数、聊天模板、推理标记。由 `tools/llm_call.py` 启动时加载——编辑即可添加/更改后端或模型。 |
| [README_CN.md](README_CN.md) | 本文件——中文版使用指南、安装说明及文件参考。                                                             |
| [README.md](README.md) | 英文版使用指南及文档。                                                                         |

### `scripts/` 目录

| 脚本 | 用途 |
|------|------|
| [scripts/transcribe.py](scripts/transcribe.py) | **转录流水线。** WhisperX ASR → Wav2Vec2 对齐 → LLM 切分 → SRT + TXT 导出。可独立运行。 |
| [scripts/translate.py](scripts/translate.py) | **翻译。** 使用本地或基于 API 的 LLM 翻译现有 SRT（保留时间码）或 TXT 文件。可独立运行。 |

### `tools/` 目录

| 模块 | 用途                                                                                                                                      |
|------|-----------------------------------------------------------------------------------------------------------------------------------------|
| [tools/\_\_init\_\_.py](tools/__init__.py) | 包标记——仅含模块文档字符串。                                                                                                                         |
| [tools/config.py](tools/config.py) | **系统配置。** 仅当用户**未**配置代理（或设了 `ESRwLLM_FORCE_DIRECT=1`）时，才把 `*.pytorch.org` / `*.huggingface.co` / `github.com` / `s3.amazonaws.com` 追加进 `NO_PROXY`；已配置的 `HTTP(S)_PROXY` 不会被绕过。`CUDA_VISIBLE_DEVICES` 缺省为 `0`，但尊重已有值。另提供 `configure_stdio()`：把 stdout/stderr 设为 UTF-8 + `errors="replace"`，避免中文控制台因 `ñ`/`ø`/emoji 崩溃（各入口脚本已在启动时调用）。在导入时执行，早于任何模型下载。 |
| [tools/env_check.py](tools/env_check.py) | **环境验证。** `check_ffmpeg()` — 验证 FFmpeg 是否在 PATH 中。`check_cuda()` — GPU 检测 + 实际内核启动测试，返回 `True`/`False`。                                 |
| [tools/llm_call.py](tools/llm_call.py) | **统一 LLM 调用层。** `create_llm_call()` 工厂含三种后端类（`LLMCallLocal`、`LLMCallOpenAI`、`LLMCallAnthropic`）。切分流水线和翻译引擎共用。启动时加载 [llm_config.json](llm_config.json)。 |
| [tools/music_detect.py](tools/music_detect.py) | **YAMNet 音乐/语音分析。** `YamNetScan` — 对波形执行一次 YAMNet 扫描，输出高置信度音乐区域（切块边界）、区间语音峰值与原始帧得分（`frame_scores()`）。`filter_hallucinations()` — 第二层置信度过滤，分两级：低于 `conf_hard` 无条件丢弃；介于 `conf_hard` 与 `conf_sus` 之间时，仅当检测不到并发语音才丢弃。 |
| [tools/audio_enhance.py](tools/audio_enhance.py) | **人声门控增益。** `enhance_speech()` — 按 30 s 分块把语音放大到目标电平（3 s 平滑），纯音乐帧增益保持 1.0；带逐帧峰值守卫与边缘淡入淡出。没有语音重叠的音乐不会被放大，但语音与音乐重叠时增益会同时抬升两者（SNR 不变）；平滑后仍有超出满幅的峰值时，整段波形等比衰减而不是削波。 |
| [tools/extract.py](tools/extract.py) | **词级提取、去重与重试解析。** `extract_words_from_result()` — 从 WhisperX 结果字典中提取词字典（`start`、`end`、`text`、`seg_idx`）。`dedup_overlap_words()` / `dedup_seam_words()` — 丢弃跨重叠/接缝解码窗口重复解码的词。`dedup_recovery_words()` — 丢弃补窗段中与主解码重复的词（键匹配 + ±0.6 秒时间窗）。`resolve_retry_segments()` — 岛式领段恢复。`fix_word_timestamps()` — 修正膨胀时间戳的后处理（跳过含数字的词）。`sanitize_word_timings()` — 修复解码窗口接缝处的倒序并保证 `end > start`（切分前也会对缓存词再跑一次）。 |
| [tools/number_align.py](tools/number_align.py) | **对齐前的数字口语化。** `expand_numbers()` 把数字 token 改写为读音（`256` → `two hundred and fifty six`），`collapse_numbers()` 再把对齐后的词折回原 token。Wav2Vec2 的 CTC 字典没有数字，WhisperX 会把它当通配符，导致句子提前结束、数字之后的词被压缩。 |
| [tools/cache.py](tools/cache.py) | **词级缓存。** `save_words_cache()` / `load_words_cache()` / `load_words_cache_meta()` — 将提取的词数据（含增强/补窗签名 meta 块）持久化/恢复为 JSON，用于重新切分调试。 |
| [tools/format.py](tools/format.py) | **SRT 时间格式化。** `format_srt_time()` — 将浮点秒数转换为 `HH:MM:SS,mmm` 的 SRT 时间格式。                                                                |
| [tools/export.py](tools/export.py) | **字幕导出。** `export_srt()` — 写入带序号和时间戳的 SRT；`end <= start` 的条目夹到 `MIN_CUE_DUR`（40 ms），避免 Premiere 拒绝导入。`export_txt()` — 写入纯文本或 SRT 格式文本。`export_word_level()` — 调试用的词级 SRT/TXT（_当前已注释掉_）。            |
| [tools/download_models.py](tools/download_models.py) | **模型预下载器。** 一次性脚本，将 Silero VAD、Wav2Vec2、NLTK 和 YAMNet 数据下载到本地缓存，使流水线完全离线运行。                                                                    |
| [tools/segment.py](tools/segment.py) | **LLM 切分引擎。** `segment_words()` 运行完整 10 阶段切分算法（参见 [docs/segmentation_pipeline_CN.md](docs/segmentation_pipeline_CN.md)）。每个段携带全局词区间 `ws`/`we`（缺失时才用 `_locate_words()` 按时间戳兜底）；阶段 8 负责切分（重标点 + 停顿切分），阶段 9 负责合并（A：连词片段，LLM 每批 20；B：<0.2 s 且紧挨下一条的孤儿 cue），阶段 10 紧急切分；`_finalize_segments()` 负责合法性（`end <= start` → 40 ms）、0.2 秒显示下限与去重叠，超限只计数（`over_limit`）。 |
| [tools/audit.py](tools/audit.py) | **导出后审计。** `audit_srt()` 报告非法 cue、重叠、过短/过长 cue、内部静音、近似重复、连词片段，以及与词缓存的 token 覆盖关系；`transcribe.py` 每次导出后打印 `[AUDIT]` 摘要（另有告警行 `[AUDIT] WARN`；审计本身失败时打印 `[AUDIT] skipped (...)`）。独立 CLI：`python -m tools.audit <file.srt> [--words <cache.json>]`（有告警时退出码为 `1`）。 |
| [tools/seg_rules.py](tools/seg_rules.py) | **基于规则的切分辅助。** `_comma_split()`、`_conjunction_split()` 和 `_find_ambiguous_conjunctions()`——从 `tools/segment.py` 抽出的纯规则逻辑（无 LLM 依赖）。 |
| [tools/seg_diff.py](tools/seg_diff.py) | **字符级 diff 检测 LLM 标点。** `_build_char_to_word()`、`_find_new_breaks()`、`_find_new_commas()`——使用 `difflib.SequenceMatcher` 将 LLM 添加的标点映射回输入词索引。 |
| [tools/non_split_bigrams.py](tools/non_split_bigrams.py) | **短语保护。** `NON_SPLIT_BIGRAMS` 集合（约 5700 条）包含固定表达、短语动词和搭配，这些内容不得在字幕段间切分。`would_break_phrase()` 用于阶段 4 的断点过滤、阶段 7 的连词切分与阶段 8 的递归切分（阶段 5/6/9/10 不查）。                            |
| [tools/vad_patch.py](tools/vad_patch.py) | **基于间隔与音乐感知的 VAD 合并补丁。** 用数据驱动的切分规则（自适应间隔、音乐边界、音乐内部、带重叠的 cap）替换 whisperx 的 `Vad.merge_chunks`。为音乐遮蔽的岛式窗口生成重叠区域与重试双窗口——供 `tools/extract.py` 去重使用；并为 VAD 漏检的语音补出额外解码窗口（YAMNet 语音证据减去已解码窗口）。 |
| [tools/llama/](tools/llama/) | **llama.cpp 二进制文件。** 预编译的 `llama-server.exe` + CUDA 12 DLL，用于本地 LLM 推理。已从 git 中排除——参见 [安装 → llama.cpp 二进制文件](#llamacpp-二进制文件)。          |

### `docs/` 目录

| 文件 | 用途                                                          |
|------|-------------------------------------------------------------|
| [docs/segmentation_pipeline.md](docs/segmentation_pipeline.md) | **10 阶段 LLM 切分算法文档（英文）。** 完整的算法流程图及各阶段的详细说明、保护机制和 LLM 调用总结。 |
| [docs/segmentation_pipeline_CN.md](docs/segmentation_pipeline_CN.md) | **10 阶段 LLM 切分算法文档（中文）。** 同上，中文版。                           |
| [docs/transcription_n_translation.md](docs/transcription_n_translation.md) | **转录与翻译技术实现（英文）。** ASR→对齐→切分流水线及翻译工厂后端的设计思路、参数选择和代码介绍。      |
| [docs/transcription_n_translation_CN.md](docs/transcription_n_translation_CN.md) | **转录与翻译技术实现（中文）。** 同上，中文版。                                  |
| [docs/models_n_performance.md](docs/models_n_performance.md) | **模型与性能（英文）。** 硬件需求，LLM 选型和基准测试状态。            |
| [docs/models_n_performance_CN.md](docs/models_n_performance_CN.md) | **模型与性能（中文）。** 同上，中文版。                                      |

---

## 安装

### 系统要求

| 类别 | 示例 | 安装方式 |
|----------|----------|---------------|
| **系统工具** | NVIDIA 驱动（≥ CUDA 12.8）、FFmpeg、Python venv | 手动（一次性） |
| **Python** | **3.10（已验证）**；3.11–3.13 有全部依赖的 wheel；**3.14 不要用**（torch 2.8.0+cu128 无 cp314 wheel） | 手动安装 |
| **llama.cpp 二进制** | `llama-server.exe` | 下载 zip → 解压到 `tools/llama/`（参见下方变体说明） |
| **预下载模型** | faster-whisper-large-v3、Phi-4 GGUF | 手动下载到 `models/` |
| **自动下载模型** | Silero VAD、Wav2Vec2、NLTK、YAMNet | `python tools/download_models.py` |

> **GPU vs CPU**：整个流水线（ASR + 对齐 + LLM）**自动检测 CUDA**，若无 GPU 则**回退至 CPU**。无需特殊标志——只需选择下方对应的 llama.cpp 变体。

### NVIDIA 驱动与 CUDA

项目依赖 PyTorch CUDA 12.8（参见 `requirements.txt` 中的 `torch==2.8.0+cu128`），**必须配合兼容的 NVIDIA 驱动**才能启用 GPU 加速。

| 需求 | 说明 |
|------|------|
| **NVIDIA GPU** | 架构 ≥ Maxwell（GTX 900 系列或更新），最低 4 GB 显存（推荐 8 GB+） |
| **NVIDIA 驱动** | 版本 ≥ **R570**（或更新版本） |
| **CUDA Toolkit** | **不需要安装。** PyTorch 自带 CUDA 运行时，`requirements.txt` 中的 `torch==2.8.0+cu128` 版本已经包含所需的 `cudart` 和 `cublas`。只需确保驱动足够新即可。 |
| **无 GPU / CPU 模式** | 程序自动检测 CUDA，不可用时自动回退到 CPU（速度较慢）。无需任何额外配置。 |

验证方式：运行 `nvidia-smi`，查看顶部显示的 **CUDA Version** 是否为 12.8 或更高。如果版本过低或没有输出，请从 [NVIDIA 驱动下载](https://www.nvidia.com/Download/index.aspx) 更新驱动。

### FFmpeg

Whisper 提取音频所必需。

```powershell
winget install Gyan.FFmpeg
# 或: choco install ffmpeg
# 或从 https://ffmpeg.org/download.html 下载并添加至 PATH
# 国内镜像: https://mirrors.tuna.tsinghua.edu.cn/ffmpeg/
```

验证：`ffmpeg -version`

### Python 虚拟环境

```powershell
# 创建 .venv（Python 3.10；3.11–3.13 亦可，3.14 不要用）
python -m venv .venv
# 激活
.venv\Scripts\activate

# 0) 先把 pip 升到最新：Python 3.10 自带的 pip 23.0.1 按系统本地编码（中文
#    Windows 为 GBK）解码 requirements.txt，对非 ASCII 字符会直接报
#    UnicodeDecodeError。requirements.txt 本身已保证纯 ASCII，升级只是双保险。
python -m pip install -U pip

# 1) 先装 CUDA 12.8 版 PyTorch（+cu128 不在 PyPI 上，必须指定官方索引）
pip install torch==2.8.0+cu128 torchaudio==2.8.0+cu128 torchvision==0.23.0+cu128 `
  --index-url https://download.pytorch.org/whl/cu128

# 2) 再装其余依赖（requirements.txt 里只有纯 PyPI 包）
pip install -r requirements.txt
# 国内镜像（可选，只作用于第 2 步）
pip install -r requirements.txt --index-url https://mirrors.aliyun.com/pypi/simple/
```

> **不要**在 `requirements.txt` 里保留 `--extra-index-url https://download.pytorch.org/whl/cu128`。pip 会把主索引与附加索引的候选合并取最优版本，而 pytorch 索引同时列出 sympy / networkx / typing_extensions 等纯 PyPI 包（链接指向 `files.pythonhosted.org`）；配合国内镜像安装时，这些包会被解析到不可达的 pythonhosted 地址并卡到超时。

### 代理设置（可选）

项目默认不设置任何代理。运行 `pip`、`hf download` 或 `python tools/download_models.py` 前，按需设置标准环境变量：

```powershell
$env:HTTPS_PROXY = "http://127.0.0.1:7890"
$env:HTTP_PROXY  = "http://127.0.0.1:7890"
```

`tools/download_models.py` 优先读 `ESRwLLM_HTTPS_PROXY` / `ESRwLLM_HTTP_PROXY`，没有则回落到上面的标准变量。YAMNet 的 hf-mirror 地址始终直连，只有它对应的官方 HuggingFace 回退源走代理；Silero、Wav2Vec2 与 NLTK 的下载遵循系统 `HTTP(S)_PROXY`。

> 两个 NLTK tokenizer 包由 `tools/download_models.py` 自己下载（jsDelivr → ghfast.top → gh-proxy.com → ghproxy.net → 官方 raw，前四个直连、最后一个走代理），不调用 `nltk.download()`。原因：nltk ≥ 3.10.3 一旦发现 `urllib.request.getproxies()` 返回非空就拒绝下载，而**只设了 `NO_PROXY`**（`{'no': '127.0.0.1,...'}`，很多 shell / IDE / agent 运行时的默认值）也算非空；反过来强制 `NLTK_ALLOW_PROXIED_URLOPEN=1` 也不是解法——没有真实代理时 nltk 会改走**直连** `raw.githubusercontent.com` 且**不设 socket 超时**，在直连被墙的机器上直接挂死而不报错。自己下载则代理可控、每个镜像 30 秒超时、可自动回退。

```powershell
# 可选：仅覆盖项目脚本使用的代理
$env:ESRwLLM_HTTPS_PROXY = "http://127.0.0.1:7890"
python tools/download_models.py
```

### llama.cpp 二进制文件

[llama.cpp](https://github.com/ggerganov/llama.cpp) 提供本地 LLM 推理引擎。根据你的硬件选择对应变体：

| 你的环境 | 下载 zip |
|-----------|--------------|
| **NVIDIA GPU（CUDA 12.x）** | `llama-bNNNN-bin-win-cuda12.4-x64.zip`（例如 [b9888](https://github.com/ggml-org/llama.cpp/releases/tag/b9888)） |
| **仅 CPU / 无 GPU** | `llama-bNNNN-bin-win-cpu-x64.zip`（同一发布页面） |

1. 访问 [llama.cpp releases](https://github.com/ggerganov/llama.cpp/releases) 页面
   - 国内加速代理：`https://ghproxy.com/https://github.com/ggml-org/llama.cpp/releases`
2. 下载对应环境的 zip 文件
3. 将**所有文件**解压至 `tools/llama/`

> **说明**：发布页上还有一个 **"CUDA 12.4 DLLs"** 独立包（`cudart-llama-bin-win-cuda-12.4-x64.zip`，约 750 MB）。这是可选的补充包——它提供 NVIDIA 官方的 cuBLAS 库，在部分 GPU 上比 `ggml-cuda.dll` 内置实现有轻微性能提升。标准 CUDA 版不依赖它也能正常工作。如需使用，将其中 3 个 DLL 解压到同一 `tools/llama/` 目录即可。

### 模型

将以下文件放入 `models/` 目录：

```text
models/
├── faster-whisper-large-v3/     # ~3 GB，来自 HuggingFace
└── *.gguf                       # LLM 模型（Phi-4 等）
```

LLM GGUF 模型下载链接见 [docs/models_n_performance_CN.md](docs/models_n_performance_CN.md)。

**faster-whisper-large-v3：**

```powershell
pip install huggingface-hub

# 方式 A — 默认下载
hf download Systran/faster-whisper-large-v3 --local-dir models/faster-whisper-large-v3

# 方式 B — 国内镜像 (hf-mirror.com)，速度更快
# Windows PowerShell:
$env:HF_ENDPOINT = "https://hf-mirror.com"
hf download Systran/faster-whisper-large-v3 --local-dir models/faster-whisper-large-v3

# 或使用镜像直链手动下载：
# https://hf-mirror.com/Systran/faster-whisper-large-v3/tree/main
```

**YAMNet（音乐检测）：** 由 `tools/download_models.py` 自动下载到 `models/yamnet/`——见下方 [自动下载](#自动下载)。

### 自动下载

```powershell
python tools/download_models.py
```
> 若下载缓慢，可在运行前设置镜像：PowerShell 中执行 `$env:HF_ENDPOINT = "https://hf-mirror.com"`

下载到 `models/hub/`（Silero VAD、Wav2Vec2、NLTK）和 `models/yamnet/`（YAMNet）：

| 模型 | 大小 | 使用者 | 描述 |
|-------|------|---------|-------------|
| **Silero VAD** | ~35 MB | whisperx（VAD） | 语音活动检测——在音频中定位语音片段 |
| **Wav2Vec2（base 960h）** | ~360 MB | WhisperX 对齐 | 音素级词时间戳对齐 |
| **NLTK punkt + punkt_tab** | ~64 MB（解压后；下载 ≈ 17 MB） | WhisperX 对齐（内部） | 句子边界检测，用于音素级强制对齐 |
| **YAMNet** | ~16 MB | music_detect（YAMNet 扫描） | 音乐区域检测 + 幻觉过滤所需的并发语音证据 |

**YAMNet（音乐检测）：**

流水线会对音频执行一次 YAMNet 扫描，用于定位音乐（在真实内容边界处切块）以及并发语音证据（防止把压在音乐上的真实语音误当作幻觉过滤掉）。`tools/download_models.py` 会把单体模型 `yamnet.onnx` 安装到 `models/yamnet/`；`tools/music_detect.py` 通过 `onnxruntime` 运行它。

打包版 exe 已内置 YAMNet（位于 `_internal/models/yamnet/`），因此该步骤仅源码安装需要。

---

## 快速上手

```powershell
# 1. 转写单个视频/音频（可接受 mp4/mkv/avi/mov/wav/mp3/m4a/flac）
python scripts/transcribe.py -i input/input.mp4

# 2. 翻译现有字幕（自动识别 SRT 或 TXT）
python scripts/translate.py -i output/input.srt

# 3. 转写 + 翻译一条命令
python main.py -i input/input.mp4 -translate true

# 4. 转写 + 翻译使用不同后端
python main.py -i input/input.mp4 -translate true -seg_backend local -transl_backend deepseek

# 5. 批处理文件夹中所有视频
python batch.py

# 6. 批处理 + 翻译
python batch.py -translate true
```

---

## 使用说明

### 1. LLM 后端与共享配置

**转录切分**（`scripts/transcribe.py`）和**翻译引擎**（`scripts/translate.py`）共用同一套 LLM 调用层。支持的后端：

| 后端 | API 格式 | 默认模型 | 认证方式 |
|------|----------|---------|---------|
| `local` | llama-server 子进程 | `phi-4` | — |
| `deepseek` | 自动检测：OpenAI `/chat/completions` **或** Anthropic Messages | `deepseek-flash` | `openai_api_key` |
| `openai` | OpenAI 兼容 | `gpt-6.1-terra` | `openai_api_key` |
| `qwen` | OpenAI 兼容 | `qwen3.8-max` | `openai_api_key` |
| `gemini` | OpenAI 兼容 | `gemini-3.8-flash` | `openai_api_key` |
| `anthropic` | Anthropic Messages | `claude-opus-5-5` | `anthropic_api_key` |

> **本地后端提示：** `llama-server` 固定以 `-c 4096`（上下文）、`-t 12`（线程）和端口 `8088` 启动。启动前会**杀掉任何已占用该端口的进程**（`_free_port()`），请勿在该端口上运行其他服务。

后端 URL、默认模型和本地模型定义（GGUF 文件名、层数、聊天模板、推理标记）在 [`llm_config.json`](llm_config.json) 中配置，详见 [transcription_n_translation_CN.md](docs/transcription_n_translation_CN.md) - "1.6 ``llm_config.json`` 配置参考"。

**API 密钥和自定义 base URL** 位于 [llm_config.json](llm_config.json) 顶部（结构示意，`//` 注释在真实文件中不存在）：

```jsonc
{
    "openai_api_key": "",
    "anthropic_api_key": "",
    "api_base_url": "",
    "backends": {
        // 在线 API 后端——见上方表格
    },
    "local_models": {
        // 本地 GGUF 模型
    }
}
```

API 密钥字段（`openai_api_key`、`anthropic_api_key`、`api_base_url`）是**共享的**——同时作用于切分后端和翻译后端。翻译专用字段（`target_lang`、`target_lang_code` 等）配置在 [translate_config.json](translate_config.json) 中，详见 [transcription_n_translation_CN.md](docs/transcription_n_translation_CN.md) - "3.1 翻译配置"。

或使用 `.env` 文件设置 API 密钥（路径：项目根目录 `.env`）：**仅当 `llm_config.json` 中的密钥字段为空时生效**

```ini
# ── LLM 后端 API 密钥（切分与翻译共用） ──

OPENAI_API_KEY=sk-your-key-here

# Anthropic 专用（仅后端为 anthropic 时需要）
ANTHROPIC_API_KEY=sk-ant-your-key-here

# 可选：自定义 OpenAI 兼容 base URL（作为 api_base_url 的回退）
API_BASE_URL=

```

`API_BASE_URL` 规则相同：仅当 `llm_config.json` 中的 `api_base_url` 为空时才会使用。

### 2. `scripts/transcribe.py` — 转录流水线

```powershell
python scripts/transcribe.py -i <输入文件> [选项]
```

通过 WhisperX + Wav2Vec2 将音视频转写为词级对齐的时间戳，然后通过 LLM 将词切分为字幕块。输出 SRT + TXT。
重新运行时加载词级 JSON 缓存（`cache/<stem>_words.json`），跳过转录 + 对齐的步骤。缓存记录了增强 / 补窗 / 对齐三个签名，以及一个词表指纹（词表相关代码的 AST + 所有影响词表的参数）；任一变化都会使缓存失效并重新转录（打印 `[CACHE] ... re-transcribing`）。更多细节请参考 [transcription_n_translation_CN.md](docs/transcription_n_translation_CN.md) - "二、转录流水线"。

#### 参数

| 参数 | 默认值 | 描述                                                  |
|------|--------|-----------------------------------------------------|
| `-i, --input <path>` | `input/input.mp4` | 输入视频或音频文件（.mp4/.mkv/.avi/.mov/.wav/.mp3/.m4a/.flac） |
| *（位置参数）* | — | `python scripts/transcribe.py input/x.mp4` 等价于 `-i input/x.mp4` |
| `-o, --output <path>` | `output/<stem>.srt` | 输出 SRT 文件路径                                         |
| `-seg_backend <name>` | `local` | 切分后端。可选项见 [1. LLM 后端与共享配置](#1-llm-后端与共享配置)。         |
| `-seg_model <name>` | 各后端默认 | 切分用模型（如 `phi-4`、`gpt-6.1-terra`；默认取决于后端）             |
| `-gpu_layers, -gpu-layers <N>` | 自动检测 | 本地 LLM 使用的 GPU 层数（0 = 仅 CPU）                        |
| `-no_cache, -no-cache` | — | 禁用词级 `.json` 缓存（默认启用缓存） |
| `-recover_vad_gaps` | `true` | VAD 漏区补窗：在 YAMNet 听到语音、但 VAD 窗口未覆盖处追加解码窗口（`true` / `false`） |

每条字幕的上限目前写死在 `scripts/transcribe.py`：`max_words` 25、`max_chars` 100、`max_dur` 9.0 秒、`min_words` 4；没有对应的 CLI 参数。

#### 流水线

```text
输入视频
  │
  ├─ 1. 音频解码 + YAMNet 音乐扫描 + 人声门控增益
  ├─ 2. WhisperX ASR（faster-whisper-large-v3 + Silero VAD，基于间隔与音乐感知的切块合并 + VAD 漏区补窗）
  ├─ 3. 岛式领段恢复 + 语音证据幻觉过滤
  ├─ 4. Wav2Vec2 音素级强制对齐（对齐前先把数字展开为读音）
  ├─ 5. 词去重（重叠窗口 + 窗口接缝 + VAD 漏区补窗 + 跨段文本重叠）与时间戳修正
  ├─ 6. LLM 标点与切分（通过 -seg_backend / -seg_model 指定后端与模型）
  │      阶段 1-3：  规则分组（按 .?! 分组、标记超长组、合并为块）
  │      阶段 4：    LLM 填充缺失标点（分块 + 上下文）
  │      阶段 5：    根据断点构建片段（每段携带全局 ws/we）
  │      阶段 6：    按从句逗号强切（段 ≥2 词；仅从句逗号，逗号右侧首词须为从句起始词/展开起始词，两侧均 ≥ min_words）
  │      阶段 7：    连词切分（but/so/or/and+从句起始词按规则切；仅歧义时问 LLM）
  │      阶段 8：    切分 — LLM 超长句重标点（递归）→ 停顿切分（>1.5 s 静音）
  │      阶段 9：    合并 — (A) 连词片段（LLM 分类器，分批）
  │                            (B) <0.2 s 且紧挨下一条的孤儿 cue（纯规则）
  │      阶段 10：   紧急切分（词数 / 字符数 / 时长），随后做近似重复去重
  └─ 7. 导出 SRT + TXT
```

#### 输出文件

| 文件 | 描述 |
|------|------|
| `output/<stem>.srt` | 带时间戳的字幕文件 |
| `output/<stem>.txt` | SRT 格式文本（含序号与时间戳） |
| `cache/<stem>_words.json` | 缓存的 ASR 词数据（重新运行时复用） |

#### 示例

```powershell
# 默认
python scripts/transcribe.py -i input/input.mp4

# 自定义输出路径
python scripts/transcribe.py -i input/input.mp4 -o D:/output/lecture.srt

# 仅 CPU 切分（无 GPU offload）
python scripts/transcribe.py -i input/input.mp4 -gpu_layers 0

# 使用在线 LLM 切分
python scripts/transcribe.py -i input/input.mp4 -seg_backend openai -seg_model gpt-6.1-terra

# 不使用缓存
python scripts/transcribe.py -i input/input.mp4 -no_cache
```

---

### 3. `scripts/translate.py` — 翻译流水线

使用**本地 LLM**（通过 llama-server 调用）或**5 种在线 API 后端**翻译 SRT（保留时间码）或纯文本 TXT 文件。
自动检测输入格式——SRT 文件保留时间码，TXT 文件按纯文本行处理。

支持两种翻译模式：
- **`accurate`**（默认）：**推荐本地模型使用**。
- **`flexible`**：**推荐在线 API 后端使用**。`allow_flexible_word_order` 和 `allow_simplify_wording` 配置项仅在此模式下生效。

两种翻译模式的细节详见 [transcription_n_translation_CN.md](docs/transcription_n_translation_CN.md) - "3.3.1 翻译模式"。

```powershell
python scripts/translate.py -i <input> [选项]
```

#### 参数

| 参数 | 默认值 | 描述                                                                               |
|------|--------|----------------------------------------------------------------------------------|
| `-i, --input <path>` | **（必需）** | 输入 `.srt` 或 `.txt` 文件（按内容自动检测格式）                                                 |
| `-o, --output <path>` | 自动 | 输出文件路径                                                                           |
| `-transl_backend <name>` | `local` | 翻译后端。可选项同 scripts/transcribe.py。                                                 |
| `-transl_model <name>` | 各后端默认 | 所选后端对应的模型名称，可选项同 scripts/transcribe.py。                                          |
| `-src_lang <name>` | `English` | 源语言名称（目前只支持英语）。覆盖 translate_config.json 中的 `source_lang`。                                 |
| `-tgt_lang <name>` | `Chinese` | 目标语言名称。覆盖 translate_config.json 中的 `target_lang`。省略时自动补全 `-tgt_lang_code`。       |
| `-tgt_lang_code <code>` | `CN` | 用于文件名后缀的语言代码。覆盖 translate_config.json 中的 `target_lang_code`。省略时自动补全 `-tgt_lang`。 |
| `-mode <name>` | `accurate` | 翻译模式：`accurate`（每次 2 行）+ `flexible`（每次 4 行，含时间码）                                 |
| `-max_merge_chars <N>` | 不限制 | 合并翻译输出的最大字符数（CJK 字符按 1 个字符计算）。超过此限制的合并会被拒绝，并按三级回退修复（时间比例切分 → accurate 两行 → 单行）；中间一级仅在 `flexible` 模式执行。 |
| `-max_merge_gap <N>` | 不限制 | 合并组内相邻字幕之间的最大时间间隔（秒）。间隔超过此限制的合并会被拒绝。仅适用于带时间码的输入。 |
| `-gpu_layers, -gpu-layers <N>` | 自动检测 | 本地 LLM 使用的 GPU 层数（0 = 仅 CPU），同 scripts/transcribe.py                                                    |

#### 示例

```powershell
# 本地 Phi-4 — 将 TXT 翻译为中文（默认）
python scripts/translate.py -i output/input.txt
# → output/input_CN.txt

# 本地 Phi-4 — 翻译 SRT（保留时间码）
python scripts/translate.py -i output/input.srt
# → output/input_CN.srt + output/input_CN.txt

# 在线后端
python scripts/translate.py -i output/input.srt -transl_backend deepseek
python scripts/translate.py -i output/input.srt -transl_backend openai -transl_model gpt-6.1-terra
python scripts/translate.py -i output/input.srt -transl_backend anthropic -transl_model claude-opus-5-5

# 使用 DeepSeek（flexible 模式）翻译为日语
python scripts/translate.py -i output/input.txt -transl_backend deepseek -tgt_lang Japanese -tgt_lang_code JP -mode flexible

# 自定义输出路径（TXT 输入 → 输出 .txt；-o 指定目录和文件名主干，扩展名自动选择）
python scripts/translate.py -i output/input.txt -o D:/output/lecture_JP

# 指定源语言
python scripts/translate.py -i output/input.txt -src_lang English -tgt_lang Chinese
```

---

### 4. `main.py` — 编排入口（转写 + 翻译）

```powershell
python main.py -i <输入文件> [选项]
```

`main.py` 是编排入口，直接导入调用 `scripts.transcribe.transcribe_file()` 和/或 `scripts.translate.translate_file()`。
它不重新实现流水线——调用的是与独立脚本相同的函数。

| `-transcribe` | `-translate` | 行为 |
| ------------ | ----------- | ---- |
| `true`（默认） | `false`（默认） | 仅转写（ASR + 切分 → SRT/TXT） |
| `true` | `true` | 先转写，再翻译生成的 SRT |
| `false` | `true` | 纯翻译（输入需为 `.srt` 或 `.txt`） |
| `false` | `false` | 错误：至少需启用一项 |

#### 参数

| 参数 | 默认值 | 描述                                             |
|------|--------|------------------------------------------------|
| `-i, --input <path>` | `input/input.mp4` | 输入文件（转写：音视频；纯翻译：`.srt`/`.txt`）                 |
| *(位置参数)* | — | `python main.py input/x.mp4` 等价于 `-i input/x.mp4` |
| `-o, --output <path>` | `output/<stem>.srt` / `output/<stem>_CN.srt` | 转写模式同 scripts/transcribe.py；纯翻译模式下 `-o` 指定目录 + 文件名主干，**原样使用**——不会自动追加语言后缀（需要后缀请写进主干，或省略 `-o` 以获得 `output/<stem>_CN.srt`）                        |
| `-transcribe` | `true` | 启用转写（`true`/`false`）                           |
| `-translate` | `false` | 启用翻译（`true`/`false`）                           |
| `-seg_backend <name>` | `local` | 同 scripts/transcribe.py                        |
| `-seg_model <name>` | 各后端默认 | 同 scripts/transcribe.py                        |
| `-transl_backend <name>` | `local` | 同 scripts/translate.py                         |
| `-transl_model <name>` | 各后端默认 | 同 scripts/translate.py                         |
| `-src_lang <name>` | `English` | 同 scripts/translate.py                         |
| `-tgt_lang <name>` | `Chinese` | 同 scripts/translate.py                         |
| `-tgt_lang_code <code>` | `CN` | 同 scripts/translate.py                         |
| `-mode <name>` | `accurate` | 同 scripts/translate.py                         |
| `-max_merge_chars <N>` | 不限制 | 同 scripts/translate.py |
| `-max_merge_gap <N>` | 不限制 | 同 scripts/translate.py |
| `-gpu_layers, -gpu-layers <N>` | 自动检测 | 同 scripts/transcribe.py 和 scripts/translate.py |
| `-no_cache, -no-cache` | — | 同 scripts/transcribe.py                        |
| `-recover_vad_gaps` | `true` | 同 scripts/transcribe.py（VAD 漏区补窗） |

> **注意：** `-mode` 要求 `-translate true`。无翻译时传入 `-mode` 会报错退出。

#### 示例

```powershell
# 仅转写（默认）
python main.py -i input/input.mp4

# 转写 + 翻译为中文（本地 Phi-4）
python main.py -i input/input.mp4 -translate true

# 转写 + 在线 API 翻译（flexible 模式）
python main.py -i input/input.mp4 -translate true -transl_backend deepseek -mode flexible

# 纯翻译（现有字幕）
python main.py -transcribe false -translate true -i output/lecture.srt

# 切分和翻译使用不同模型
python main.py -i input/input.mp4 -translate true -seg_backend local -seg_model phi-4 -transl_backend openai -transl_model gpt-6.1-terra
```

---

### 5. `batch.py` — 批处理

处理文件夹中所有**匹配**的文件，每个文件在独立的子进程中运行（每个文件拥有独立的 CUDA 上下文——文件间无 VRAM 泄漏）。

通过 `-ext` 参数支持视频（.mp4、.mkv、.avi、.mov）和音频（.wav、.mp3、.m4a、.flac）输入。

**每次运行只处理一种扩展名**：`-ext` 只接受单个值，同目录下其他扩展名的文件会被跳过——运行时会打印 `Skipped N file(s) not matching .mp4`，不会静默丢弃。扫描**不递归**：子文件夹会被忽略，`-i` 要指向确切的目录。输出名取自文件主名（`output/<stem>.srt`、`cache/<stem>_words.json`），因此同一目录下请避免出现主名相同、扩展名不同的文件。

```powershell
python batch.py [选项]
```

#### 参数

| 参数 | 默认值 | 描述                             |
|------|--------|--------------------------------|
| `-i, --input <dir>` | `input/` | 输入文件夹                          |
| `-o, --output <dir>` | `output/` | 输出文件夹                          |
| `-ext <ext>` | `.mp4` / `.srt` / `.txt` | 要搜索的文件扩展名（如 `.mp3`、`.wav`、`.mkv`）。**只接受单个值——每次运行只处理一种扩展名**。transcribe 模式默认 `.mp4`，translate-only 模式默认 `.srt` 和 `.txt`。 |
| `-transcribe` | `true` | 同 main.py                      |
| `-translate` | `false` | 同 main.py                      |
| `-seg_backend <name>` | `local` | 同 scripts/transcribe.py        |
| `-seg_model <name>` | 各后端默认 | 同 scripts/transcribe.py        |
| `-transl_backend <name>` | `local` | 同 scripts/translate.py         |
| `-transl_model <name>` | 各后端默认 | 同 scripts/translate.py         |
| `-src_lang <name>` | `English` | 同 scripts/translate.py         |
| `-tgt_lang <name>` | `Chinese` | 同 scripts/translate.py         |
| `-tgt_lang_code <code>` | `CN` | 同 scripts/translate.py         |
| `-mode <name>` | `accurate` | 同 scripts/translate.py         |
| `-max_merge_chars <N>` | 不限制 | 同 scripts/translate.py |
| `-max_merge_gap <N>` | 不限制 | 同 scripts/translate.py |
| `-gpu_layers, -gpu-layers <N>` | 自动检测 | 同 scripts/transcribe.py 和 scripts/translate.py      |
| `-no_cache, -no-cache` | — | 同 scripts/transcribe.py        |
| `-recover_vad_gaps` | `true` | 同 scripts/transcribe.py（VAD 漏区补窗） |

#### 示例

```powershell
# 处理 input/ 中所有 MP4 文件
python batch.py

# 自定义文件夹
python batch.py -i D:/videos -o D:/output

# 处理 MKV 文件
python batch.py -ext .mkv

# 处理音频文件（MP3、WAV）
python batch.py -ext .mp3
python batch.py -ext .wav

# 同一文件夹内音频 + 视频混放：按扩展名分次运行
python batch.py -ext .mp4
python batch.py -ext .mp3

# 批处理 + 翻译所有文件（本地 Phi-4）
python batch.py -translate true

# 批处理 + 在线 API 翻译（flexible 模式）
python batch.py -translate true -transl_backend deepseek -transl_model deepseek-flash -mode flexible

# 批量使用在线 API 翻译（固定 .srt，避免目录里的 .txt 备注/清单被当成字幕）
python batch.py -transcribe false -translate true -i D:/subtitles/ -o D:/subtitles_translated/ -ext .srt -transl_backend deepseek

# 在线切分 + 本地翻译（不建议）
python batch.py -seg_backend openai -seg_model gpt-6.1-terra -translate true
```

## 支持的输入格式

`.mp4`、`.mkv`、`.avi`、`.mov`、`.wav`、`.mp3`、`.m4a`、`.flac`

---

## 目录结构

```text
ESRwLLM/
├── main.py                 # 编排入口——一条命令完成转写 + 翻译
├── batch.py                # 批处理入口
├── translate_config.json   # 翻译用户配置
├── llm_config.json         # LLM 后端与模型配置
├── README.md               # 英文版文档
├── README_CN.md            # 中文版文档（本文件）
├── requirements.txt
├── packaging.spec          # PyInstaller 打包配置（main.exe / translate.exe / batch.exe）
├── LICENSE
├── .gitignore
├── tests/                  # 单元测试（python -m unittest discover -s tests）
├── scripts/
│   ├── transcribe.py       # 转录流水线（ASR → 对齐 → 切分 → 导出）
│   └── translate.py        # 翻译流水线（6 种后端，accurate/flexible 模式）
├── models/
│   ├── hub/                        # 本地模型缓存
│   │   ├── checkpoints/            # Wav2Vec2 对齐模型（~360 MB）
│   │   ├── nltk_data/              # NLTK 分词数据（~64 MB）
│   │   └── snakers4_silero-vad_master/  # Silero VAD 语音活动检测（~35 MB）
│   ├── yamnet/                     # YAMNet 模型（~16 MB，download_models.py 下载）
│   ├── faster-whisper-large-v3/    # ASR 模型（~3 GB）
│   └── *.gguf           # 用于切分与翻译的 LLM
├── docs/
│   ├── segmentation_pipeline.md           # 10 阶段 LLM 切分算法文档（英文）
│   ├── segmentation_pipeline_CN.md        # 10 阶段 LLM 切分算法文档（中文）
│   ├── transcription_n_translation.md     # 转录与翻译技术实现文档（英文）
│   ├── transcription_n_translation_CN.md  # 转录与翻译技术实现文档（中文）
│   ├── models_n_performance.md            # 模型与性能（英文）
│   └── models_n_performance_CN.md         # 模型与性能（中文）
├── tools/
│   ├── llama/
│   │   └── llama-server.exe        # llama.cpp 推理服务器（CUDA）
│   ├── __init__.py                 # 包标记
│   ├── config.py                   # 环境与 GPU 配置
│   ├── env_check.py                # FFmpeg 与 CUDA 验证
│   ├── llm_call.py                 # 统一 LLM 调用层（全部后端）
│   ├── extract.py                  # 词级提取 + 去重（重叠/接缝/补窗）
│   ├── cache.py                    # 词级 JSON 缓存
│   ├── format.py                   # SRT 时间格式化
│   ├── export.py                   # SRT / TXT 导出
│   ├── download_models.py          # 自动下载脚本
│   ├── segment.py                  # LLM 切分引擎（10 阶段）
│   ├── seg_rules.py                # 基于规则的切分辅助
│   ├── seg_diff.py                 # 字符级 diff 检测 LLM 标点
│   ├── non_split_bigrams.py        # 短语保护二元组
│   ├── music_detect.py             # YAMNet 音乐扫描 + 两级幻觉过滤
│   ├── audio_enhance.py            # 人声门控增益（无语音重叠的音乐不放大）
│   ├── audit.py                    # 导出后 SRT 审计（[AUDIT] 行）
│   ├── number_align.py             # 对齐前的数字口语化
│   ├── vad_patch.py                # 基于间隔/音乐感知的 VAD 合并补丁
│   └── _patch_transformers.py      # Transformers 离线补丁（内部）
├── input/                  # 默认输入文件夹
├── output/                 # 默认输出文件夹
└── cache/                  # 词级 ASR 缓存
```

### 测试

仓库在 `tests/` 下提供单元测试（对齐回归、cue 策略、数字对齐、段索引、阶段 9、时间戳、词流水线）：

```powershell
python -m unittest discover -s tests
# 可选：已安装 pytest 时
pytest tests
```

### 打包

`packaging.spec` 生成单个 `dist/ESRwLLM/` 目录，三个启动器共享一个 `_internal/`：

```text
dist/ESRwLLM/
├── main.exe          # 转写 + 翻译
├── translate.exe     # 仅翻译
├── batch.exe         # 批处理
└── _internal/        # 共享依赖（tools/、torch/、whisperx/、models/hub/）
```

```powershell
pyinstaller packaging.spec
```

`models/hub/`（Silero VAD、Wav2Vec2、NLTK）与 `models/yamnet/yamnet.onnx` 会被打包；Whisper ASR 模型会复制到可执行文件旁。`llm_config.json`、`translate_config.json`、`input/`、`output/`、`cache/` 保留在 `.exe` 旁，便于用户编辑。

---

## 常见问题

### 中文 Windows 控制台报 `UnicodeEncodeError: 'gbk' codec can't encode ...`

各入口（`main.py` / `batch.py` / `scripts/transcribe.py` / `scripts/translate.py`）启动时都会调用 `tools/config.py` 的 `configure_stdio()`，把 stdout/stderr 设为 UTF-8 + `errors="replace"`，正常不会再崩溃。若是从其他脚本调用本项目、或想手动兜底：

```powershell
chcp 65001
$env:PYTHONIOENCODING = "utf-8"
```

### `pip install` 卡在 `files.pythonhosted.org` 直到超时

`requirements.txt` 现在**故意不再包含**任何 PyTorch 索引。如果你把 `--extra-index-url https://download.pytorch.org/whl/cu128` 加回去，pip 会把两个索引的候选合并取最优版本，而 pytorch 索引同时列出 `sympy` / `networkx` / `typing_extensions` 等、链接指向 `files.pythonhosted.org`，在镜像网络上就会卡在这些不可达地址上超时。请按 [Python 虚拟环境](#python-虚拟环境) 的两步安装：先用 `--index-url https://download.pytorch.org/whl/cu128` 单独装 PyTorch，再 `pip install -r requirements.txt`。

### 有 N 卡却仍在用 CPU 跑转写

只执行 `pip install -r requirements.txt` 永远装不到 CUDA 版：`+cu128` 不在 PyPI 上，whisperx 只要求 `torch~=2.8.0`，pip 用纯 CPU 的 wheel 就能满足约束——不报警、不报错，静默跑在 CPU 上。`tools/env_check.py` 现在会识别这种情况（`torch.version.cuda is None` 而 `nvidia-smi -L` 能列出 GPU）并打印重装命令；按上面两步安装的第 1 步重装即可。

### 装 requirements 时报 `UnicodeDecodeError: 'gbk' codec can't decode byte 0xNN`

pip ≤ 23.x（含 Python 3.10 自带的 23.0.1）用**系统本地编码**而不是 UTF-8 解码 requirements 文件，注释里一个 em dash 就能让整个安装中断在中文 Windows 上。`requirements.txt` 因此保持严格纯 ASCII；同时按安装指南先执行 `python -m pip install -U pip`。

### 已设置代理，下载模型仍失败

`tools/config.py` 只在**未配置代理**时才把 `github.com` / `huggingface.co` / `pytorch.org` 排除出代理；如果你确实希望这些域名强制直连，设 `$env:ESRwLLM_FORCE_DIRECT = "1"`。反之若代理可用但某些域名被绕过，检查 `NO_PROXY` 是否被其他工具写入。

### `python tools/download_models.py` 报 `3 / 4 models ready`

NLTK 的下载与校验现在只在 `models/hub/nltk_data` 内进行，不再遍历 `C:\nltk_data`、`D:\nltk_data`、`E:\nltk_data` 等默认路径，也不再把可用的 `punkt.zip` 删掉重下。离线且数据已解压时，脚本会保留现有数据并判为成功。

---

## 许可证

本项目采用 [MIT 许可证](LICENSE)。
