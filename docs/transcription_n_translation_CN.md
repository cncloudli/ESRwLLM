# 转录与翻译技术实现

本文档介绍项目中语音转录（ASR → 对齐 → 后处理）和翻译（本地/在线 LLM）的技术实现细节。README 中已有的用法说明不再重复。

---

## 一、LLM 后端基础设施

切分流水线和翻译引擎共享同一个统一的 LLM 调用层。本章介绍后端类型、调用接口和共用配置——所有与 LLM 推理相关的内容，无论调用方是谁。

### 1.1 整体架构

项目的全部 LLM 交互都委托给统一的 [`tools/llm_call.py`](../tools/llm_call.py) 层，提供通用的 `chat()` 接口，支持三种后端类型：

```
tools/llm_call.py              # 统一 LLM 调用层
  ├─ LLMCallLocal              # 本地 llama-server 子进程
  ├─ LLMCallOpenAI             # OpenAI 兼容 API（DeepSeek, OpenAI, Qwen, Gemini）
  └─ LLMCallAnthropic          # Anthropic Messages API

tools/segment.py               # 切分流水线（10 阶段）
  └─ segment_words()           # 标点填充 + 连词分类
       └─ llm_call.chat()      # 经由 create_llm_call() 工厂

scripts/translate.py           # 翻译引擎
  └─ translate()               # 滑动窗口翻译
       └─ llm_call.chat()      # 经由 create_llm_call() 工厂
```

`LLMCall.chat()` 接口接受 `system`、`user`、`max_tokens`、`temperature`、`cache_prompt` 参数，内部统一处理后端差异。

[`create_llm_call()`](../tools/llm_call.py) 工厂根据后端名选择对应的类：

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
        base = base_url or cfg["base_url"]  # 来自 llm_config.json
        if "anthropic" in base.lower():
            return LLMCallAnthropic(model=m, api_key=api_key, base_url=base)
    return LLMCallOpenAI(backend=backend, model=m, api_key=api_key, base_url=base_url)
```

### 1.2 本地后端

#### 1.2.1 可用模型

可用的本地模型及其 GGUF 文件、层数、聊天模板和推理标记详见 [1.6 ``llm_config.json`` 配置参考](#16-llm_configjson-配置参考)。

#### 1.2.2 llama-server 子进程管理

`LLMCallLocal` 管理一个 `llama-server.exe` 子进程的生命周期：

**启动** — [`LLMCallLocal.start()`](../tools/llm_call.py)：
```python
cmd = [
    self.server_path, "-m", self.model_path,    # GGUF 模型路径
    "--port", str(self.port),
    "-t", str(self.num_threads),                 # CPU 线程数
    "-c", str(self.context_size),                # 上下文长度
    "--cont-batching",                            # 连续批处理
    "-ngl", str(self.gpu_layers),                 # GPU 层数
]
self.server_proc = subprocess.Popen(..., creationflags=subprocess.CREATE_NO_WINDOW)
```

启动后轮询 `/health` 端点，最多等待 120s 直到服务就绪。

**推理** — [`LLMCallLocal.chat()`](../tools/llm_call.py)：
```python
r = requests.post(
    f"{self.server_url}/completion",
    json={
        "prompt": prompt,           # 已格式化的完整提示词
        "n_predict": n_pred,        # 动态预测长度（max_tokens 参数映射而来）
        "temperature": temperature,  # 低温度 → 确定性输出
        "cache_prompt": cache_prompt,  # KV-cache 复用（可选）
    },
    proxies=NO_PROXY,               # 绕过系统代理直连本地服务
    timeout=120,                    # 单次推理超时
)
```

> **注意：** `temperature` 默认值为 `0`；调用者可在调用时传入自己的值。`n_predict` 在未指定 `max_tokens` 时默认为 `max(64, len(user) // 4 + 30)`，但翻译引擎等调用者始终会传入显式值。
>
> **注意（思考抑制）：** 使用推理模型（即 `_REASONING_MODELS` 中的模型，目前仅为 `qwen3.5-9b`）时，[`LLMCallLocal.chat()`](../tools/llm_call.py) 会在模板包裹**之前**自动在 system prompt 末尾追加思考/思维链抑制指令。这与在线后端通过 API 参数 `body["thinking"] = {"type": "disabled"}` 禁用思考模式的效果相同（见 [1.3.1 OpenAI 兼容后端](#131-openai-兼容后端llmcallopenai)），但由于 `/completion` 端点没有对应的 API 参数，改为在提示词层面实现同一目的。同一模型列表也驱动 `strip_reasoning()` 后处理（见 [3.3.4 LLM 调用](#334-llm-调用)）。

**关闭** — [`LLMCallLocal.stop()`](../tools/llm_call.py)：四级关闭策略：
1. `proc.terminate()` + 5s 等待
2. 如失败 → `proc.kill()` + 3s 等待
3. 如仍存活 → `taskkill /F /PID` 强制终止
4. 如端口仍被占用 → `taskkill /F /T /PID` 强制终止进程树

#### 1.2.3 GPU 层数自动检测：[`auto_gpu_layers()`](../tools/llm_call.py)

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
        available = free_mib / 1024.0 - 1.2   # GB, 预留 1.2 GB buffer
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

优先通过 nvidia-smi 查询实际空闲显存（减去 1.2 GB buffer 给 CUDA 上下文 + KV cache），失败则回退到 CUDA total_memory 估算（减去 1.5 GB）。

### 1.3 在线后端

#### 1.3.1 OpenAI 兼容后端：[`LLMCallOpenAI`](../tools/llm_call.py)

统一使用 `/chat/completions` 端点，构造标准的 `system` + `user` 消息格式：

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
# DeepSeek 默认启用 thinking 模式，会消耗 token 预算；
# 使用 DeepSeek 时显式禁用。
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

**兼容性处理：** DeepSeek V4 默认启用思考（thinking）模式，会消耗 token 预算导致 `content` 为空。代码自动添加 `body["thinking"] = {"type": "disabled"}` 来禁用。

支持的后端共用一个客户端实现，仅在 `base_url` 和默认模型上不同。完整后端列表及其 base URL 详见 [1.6 ``llm_config.json`` 配置参考](#16-llm_configjson-配置参考)。

#### 1.3.2 Anthropic 后端：[`LLMCallAnthropic`](../tools/llm_call.py)

使用 Anthropic Messages API 格式，与 OpenAI 兼容格式不同：

```python
r = requests.post(
    f"{self.base_url}/v1/messages",
    json={
        "model": self.model,
        "system": system,                    # 顶层 system 参数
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

**特殊处理：** DeepSeek 支持两种 API 格式，通过 `api_base_url` 是否包含 `"anthropic"` 自动判断使用 OpenAI 格式还是 Anthropic Messages 格式（见 [`create_llm_call()`](../tools/llm_call.py) 中的 DeepSeek 分支）。后端 base URL 和默认模型列表见 [1.6 ``llm_config.json`` 配置参考](#16-llm_configjson-配置参考)。

### 1.4 提示词模板格式化

本地推理时，`system` 和 `user` 字符串需要用模型对应的聊天模板包裹后才能发送到 `/completion`。由 [`_fmt_prompt()`](../tools/llm_call.py) 处理，通过 `_MODEL_TEMPLATES` 字典按模型名派发：

```python
# 模板映射来自 llm_config.json 启动时加载:
# {"phi-4": "phi", "qwen3.5-9b": "qwen", "ministral-3-8b": "ministral", ...}
_MODEL_TEMPLATES = _LLM_CONFIG["model_templates"]

def _fmt_prompt(system, user, model="phi-4"):
    tmpl = _MODEL_TEMPLATES.get(model, "phi")
    # ...
```

**Phi-4 模板**（默认回退）：
```
<|system|>
{system}
<|end|>
<|user|>
{user}
<|end|>
<|assistant|>
```

**Qwen ChatML 模板**（qwen3.5-9b）：
```
<|im_start|>system
{system}
<|im_end|>
<|im_start|>user
{user}
<|im_end|>
<|im_start|>assistant
```

**Ministral 模板**（ministral-3-8b、ministral-3-14b-instruct）：
```
[SYSTEM_PROMPT]{system}[/SYSTEM_PROMPT]
[INST]{user}[/INST]
```

对于在线 API 后端，system/user 通过 API 原生字段传递，不经过此函数。

### 1.5 共用配置

以下字段位于 [`llm_config.json`](../llm_config.json) 顶部，配置 LLM 后端连接，在切分和翻译流水线之间共用：

| 字段 | 类型 | 默认值 | 说明 |
| ---- | ---- | ------ | ----------- |
| `openai_api_key` | 字符串 | `""` | OpenAI 兼容后端的 API 密钥（deepseek、openai、qwen、gemini）。可在 `.env` 中通过 `OPENAI_API_KEY` 设置。 |
| `anthropic_api_key` | 字符串 | `""` | Anthropic 后端的 API 密钥。可在 `.env` 中通过 `ANTHROPIC_API_KEY` 设置。 |
| `api_base_url` | 字符串 | `""` | 自定义 API 基础地址。为空时使用各后端的官方默认地址。也可在 `.env` 中通过 `API_BASE_URL` 设置。 |

### 1.6 ``llm_config.json`` 配置参考

[``llm_config.json``](../llm_config.json) 将所有 LLM 后端和本地模型定义集中在一个文件中，由 [``tools/llm_call.py``](../tools/llm_call.py) 启动时加载。共享的 API 凭证字段（`openai_api_key`、`anthropic_api_key`、`api_base_url`）位于文件顶部——见 [1.5 共用配置](#15-共用配置)。编辑此文件即可添加或更改后端和模型，无需修改源代码或重新打包。

**``backends``**——在线 API 后端：

| 键 | ``base_url`` | ``default_model`` |
|---|-------------|-------------------|
| ``deepseek`` | ``https://api.deepseek.com`` | ``deepseek-flash`` |
| ``openai`` | ``https://api.openai.com/v1`` | ``gpt-6.1-terra`` |
| ``qwen`` | ``https://dashscope-intl.aliyuncs.com/compatible-mode/v1`` | ``qwen3.8-max`` |
| ``gemini`` | ``https://generativelanguage.googleapis.com/v1beta/openai`` | ``gemini-3.8-flash`` |
| ``anthropic`` | ``https://api.anthropic.com`` | ``claude-opus-5-5`` |

如需添加新后端，在 ``backends`` 下添加一个键，包含 ``base_url`` 和 ``default_model`` 即可。该后端名称随即可以在所有 ``-seg_backend`` / ``-transl_backend`` 参数中使用。

**``local_models``**——本地 GGUF 模型（通过 llama-server 启动）：

| 键 | ``gguf`` | ``layers`` | ``template`` | ``reasoning`` |
|---|---------|----------|------------|--------------|
| ``phi-4`` | ``phi-4-Q4_K_M.gguf`` | 40 | ``phi`` | ``false`` |
| ``qwen3.5-9b`` | ``Qwen3.5-9B-Q8_0.gguf`` | 32 | ``qwen`` | ``true`` |
| ``ministral-3-8b`` | ``Ministral-3-8B-Instruct-2512-Q8_0.gguf`` | 34 | ``ministral`` | ``false`` |
| ``ministral-3-14b-instruct`` | ``Ministral-3-14B-Instruct-2512-Q5_K_M.gguf`` | 40 | ``ministral`` | ``false`` |

| 字段 | 说明 |
|-----|------|
| ``gguf`` | GGUF 文件名，在项目根目录的 ``models/`` 目录下查找。 |
| ``layers`` | 模型的 transformer 总层数——GPU 层数自动检测使用（见 [1.2.3 GPU 层数自动检测](#123-gpu-层数自动检测auto_gpu_layers)）。 |
| ``template`` | 聊天模板家族名，映射到 ``tools/llm_call.py`` 中的提示词格式化器（见 [1.4 提示词模板格式化](#14-提示词模板格式化)）。支持的值：``phi``、``qwen``、``ministral``。 |
| ``reasoning`` | 此模型是否为推理/思考模型。对**本地**后端，它把抑制指令注入系统提示词。在线后端忽略该字段：抑制方式由后端类型决定（DeepSeek 发送 ``thinking: {"type": "disabled"}``，Anthropic 始终如此），因此把 reasoning 模型挂在 OpenAI/Qwen/Gemini 后端上不会得到任何抑制。 |

要添加新的本地模型：将 GGUF 文件放入 ``models/`` 目录，然后在 ``local_models`` 下添加条目，填入正确的层数和合适的聊天模板。

---

## 二、转录流水线

### 2.1 整体流程

```
输入音频/视频
  │
  ├─ FFmpeg 音频解码（[check_ffmpeg()](../tools/env_check.py)）
  ├─ YAMNet 音乐扫描（[YamNetScan()](../tools/music_detect.py)）
  ├─ 人声门控增益（[enhance_speech()](../tools/audio_enhance.py)）
  ├─ VAD 漏区补窗（YAMNet 语音证据减去已解码窗口，见 [2.3.1 VAD 漏区补窗]）
  ├─ WhisperX 批量转录（faster-whisper-large-v3 + Silero VAD，
  │    基于间隔与音乐感知的切块合并，[vad_patch.py](../tools/vad_patch.py)）
  ├─ 岛式领段恢复（[resolve_retry_segments()](../tools/extract.py)）
  ├─ 语音证据幻觉过滤（[filter_hallucinations()](../tools/music_detect.py)，阈值由主解码自适应）
  ├─ Wav2Vec2 音素级强制对齐（先把数字口语化）
  ├─ 接缝重对齐（[_repair_seam_alignment()](../scripts/transcribe.py)）+ 段间重复词去除（[_dedup_cross_segment_words()](../scripts/transcribe.py)）
  ├─ 词去重（[dedup_overlap_words()](../tools/extract.py) + [dedup_seam_words()](../tools/extract.py) + [dedup_recovery_words()](../tools/extract.py)）
  ├─ 时间戳后处理（[fix_word_timestamps()](../tools/extract.py)）
  ├─ LLM 切分（10 阶段，参见 [segmentation_pipeline_CN.md](segmentation_pipeline_CN.md)）
  └─ 导出 SRT + TXT
```

### 2.2 音频解码与 YAMNet 音乐扫描

[`transcribe_file()`](../scripts/transcribe.py) 中的解码与扫描部分 — 将视频转换为波形，执行一次 YAMNet 扫描，并把音乐布局喂给合并补丁：

```python
audio = load_audio(str(video_path))
scan = YamNetScan(audio)
music_regions = scan.music_regions()

set_min_gap(min_gap)
set_music_regions(music_regions)
set_speech_scan(scan)
set_recover_options(recover)
```

`load_audio()` 通过 FFmpeg 将输入解码为 16 kHz 单声道浮点波形。[`YamNetScan`](../tools/music_detect.py) 随后对它执行一次 YAMNet 扫描——AudioSet 521 类 YAMNet 分类器，在 CPU 上以 0.48 s 跳长 / 0.96 s 窗口运行——并提供三个输出：

- **`music_regions()`** — 高置信度*音乐*区间（`[(start, end)]`）：音乐类得分 > 0.30 且无竞争语音类得分 > 0.40 的帧，聚合为至少 2 帧（0.96 s）的连续段，内部最多 2 帧（0.96 s）的间隙被填充。这些区间强化切块边界（第一层，见 [2.3 VAD 切块合并（基于间隔与音乐感知）](#23-vad-切块合并基于间隔与音乐感知)）。
- **`speech_peak(start, end)`** — 区间内 YAMNet 语音类得分的峰值（0..1）。真实语音帧约 0.45–1.0；纯音乐/静音约 0.02–0.15。这是第二层幻觉过滤（见 [2.6 语音证据幻觉过滤（第二层）](#26-语音证据幻觉过滤第二层)）的判别依据。
- **`frame_scores()`** — 上述两个方法背后的原始 `(hop_seconds, speech_scores, music_scores)` 数组。人声门控增益与 VAD 漏区补窗复用同一次扫描，无需再跑一遍 YAMNet。

YAMNet 以**单体模型** `yamnet.onnx`（raw-waveform 输入）运行，由 `onnxruntime` 在 CPU 上执行。`download_models.py` 将它安装到 `models/yamnet/`；打包版 exe 将同一文件放在 `_internal/models/yamnet/`。

`set_min_gap()`、`set_music_regions()`、`set_speech_scan()` 和 `set_recover_options()` 在转录前配置合并补丁（见 [2.3 VAD 切块合并（基于间隔与音乐感知）](#23-vad-切块合并基于间隔与音乐感知)），使解码窗口组装时就已知道音乐布局、语音扫描数据和补窗选项。

### 2.2.1 人声门控增益

Whisper 的 log-mel 前端不做按文件的响度归一化，因此电平偏低的语音会以远低于训练分布的幅度进入网络。对带音乐的视频做整段峰值/RMS 归一化是错误的方向：峰值由音乐决定，增益全花在音乐上，而把整体推到满刻度还会削波。

[`enhance_speech()`](../tools/audio_enhance.py) 因此**只放大语音**：

| 步骤 | 行为 |
|------|------|
| 语音门 | Silero VAD 区间 ∪ YAMNet 语音帧（得分 ≥ 0.15）；VAD 区间先向外扩张 0.25 s，合并后的掩码再 dilate 0.25 s（VAD 边缘约 0.5 s，仅 YAMNet 帧为 0.25 s），再减去收缩 0.35 s 的纯音乐区域 |
| 增益 | 语音电平按 **30 s 分块**估计（只用有声帧），目标 `-20 dBFS`，上限 `+12 dB`；块间增益用 3 s 平滑，因此前后音量漂移的素材能被拉平且不产生泵动 |
| 纯音乐帧 | 增益恒为 1.0——除了增益恢复处的约 50 ms 交叉淡化外逐样本不变；内缩的 0.35 s 保护带只有在 YAMNet 仍听到语音时才解除音乐门。若平滑后仍有峰值超过 1.0，整段波形（含音乐）会等比衰减 |
| 峰值守卫 | 逐帧上限（`PEAK_CEIL = 0.95`），并在平滑之后按**局部峰值最大值**再施加一次，避免淡入到相邻的响帧时削波 |
| 边缘 | 增益曲线在线性域平滑，掩码边界处 50 ms 淡入淡出 |

CLI 对每次转录都会运行该增益；编程调用方仍可用 `transcribe_file(enhance=False)` 关闭。所有调参值（`TARGET_DBFS`、`MAX_BOOST_DB`、`BLOCK_S`、`SMOOTH_S`）都是代码常量，不是 CLI 选项——与 VAD、置信度阈值遵循同一策略。

**边界**：时域增益无法把叠在音乐上的语音分离出来——重叠区内两者被一起放大，SNR 不变。重叠区是安全的（有峰值守卫），但对识别是中性的。若平滑后的增益仍使峰值超过 1.0，整段波形会等比衰减（`stats["trimmed"]`，日志 `| global trim applied`），而不是削波。

YAMNet 仍在**原始电平**上运行（它期望标称的 `[-1, 1]` 波形），增益由这次扫描推导。增强后的数组既交给 Whisper 解码，也交给 `whisperx.align()`——若把文件路径传给 `align()`，它会重新读到未增强的音频。语音本就在目标电平上的文件不会被改动，运行时会打印 `[ENH] skipped (speech already at target)`。

### 2.3 VAD 切块合并（基于间隔与音乐感知）

whisperx 自带的 `Vad.merge_chunks` 会*按长度贪婪*合并 VAD 子段——只有累计跨度超过 `chunk_size`（30 s）时才切块。在有音乐穿插的视频上，一段较长的音乐会与周围的语音被一起打包成一个约 28 s 的块，导致词时间戳塌缩到块起点并产生音乐幻觉词。[`tools/vad_patch.py`](../tools/vad_patch.py) 用同样基于数据驱动边界切分的版本替换 `merge_chunks`：

| 切分条件 | 含义 |
|----------|------|
| **间隔 > H**（自适应高切线） | `H = max(min_gap, 1.5 × 全部子段间间隔的中位数)`。中位数对 20–30 s 级音乐间隔稳健，因此 H 落在每个视频间隔分布的*尾部*而非密集核心——切线跟随视频自身的停顿节奏，消除了固定阈值的刀锋效应（`min_gap` 变化 ±1 s 不再翻转十几个切分点）。 |
| **相邻极短子段** | 间隔在 `(min_gap, H]` 且相邻子段很短时仍切分：把短小孤立句并进更长的窗口会导致 whisper 丢弃它（短句是过长窗口中最先被丢弃的内容）。该保护只*保留*切分，绝不增加合并。 |
| **间隔内有音乐边界** | YAMNet 音乐区严格落在 > 0.8 s 的间隔内 → 真实内容边界。0.8 s 下限防御 YAMNet 0.48 s 跳长把边界放进 ~0 间隔的句中。 |
| **音乐位于块内部** | 较大的音乐区（≥ 2 s）严格位于已累积块*内部*，且下一个子段跨过其终点 → 在音乐*终点*切块，让音乐后的语音开启新窗口。否则 wav2vec2 强制对齐会把音乐后的词压缩回音乐之前。当音乐前跨度已超过 cap 时跳过；当自然间隔已隔开音乐时也不采用。 |

`chunk_size` 纯粹作为上限 cap——超过 whisper 的 30 s mel 窗口会令 whisperx 崩溃。补丁在导入时安装（在 `model.transcribe()` 之前 `import tools.vad_patch`）；由于 Silero 与 Pyannote 两个子类都委托给 `Vad.merge_chunks`，一个补丁同时覆盖两条 VAD 路径。

该合并的两点副作用对词去重（见 [2.8 词去重](#28-词去重)）至关重要：

- **重叠窗口**：在 cap 强制的句中切分处，whisper 的窗口会丢弃块的*尾部*词（约 1–2 s）。下一个窗口以 `_OVERLAP = 2.0` s 回退重叠进该尾部，让 whisper 在其（可靠的）窗口起点重新解码被丢弃的词。重叠区间被记录（`get_overlap_regions()`），由 `dedup_overlap_words()` 消费。自然边界切分无需重叠——那里的尾部是静音。
- **重试双窗口**：从音乐之上/之后的短语音岛起始的窗口会截掉岛的领段词（Silero VAD 滞后于被音乐遮蔽的起点）。对这类候选，合并还会额外发出一个早 `_RETRY_LEAD = 1.2` s 开始的*扩展*双窗口，让被遮蔽的音频进入解码。只有满足以下条件才会生成双窗口：窗口恰好起于其首个子段（±0.01 s）、前一个窗口结束早于 `_RETRY_GAP_MIN = 1.0` s 以上、起点位于音乐内或音乐结束后 `_RETRY_MUSIC_AFTER = 1.0` s 内，且扩展后跨度不超过 `_RETRY_MAX_WIN = 29.8` s。窗口对由 `get_retry_windows()` 记录，并在下游解析（见 [2.5 岛式领段恢复（retry-and-keep）](#25-岛式领段恢复retry-and-keep)）。

### 2.3.1 VAD 漏区补窗

Silero 精度高，但对压在音乐/音效下的对白召回较差：在音乐密集的片子里，相当一部分说出的词可能完全落在所有解码窗口之外。whisper 本身能把这些段落解对，所以这一层**不做任何增强**——只是把 whisper 从没听到过的音频补给它。

候选掩码来自两个独立检测器的分歧，两者本来就在跑：

| 信号 | 回答的问题 | 作用 |
|------|------------|------|
| Silero VAD | 哪些音频正在被解码？ | 覆盖区 = 合并后的窗口区间，前后各放宽 0.25 s |
| YAMNet 语音类 | 另一个模型在哪里听到语音？ | 候选帧，得分 ≥ 0.15 |

覆盖区之外的候选帧（0.48 s 网格）连续合并成 run，前后各扩 0.4 s，再按 padding 后的间隔 ≤ 1.2 s 合并（即原始间隔最多 2.0 s），单窗上限 10 s——whisperx 把一个窗口的边界直接赋给它唯一输出的 segment，窗口过长会把词时间戳摊开。短于 `_RECOVER_MIN_DUR = 0.48` 秒（一个 YAMNet 帧）的 run 会被丢弃；单帧 run 只有在峰值得分达到 `_RECOVER_SHORT_PEAK = 0.35` 时才成立。补窗总时长按片长的 30% 预算分配（按语音得分优先保留）；即使最高分的第一个窗口单独超过预算也会保留，因此纯音乐文件在实践中不会把解码时间翻倍。

补窗在 `merge_chunks` 内部追加，因此与 VAD 窗口走**同一批解码**；重试对的状态不受影响（`_RECOVERIES` 是独立列表）。验收复用第二层过滤：`avg_logprob` 的阈值只由**主解码**推导（补窗段位于音乐密集区，否则会把分位值拉低、放宽主路径）；`conf_hard` 始终生效，低于 `conf_sus` 的段只有在 YAMNet `speech_peak ≥ 0.35` 时才保留。与主窗口加边处重复的词由 `dedup_recovery_words()` 去掉。

`-recover_vad_gaps false` 关闭该层；候选门限与成本上限是代码常量（`_RECOVER_SPEECH_THR`、`_RECOVER_MAX_PCT`）。

### 2.4 WhisperX 转录

[`transcribe_file()`](../scripts/transcribe.py) 中的模型加载部分 — 调用 `whisperx.load_model()` 加载 faster-whisper-large-v3：

```python
model = whisperx.load_model(
    str(MODEL_PATH), device=device, compute_type=compute_type,
    asr_options={
        "beam_size": 5,           # 束搜索宽度
        "temperatures": [0.0],     # 确定性解码（无温度采样）
        "no_speech_threshold": 0.38,  # 静音段跳过阈值
        "compression_ratio_threshold": 2.4,  # 防止重复输出
        "condition_on_previous_text": False,  # 逐段独立解码
        "word_timestamps": False,  # 不使用 Whisper 内置词时间戳（改用 Wav2Vec2）
    },
    language="en",                # 固定英语
    vad_method="silero",          # 使用 Silero VAD 做语音活动检测
    vad_options={
        "vad_onset": 0.500,       # 语音起始敏感度
        "vad_offset": 0.363,      # 语音结束敏感度
    },
    download_root=str(BASE_DIR / "models"),
)
```

转录以批量方式运行（`batch_size=4`）；这些选项产生的 VAD 子段随后由打过补丁的、基于间隔与音乐感知的 `merge_chunks`（见 [2.3 VAD 切块合并（基于间隔与音乐感知）](#23-vad-切块合并基于间隔与音乐感知)）合并。

**设计思路：**

- **Silero VAD** 代替 Whisper 内置的 VAD。Silero 是一个轻量级（~35 MB）的 PyTorch 模型，在音频上滑动窗口检测语音活动。WhisperX 将 VAD 输出的有声片段切分成块，每个块独立送入 Whisper 解码，比直接处理整段音频更精确。
- **`word_timestamps=False`** Whisper 本身可以输出词级时间戳，但精度不足（通常偏差数百毫秒）。项目选择关掉内置时间戳，改用 Wav2Vec2 做专门的强制对齐以获得音素级精度。
- **`condition_on_previous_text=False`**：每个解码块独立处理，避免前面片段的错误向后传播。

### 2.5 岛式领段恢复（retry-and-keep）

主窗口与其扩展双窗口（见 [2.3 VAD 切块合并（基于间隔与音乐感知）](#23-vad-切块合并基于间隔与音乐感知)）都会由 whisper 解码；[`resolve_retry_segments()`](../tools/extract.py) 将每个窗口对解析为更好的解码：

```python
retry_pairs = get_retry_windows()
if retry_pairs:
    n_pre = len(result["segments"])
    result["segments"] = resolve_retry_segments(result["segments"], retry_pairs)
    print(f"[RETRY] island lead-in: {n_pre} -> {len(result['segments'])} segments")
```

whisperx 报告的每个解码段起止点与窗口边界完全一致，因此段按（四舍五入的）跨度匹配到窗口对。扩展解码**仅**在满足 `_retry_prefer_ext()` 时胜出：

* 其归一化 token 严格多于主解码，
* 主解码的每个 token 仍然按序出现（没有丢失——恢复块是*超集*），
* 恢复的领段块很短（`max_extra_words=10`）——是一段 1–2 s 的短语，而非幻觉的音乐歌词串，
* 置信度没有明显变差（`avg_logprob` 在主解码的 0.3 以内）。

归一化基于 token（`_retry_tokens()`）：小写、去标点、口语等价（"going to"→"gonna"、数字词→数字）与评测脚本一致——因此一个只是重加标点或重排同一批词的重新解码仍会被识别为相同内容。会*丢词*的死区领段无法通过子集检查而被丢弃，机制永远不会使基线回退。

### 2.6 语音证据幻觉过滤（第二层）

Whisper 偶尔会在音乐或静音之上发出听起来很自信但实为幻觉的段。[`filter_hallucinations()`](../tools/music_detect.py) 丢弃那些 `avg_logprob` 低到不可信的段，分两级：低于 `conf_hard` 无条件丢弃；介于 `conf_hard` 与 `conf_sus` 之间时，**仅当** YAMNet 在其跨度内检测不到并发语音才丢弃：

```python
result["segments"] = filter_hallucinations(
    result["segments"], scan,
    conf_hard=conf_hard, conf_sus=conf_sus,
    speech_evidence=speech_evidence,
)
```

两个阈值对段进行把关：

| 阈值 | 默认值（自适应） | 行为 |
|------|-----------------|------|
| `conf_hard` | `-0.60`（或 P2） | `avg_logprob` 低于此值 → 一律丢弃（明显垃圾）。 |
| `conf_sus` | `-0.35`（或 P15） | 低于此值 → **除非** YAMNet 对该段跨度的 `speech_peak` ≥ 0.35（压在音乐上的真实语音受保护），否则丢弃。 |

**自适应阈值（只降不升）：** 未显式传入阈值时，两者取固定值与本文件自身 `avg_logprob` 分布低分位（P2 / P15）的*最小值*。正常视频（中位数约 −0.07…−0.09，最小值 > −0.53；本机测试素材实测）不受影响；困难音频上固定阈值会把真实低置信度语音拖进可疑/丢弃区。阈值只会*更低*，从不抬高。

### 2.7 Wav2Vec2 音素级强制对齐

[`transcribe_file()`](../scripts/transcribe.py) 中的对齐部分：

```python
align_model, align_metadata = whisperx.load_align_model(
    language_code=result["language"], device=device,
)
aligned_segments = _align_with_numbers(
    result["segments"], align_model, align_metadata,
    audio_asr, device,          # ASR 实际解码的（增强后）波形，而非原始文件
    progress_cb=_inplace_progress("Aligning"),
)
n_seam = _repair_seam_alignment(
    aligned_segments, align_model, align_metadata, audio_asr, device)
n_boundary = _dedup_cross_segment_words(aligned_segments)
result = {"segments": aligned_segments}
```

**原理：**

Wav2Vec2（base 960h，~360 MB）是一个在 LibriSpeech 960h 上预训练的自监督语音模型。WhisperX 的 `align()` 函数的工作方式：

1. 将每个 Whisper 输出的文本段分解为音素序列
2. 用 Wav2Vec2 在对应的音频片段上生成音素级的概率矩阵
3. 使用**维特比（Viterbi）解码**找到最可能的音素边界
4. 将音素边界映射为词边界（词由连续音素组成）

这样得到的词时间戳精确到音素级别（~10-30ms 精度），远超 Whisper 原生输出。

> **NLTK 的作用**：在对齐之前，WhisperX 使用 NLTK 的 `punkt` tokenizer 将每个 ASR 输出段拆分为单独的句子，然后对每个句子整体做音素级对齐。句子级对齐比逐词对齐提供更多音素上下文，从而提高边界精度。

**对齐前先把数字口语化。** Wav2Vec2 的 CTC 字典没有数字字符，WhisperX 会把未知字符映射为 *wildcard* 发射列（由每帧最大非空白得分构造）。数字 token 因此几乎可以零成本地在任意位置发射：Viterbi 路径可能提前消费它并让句子提前结束，把数字之后的词压缩进数字之前的音频。Serum 2 实测：

- `… up to 256 frames in a wavetable.` 结束于 **25.55 s**，而 `frames in a wavetable` 实际说在 **26.3–28.0 s**；
- `We go up to 256.` 结束于 **64.13 s**，切掉了最后的 "six"（**约 64.2–64.8 s**）。

[`tools/number_align.py`](../tools/number_align.py) 在对齐调用前把数字 token 展开为读音（`256` → `two hundred and fifty six`），再把对齐后的词折回原 token（首词起点、末词终点、平均得分）。这样两段分别结束于 **28.07 s** 与 **64.79 s**。展开是保守的：只处理普通整数、小数、百分比、序数、年代与年份，其它（如 `MP3`、`20-30`）保持原样。由于一个原 token 可能对应多个口语词，[`fix_word_timestamps()`](../tools/extract.py) 会跳过含数字的词。

**对齐后的接缝重对齐。** 两个重叠解码窗口会把前一段的尾部拉伸到下一段起点之后（实测：`in C3.` 比 `the first slice…` 晚 1.7 秒结束）。[`_repair_seam_alignment()`](../scripts/transcribe.py) 会对「结束时间超过下一段起点 `min_overlap = 0.5` 秒以上」的段重新对齐（段本身短于 0.3 秒则跳过）。只有满足「词非空、起点单调、首词不早于段起点 −0.05 秒、末词不晚于下一段起点 +0.01 秒」时才接受新时间，否则保留原值。成功的修复会打印 `[ALIGN] re-aligned N seam-stretched segment(s)`。

### 2.8 词去重

重叠窗口、重试双窗口与 VAD 漏区补窗都会重新解码已解码过一次的音频（cap 切分块的尾部、保留的重试窗口的尾缘，或主窗口边缘的 padding 区），因此同一批口述词会以不同时间戳在词流中出现两次。三遍去重移除这些重复：重叠与接缝重复保留**较晚**的副本（来自重叠窗口可靠的起点）；补窗去重则始终保留**主解码**、丢弃补窗副本。第四遍（[2.8.5 跨段文本重叠去重](#285-跨段文本重叠去重)）则移除 Whisper 在相邻两段边界上重复的那部分词。真实的重复（包括单个窗口内的口吃重复）不会被动到。

#### 2.8.1 比较键：[`_dedup_key()`](../tools/extract.py)

```python
def _dedup_key(text):
    """Punctuation-stripped token used to compare two words for duplication."""
    return "".join(_WORD_RE.findall(unicodedata.normalize("NFKC", text).lower()))
```

单纯的转小写比较会保留标点，因此 `"spread."` 与 `"spread"`——同一个口述词、其中一个带尾标点——永远匹配不上，重复得以存续。去掉标点使比较与 retry 的 `_retry_tokens` 对齐；撇号被保留，因此 `it's` / `its` 仍然不同。

#### 2.8.2 重叠窗口去重：[`dedup_overlap_words()`](../tools/extract.py)

只在记录的（来自 `get_overlap_regions()`）重叠区间 ± 0.35 s 内运行，两两比较起始时间在容差内的词。当区内两个词具有相同的去标点键时，**较早**的副本（窗口 1 尾部）被丢弃。

**窗口起点幻觉填充：** 重叠重新解码可能从*词中*开始；whisper 随后会在窗口起点填充一段短小的臆造短语（"and you"），它不重复任何真实内容。区内词在解码窗口边界处分为 win1 尾 / win2 头——win2 回退重叠进 win1，因此它的首词起点比 win1 末词更*早*：在原本单调的流中形成一次时间回跳（`seg_idx` 是 whisper 的文本段索引而非窗口索引，无法标记该边界）。block2 领先的、直到其第一个能匹配 block1 词（**锚点**）之前的未匹配词，就是这段填充——它们被丢弃。锚点本身就是守卫：只有当一个 block2 词匹配上 block1 词（win1 尾部在 cap 切分中存活下来）时才丢弃任何词，因此 win1 丢尾、win2 的词是真实恢复的区间不会被触碰。

#### 2.8.3 窗口接缝去重：[`dedup_seam_words()`](../tools/extract.py)

重试双窗口的尾缘是一个背靠背的窗口接缝：保留的重试窗口恰好在下个窗口起点处结束，因此它的末词在该边缘被截断，而下个窗口在可靠的起点*完整*解码同一个词。跨此类接缝重复的词被丢弃。

`seg_idx` 本身无法区分窗口接缝与窗口内句子边界（单个窗口可包含多个文本段，按句子边界切分——真实的 "forgot about it." | "It was like…" 断点不是接缝，必须保留）。因此该遍**限定在已知接缝时间**：只检查边界落在重试窗口对尾端时间（每个 `(ms, me, xs, xe)` 对的 `me`）0.5 s 以内的 `seg_idx` 变化。在匹配的接缝处，当两词的去标点文本一致时，较早（边缘截断）的副本被丢弃：

```python
seam_times = {me for (_ms, me, _xs, _xe) in get_retry_windows()}
if raw_words and seam_times:
    n_pre = len(raw_words)
    raw_words = dedup_seam_words(raw_words, seam_times)
```

#### 2.8.4 补窗去重：[`dedup_recovery_words()`](../tools/extract.py)

VAD 漏区补窗在两侧各 padding 0.4 s，因此补窗里的词可能与主窗口的尾部或头部重复。该遍接收补窗段落的 `seg_idx` 集合（在幻觉过滤之后重新计算，因为丢弃段会使索引位移），当补窗词与某个主解码词的去标点键相同、且起始时间相差不超过 0.6 s 时丢弃该补窗词。主解码词永不被丢弃，补窗词之间也不互相比较，因此补窗内部的真实重复会保留。

```python
if raw_words and recovery_idx:
    raw_words = dedup_recovery_words(raw_words, recovery_idx)
```

#### 2.8.5 跨段文本重叠去重

Whisper 相邻的 ASR 段在文本上会重叠：第 N 段的文本末尾就是第 N+1 段的开头。对齐会把两份都映射到真实音频上，于是变成两条首尾相接、内容相同的字幕（旧版本之所以没有重复，是因为它被拉伸的对齐放不下这些词、直接丢掉了；若保留就会出现 20 条以上的重复 cue）。

[`_dedup_cross_segment_words()`](../scripts/transcribe.py) 在接缝重对齐之后运行，在满足以下条件时把这段重复从**较早**的那一段里删掉：

- 公共片段至少 3 个 token（`I think` 这类 1–2 词重叠保持不动）；
- 两段间隔不超过 0.5 秒（真实停顿之后又重复一遍的短语保留）。

较晚的副本始终保留，所以词不会丢失——它们只是出现在下一条字幕里，与旧版本的行为一致。运行时会打印 `[ALIGN] dropped N word(s) duplicated at segment boundaries`。

### 2.9 时间戳后处理：[`fix_word_timestamps()`](../tools/extract.py)

Wav2Vec2 强制对齐有一个常见问题：如果一个词后面跟着较长的停顿或呼吸，对齐算法有时会把停顿也计入该词的持续时间，导致词时间戳膨胀。

**算法（三遍扫描，分布在两个函数中）：**

```
第一遍 — 裁剪异常长词：
  对每个词 i：
    - 取前后各 10 个词作为局部窗口
    - 计算窗口内词持续时间的局部中位数（local_median）
    - 阈值 = max(local_median × 5, 1.0s)
    - 若当前词持续时间 > 阈值：
        将结束时间裁剪为 max(local_median × 3, 0.5s)
        且不超过下一个词的开始时间
    （含数字的词跳过："256" 是一个 token 但对应多个口语词，
      其正常时长本来就远高于中位数）

第二遍 — 解决重叠与解码窗口接缝倒序：
  若词 i 的开始时间晚于词 i+1（倒序 ≤ 0.5s）：
      把词 i 整体前移，收在词 i+1 的开始处
  否则若倒序 > 0.5s：
      保留其开始时间，给一个 MIN_WORD_DUR 的最小时长，并记录告警
  否则若词 i 的结束时间 > 词 i+1 的开始时间：
      词 i 的结束时间 = 词 i+1 的开始时间（但绝不早于自身开始时间）

第三遍 — 合法性下限：
  任何 end <= start 的词，end = start + MIN_WORD_DUR（40ms）
```

第二、三遍（以及 `n < 3` 的特殊情况）由 `sanitize_word_timings()` 实现，`fix_word_timestamps()` 会调用它；`segment_words()` 也会对缓存词再跑一次，因此旧版本写下的缓存无需重新转录即可修复。

第二遍原先无条件执行 `end = next.start`。当两个解码窗口在接缝处重叠（recovery/retry 窗口覆盖 primary 窗口）时，下一个词可能**开始得更早**，这个 clamp 就会产生负时长——而 Premiere 遇到 `00:24:36,758 --> 00:24:36,738` 会中断导入，后续字幕全部丢失。同样的保证在段级（`_finalize_segments()`）和 SRT 写出层（`_cue_times()`）各做一次，非法 cue 无法进入文件。

这样做的好处：
- 使用**局部中位数**而非全局固定阈值，适应语速变化（快语速时窗口窄，慢语速时窗口宽）
- 5 倍局部中位数的阈值保证了正常语速变化不会被误裁
- 第二/三遍保证每个词的时长合法；大倒序（> 0.5 秒）只保留起点并补最小时长，因此词级时间轴在该处并不严格单调。严格单调性由段级 `_finalize_segments()` 与 SRT 写出层保证

### 2.10 切分

时间戳后处理完成后，单词列表需要经过基于 LLM 的切分，将单词整理为字幕段。每个段携带全局词索引区间（`ws`/`we`），各阶段沿用该区间，只有区间缺失时才由 `_locate_words()` 按时间戳兜底（词时间在解码窗口接缝处并不单调）。`_check_partition()` 在区间未恰好覆盖词表时只打印日志、不中断，且它在近似重复去重**之前**执行，因此最终 SRT 是词表的子序列。`_finalize_segments()` 按顺序执行：合法性（`end <= start` → 0.04 秒）、0.2 秒显示下限、去重叠，以及对仍超过 `max_words`/`max_chars`/`max_dur` 的段**只计数**（切分由阶段 10 负责）。完整的切分算法、保护机制和参数详情请参见 [segmentation_pipeline_CN.md](segmentation_pipeline_CN.md)。

用法参数（`-seg_backend`、`-seg_model`、`-gpu_layers`）已在 README 中说明。

### 2.11 词级数据缓存

[`save_words_cache()` / `load_words_cache()` / `load_words_cache_meta()`](../tools/cache.py)：

```python
def save_words_cache(all_words, cache_path, meta=None):
    payload = all_words if meta is None else {"meta": meta, "words": all_words}
    with open(cache_path, 'w', encoding='utf-8') as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
```

ASR + 对齐的输出对同一音频文件**且同一套增强/补窗/对齐参数**是确定性的，因此通过缓存可以避免重复计算。`meta` 块记录三个带版本的签名——`enhance{v, enabled}`、`recover{v, enabled}`、`align{v, numbers}`——以及一个**词表指纹**。指纹是对所有影响词表的模块与函数（`tools/audio_enhance.py`、`tools/extract.py`、`tools/vad_patch.py`、`tools/music_detect.py`、`tools/number_align.py`，以及 `scripts/transcribe.py` 中的 `_align_with_numbers` / `_repair_seam_alignment` / `_dedup_cross_segment_words`）的 AST 与所有影响词表的参数（`min_gap`、`conf_hard`、`conf_sus`、`speech_evidence`、`enhance`、`recover`、ASR 模型及其参数）计算的 SHA-256；存储时只取摘要的**前 32 位十六进制（128 bit）**。注释与 docstring 被排除，因此改文档不会使缓存失效。指纹或任一签名不一致时忽略缓存并重新转录，而不是静默复用旧构建产出的词表；没有该字段的旧缓存会强制重建一次。旧格式缓存（纯词列表、无 `meta`）同样按失效处理。`-no_cache` 参数控制是否跳过缓存：
- 首次运行：提取的词数据保存到 `cache/<stem>_words.json`
- 再次运行（缓存命中）：跳过 ASR 和对齐，直接加载缓存进入 LLM 切分

这样在调试切分参数时无需重复运行 ASR，每次可节省数分钟。

### 2.12 导出

[`export_srt()` / `export_txt()`](../tools/export.py) 和 [`format_srt_time()`](../tools/format.py)：

- **`export_srt()`**：遍历 segments 列表，用 `format_srt_time()` 将浮点秒数转换为 `HH:MM:SS,mmm` 格式；任何 `end <= start` 的 cue 会被补到 `MIN_CUE_DUR`（40 毫秒），保证 Premiere 不会拒绝导入
- **`export_txt()`**：`pure_text=False` 时输出完整 SRT 格式（含时间码），`pure_text=True` 时仅输出每段文本
- **`format_srt_time()`**：先把总时间四舍五入到整毫秒，因此 `1.9999 s` 输出 `00:00:02,000`，而不是非法的 `00:00:01,1000`
- 两个写入函数都使用 `utf-8-sig`（带 BOM 的 UTF-8），便于 Windows 播放器识别编码
- **`audit_srt()`**（[tools/audit.py](../tools/audit.py)）在每次导出后运行并打印一行 `[AUDIT]` 摘要（另有每个告警一行 `[AUDIT] WARN`；审计本身出错时打印 `[AUDIT] skipped (...)`）：非法 cue、重叠、<40ms/<100ms、>9s、内部静音 >2s、连词片段、近似重复、以及与词缓存的 token 覆盖率；也可独立运行（`python -m tools.audit file.srt --words cache/..._words.json`）。

---

## 三、翻译流水线

### 3.1 翻译配置

[`translate_config.json`](../translate_config.json) 中控制翻译行为的字段：

| 字段 | 类型 | 默认值 | 说明 |
| ---- | ---- | ------ | ----------- |
| `source_lang` | 字符串 | `"English"` | 源语言名称（目前只支持英语；用于 LLM 提示词）。优先级比 CLI 参数 `-src_lang` 低。 |
| `target_lang` | 字符串 | `"Chinese"` | 目标语言名称（用于 LLM 提示词）。优先级比 CLI 参数 `-tgt_lang` 低。 |
| `target_lang_code` | 字符串 | `"CN"` | 目标语言代码（用于输出文件名后缀，如 `_CN.srt`）。优先级比 CLI 参数 `-tgt_lang_code` 低。 |
| `add_punctuation` | 布尔 | `false` | 是否在翻译结果中添加句末标点。`false` 时后处理仅剥离每行末尾的句末标点（`。？！.!?`）——逗号、冒号、省略号及句中标点均保留。 |
| `allow_flexible_word_order` | 布尔 | `false` | 是否允许 LLM 跨行调整语序。**仅 `flexible` 模式下生效**，`accurate` 模式下不传递此参数（禁用跨行重排，但仍允许合并相邻短行）。强烈建议 **仅在使用在线 API 后端时启用**——使用本地模型时可能导致行号错位。 |
| `allow_simplify_wording` | 布尔 | `false` | 是否允许 LLM 精简口语化表达。**仅 `flexible` 模式下生效**，`accurate` 模式下不传递此参数。强烈建议 **仅在使用在线 API 后端时启用**——本地模型难以可靠遵循该指令，效果不佳。 |
| `number_mode` | 字符串 | `"auto"` | 数字格式控制。可选值：`"auto"`（不做额外处理）、`"src_lang"`（强制保留原文数字格式）、`"digits"`（所有数字使用阿拉伯数字）、`"tgt_lang"`（数字转换为目标语言本地格式）。所有模式下均可用，本地模型也能生效，但受限于性能不一定会完全遵循。当源语言为英语且 `number_mode` 为 `"digits"` 或 `"tgt_lang"` 时，后处理还会将独立的英文数字词（0–20）改写为目标格式（如 `"Episode twenty"` → `"Episode 20"`），即使 LLM 漏翻数字（最常见于紧跟在被原样保留的术语之后）也能保证全片一致。 |
| `space_between_cjk_and_latin` | 布尔 / 字符串 | `"auto"` | CJK-拉丁字符间距控制。`true`：插入空格；`false`：删除空格（覆盖 LLM 间距习惯）；`"auto"`：保留 LLM 原始输出。仅影响输出排版。 |
| `glossary` | 数组 | `[]` | 术语表——这些词在翻译中**不得**被翻译，需保留原文。所有模式下均可用，本地模型也能生效，但受限于性能不一定会完全遵循。 |
| `custom_system_prompt` | 字符串或 null | `null` | 自定义系统提示词覆盖。非空时将完全替代自动构建的系统提示词。 |
| `cache_prompt` | 布尔 | `false` | 是否启用 LLM KV-cache 复用。仅本地 llama-server 后端支持——API 后端会忽略该参数。本地模型长任务中可能导致指令衰减，建议保持 `false`。所有模式下均可用。 |
| `overflow_fix` | 布尔 | `true` | 启用溢出修复。当 LLM 声明的合并范围越过当前翻译窗口（`m_n >= actual_tr`）时，按 `detect_threshold` 判定受影响行对；真实重叠的整段行会逐行重译。在 drift **之前**运行。 |
| `drift_fix` | 布尔 | `false` | 启用内容漂移修复。当相邻两行译文的相似度与原文相似度之差超过 `detect_threshold` 时，被标记的行逐行重译。在 overflow 修复**之后**运行。 |
| `detect_threshold` | 数字 | `0.15` | **溢出和漂移共用**的相似度差值阈值。始终为数字——启用/禁用由 `overflow_fix` / `drift_fix` 控制，不再通过该值控制。当被标记行对的「译文相似度 − 原文相似度」超过此值时，判定为内容真实重叠并触发单行重译。数值越小越敏感。 |
| `max_merge_chars` | 数字或 null | `null` | 合并翻译输出的最大字符数。当 LLM 将相邻行合并为 `[N-M]` 且合并后的译文超过此限制时，该合并被拒绝，各行通过 **三级回退策略**（先按时间比例切分，再用 accurate 模式的 2 行组合并重译，最后逐句重译）重新翻译。`null` 表示不限制。适用于所有输入类型。字符计数使用 Python ``len()``——CJK 字符按 1 个字符计算，与 ASCII 相同。 |
| `max_merge_gap_seconds` | 数字或 null | `null` | 合并字幕组的最大时间间隔（秒）。时间间隔计算方式为 **合并字幕相邻行之间的最大间隔**（而非总时间跨度），因此背靠背字幕不会误触发。当合并组的最大间隔超过此限制时，合并被拒绝，各行通过三级回退策略重新翻译。`null` 表示不限制。仅适用于带时间码的输入，纯文本输入不受影响。 |
| `merge_fix_preset` | 字符串 | `"strict"` | **第一级时间比例切分**的宽松程度预置（见 [3.6 合并约束强制执行](#36-合并约束强制执行)）。`"strict"`：历史行为——标点搜索窗口为合并文本长度的 ±15%（受 `search_ratio` 限制，`max_deviation` 不生效）；`"lenient"`：搜索窗口放宽到 ±30%、由 `max_deviation` 兜底为 ±25%——更多超长/超间隙的合并可直接在第一级切分成功，减少落入第二级、第三级被 LLM 重新翻译的行数（零 API 成本）。未知值回退 `"strict"`。仅当 `max_merge_chars` 或 `max_merge_gap_seconds` 至少一个被设置时才有意义——两者均为 `null` 时无合并违规，本预置不生效。 |

> **注意：** 启用 `overflow_fix`、`drift_fix`、`max_merge_chars` 或 `max_merge_gap_seconds` 会让管线请求 LLM 重新翻译已翻译过的文本，存在导致局部翻译质量下降的风险。

API 凭证字段（`openai_api_key`、`anthropic_api_key`、`api_base_url`）见 [1.5 共用配置](#15-共用配置)。

模型与后端配置存储在外部 [``llm_config.json``](../llm_config.json) 文件中——详见 [1.6 ``llm_config.json`` 配置参考](#16-llm_configjson-配置参考)。

### 3.2 输入解析

[`parse_srt()` / `rebuild_srt()`](../scripts/translate.py)

**解析** `parse_srt()`：逐行扫描，匹配序号 → 时间行（`HH:MM:SS,mmm --> HH:MM:SS,mmm`）→ 文本块，构建 `{start, end, text}` 字典列表。

### 3.3 滑动窗口翻译引擎

[`translate()`](../scripts/translate.py) → [`_translate_impl()`](../scripts/translate.py) 为避免上下文过长，采用滑动窗口处理源文本。翻译区域使用 `tr_size` 行，前后的上下文行作为只读参考传入。

#### 3.3.1 翻译模式

[`translate()`](../scripts/translate.py) 支持两种滑动窗口模式，通过 `-mode` CLI 参数控制：

| 参数 | `accurate`（默认） | `flexible` |
| ------ | ------------------- | ---------- |
| `tr_size`（翻译窗口） | 2 行 | 4 行 |
| `ctx_size`（上下文窗口） | 4 行 | 8 行 |
| `first_step`（首次步进） | 1 行 | 2 行 |
| `later_step`（后续步进） | 2 行 | 4 行 |
| `show_timecodes`（显示时间码） | 否 | 是 |

- **`accurate`** — 较小的窗口实现严格的逐行翻译，时间轴错位风险最低。**推荐本地 Phi-4 模型使用**——本地模型推理速度较慢，小窗口可保持稳定的延迟和较低的资源占用。
- **`flexible`** — 较大的窗口配合时间码上下文，让 LLM 有更多空间产生自然措辞，包括跨行语序调整。**更适合在线 API 后端**——高速 API 可充分利用大窗口的上下文优势。

#### 3.3.2 系统提示词构建

根据配置动态组装系统提示词，由多个可选的指令块组成：

```
"Translate each line of {src_lang} text below to {tgt_lang}."
+ "CRITICAL — Output language: every [N] line must be written entirely in {tgt_lang}."
+ [add_punctuation? "添加适当标点"]
+ [flexible_word_order? "允许跨行调整语序" / "每行独立翻译"]
+ [simplify_wording? "精简口语化表达"]
+ [glossary? "不得翻译以下术语：term1, term2"]
+ [number_mode? "数字格式规则"]
+ [max_merge_chars? "合并长度限制：最多 N 个字符"]
+ [max_merge_gap_seconds? "合并时间间隔限制：最多 N 秒"]
+ 输出格式要求：输出行以 `[N]` 格式编号，如 `[1] Translation of source line 1.`
```

#### 3.3.3 窗口用户提示词构建

```python
def _build_window_user_prompt(ctx_lines, tr_start_idx, tr_end_idx, show_timecodes=False):
```

上下文行以 `(BEFORE)` / `(AFTER)` 标记为只读参考。翻译区域的行从 **1** 开始编号（`1`、`2` 等），提示 LLM 以 `[1]`、`[2]` 格式输出。

模型特定模板包裹（Phi-4 / Qwen / Ministral）由 LLM 调用层本身处理——见 [1.4 提示词模板格式化](#14-提示词模板格式化)。

#### 3.3.4 LLM 调用

每个滑动窗口通过 `llm_call.chat()` 发起一次 LLM 调用：

```python
response = llm_call.chat(system, user,
                          max_tokens=get_min_tokens(
                              getattr(llm_call, 'model', ''),
                              len(user)),
                          temperature=0.1, cache_prompt=CACHE_PROMPT)
if response:
    response = strip_reasoning(response)
```

**参数说明：**

- **`temperature=0.1`** — 低温度使翻译输出更稳定、更一致。切分引擎使用 `temperature=0`（完全确定性），而翻译引擎使用 `temperature=0.1`——刻意保持低值以防止自由发挥导致行号偏移。
- **`max_tokens=get_min_tokens(model, len(user))`** — 动态预测长度。`get_min_tokens()` 返回 `max(512 if reasoning_model else 200, int(len(user) * 1.5))`；本地后端随后会按 `context_size` 截断 `n_predict`（提示过长时直接返回 `None`），因此实际上限可能更低。
- **`cache_prompt=CACHE_PROMPT`** — 是否启用 LLM KV-cache 复用（由 `translate_config.json` 的 `cache_prompt` 字段控制）。仅本地 llama-server 后端支持，API 后端忽略该参数。本地模型长任务中缓存复用可能导致指令衰减，建议保持 `false`。
- **`strip_reasoning(response)`** — 剥离思考链前言。处理三种 XML 思考标签（`<think>`、`<reason>`、`<reasoning>`）以及首个 `[N]` 结构行之前的非结构化推理文字。注意 DeepSeek 的默认 thinking 模式是通过 API 参数（`body["thinking"] = {"type": "disabled"}`）在请求层禁用的，不经过此函数。`strip_reasoning()` 对所有模型的每个响应都会执行；`_REASONING_MODELS` 只影响本地后端的提示词抑制与 `get_min_tokens()` 的下限。

**空响应重试：** 若 LLM 返回 `None`（网络超时/服务端错误）或空字符串，按固定序列 5 s → 15 s → 30 s 重试（首调之后再重试 3 次，即每个滑动窗口最多 4 次请求；并非指数退避）。三次均失败后保留原文。

#### 3.3.5 响应解析

解析在 [`_parse_llm_response()`](../scripts/translate.py) 中完成（由 `_translate_impl()` 调用）。预期格式为 `[N] text` 或 `[N-M] merged text`，同时兼容 `Line N:` 前缀与裸 `N text` 前缀：

```python
m = re.match(
    r"\[(\d+)(?:\s*-\s*(\d+))?\]\s*"
    r"(?:\[([\d:,]+\s*-->\s*[\d:,]+)\]\s*)?"
    r"(.+)",
    resp_line,
)
if m:
    n = int(m.group(1)) - 1       # 0-based 索引
    m_n = int(m.group(2)) - 1 if m.group(2) else n  # 合并终点
    llm_tc = m.group(3)           # 时间码（可选）
    text = m.group(4).strip()
```

当 LLM 合并相邻行时（如 `[2-3]`），SRT 重建过程中会自动合并时间码。

#### 3.3.6 CJK 窗口级自动重试

**目标文字系统自动重试（第一层——窗口级）：** 部分模型偶尔会回显原文而非翻译。每个窗口的 LLM 响应解析后，引擎检测是否有**任一**输出行使用目标语言的文字系统（`_has_target_script()`：中文、日文、韩文各有独立检查；非 CJK 目标直接通过）。如果没有任何一行符合，则以强化版 system prompt、temperature=0、cache_prompt=False 进行重试（每个窗口最多 2 次）。此外，当整窗**所有**行都被判为错误的东亚语言（`_is_wrong_language()`）时，还会触发第二次窗口级重试，同样最多 2 次。

### 3.4 后处理流水线

[`post_process()`](../scripts/translate.py) 及其依赖的各函数

每条翻译结果经过以下后处理步骤：

```
原始 LLM 输出
  │
  ├─ 1. [_strip_template_tokens()](../scripts/translate.py) — 移除 <|end|> 等模板标记
  ├─ 2. [_strip_end_punct()](../scripts/translate.py)       — 如 add_punct=False，移除句末标点
  ├─ 3. [_normalize_numbers()](../scripts/translate.py)     — 执行 number_mode：将独立英文数字词（0–20）改写为阿拉伯数字/目标语言数字
  ├─ 4. [_normalize_commas()](../scripts/translate.py)      — CJK 语言的上下文感知逗号归一化（, ， 、）
  ├─ 5. [_normalize_quotes()](../scripts/translate.py)      — CJK 内容中的引号替换为""
  └─ 6. [_add_cjk_latin_spacing()](../scripts/translate.py) — 插入/删除/保留 CJK 与拉丁字符间的空格
```

**标点剥离** [`_strip_end_punct()`](../scripts/translate.py)：当 `add_punct=False` 时，用 `rstrip("。？！.!?")` 移除句末标点。这样做的好处是不将标点约束强加给 LLM，而是通过后处理实现——LLM 翻译质量不受影响，用户得到无标点输出。

**数字归一化** [`_normalize_numbers()`](../scripts/translate.py)：对 `number_mode` 的输出侧强制执行。当源语言为英语且 `number_mode` 为 `"digits"` 或 `"tgt_lang"` 时，将独立的英文数字词（0–20）改写为目标格式（"twenty" → "20" 或 "二十"）。采用全字匹配——"drone"、`twenty-one` 内的 "one"，以及复合数短语（"twenty one" / "one hundred"）不会被触碰。即使 LLM 保留了源文数字（最常见于紧跟在被原样保留的术语之后），也能保证全片一致。

**上下文感知逗号归一化** [`_normalize_commas()`](../scripts/translate.py)：对 CJK 目标语言，根据每个逗号族字符（`,` `，` `、`）左右最近的非空格、非引号字符判断语境。CJK 语境下半角 `,` 转为 `，` 并移除逗号两侧的空格（全角标点前后不保留空白）；英文语境下三者一律转为半角逗号并补一个空格——保留英文术语内部的逗号（如术语表 "A, B, C"）和千位分隔符（"1,000"）为半角，同时把 LLM 在英文术语间错误打出的全角形式（"A、B" → "A, B"）修回半角。

**引号智能替换** [`_normalize_quotes()`](../scripts/translate.py)：根据引号内内容是否包含 CJK 字符决定使用全角还是半角引号——同一段文本内英文术语保持半角引号，中文部分使用全角。

### 3.5 溢出合并保护

当 LLM 将超出当前翻译窗口的内容合并到输出中时，就产生了"溢出合并"——例如 `tr_size=2` 时，LLM 可能输出 `[2-3]`，表示它把第 2 行和第 3 行的内容一起翻译了（而第 3 行属于下一批）。小窗口（accurate 模式）更容易触发此问题，但在 flexible 模式下也可能发生。

通过两种互补机制来处理：

**1. Clamp 修复（所有后端）：**
不去丢弃 `m_n >= actual_tr` 的输出，而是将合并范围限制在 `min(m_n, actual_tr - 1)`，确保当前窗口的翻译被存储。合并的内容被保留，溢出的内容会在其所属窗口处理时重新翻译。

**2. 溢出修复（所有后端）：**
当 `m_n >= actual_tr` 时，记录 `(merged_idx, overflowed_idx)`。所有批次完成后，`_fix_overflow()` 使用与漂移检测相同的**相对相似度差值**（`trans_sim − src_sim`）判断声明的溢出是否为真。由于相邻英文原文天然共享大量字符，差值低说明合并行并不比原文更相似——属于声明误报，两行都保留不动（这是常见情况）。只有当差值超过 `detect_threshold` 时，才说明合并行确实混入了溢出行内容；此时对**整段受影响的行**（合并行 + 窗口内被吸收的行 + 首个溢出行）各自**独立地**按其自己的原文逐行重译（`_retranslate_single()`，与 drift 完全相同的可靠原语），被吸收的行会被复活而非丢失。

```
[Overflow] Checking 14 declared overflow merge(s)...
  [Overflow] Lines 8 & 9: no content overlap (trans_sim=0.179 src_sim=0.652 gap=-0.474) — keeping original
  [Overflow] Lines 12–14: real overlap (gap=+0.190), re-translating each line...
  ...
```

### 3.6 合并约束强制执行

当 LLM 输出覆盖多个源行的合并翻译 `[N-M]` 时，引擎在接受合并前会检查两个可选约束：

**约束检查**（在 [`_translate_impl()`](../scripts/translate.py) 的响应解析阶段执行）：

1. **字符数限制**（`max_merge_chars`）：若合并后的文本超过限制长度，合并被拒绝。
2. **时间间隔限制**（`max_merge_gap_seconds`）：若合并组内相邻字幕之间的最大间隔超过限制，合并被拒绝（仅带时间码的输入生效）。

**两层执行机制：**

| 层级 | 机制 | 可靠性 |
|------|------|--------|
| **提示词层面（软约束）** | 当约束被配置后，系统提示词中会注入明确的合并限制指令，告知 LLM 不要合并违反限制的行。 | 中等——LLM 通常会遵守，但可能忽略指令。 |
| **解析后处理（硬约束）** | 解析 LLM 响应后，每个 `[N-M]` 合并都会根据配置的限制进行校验。引擎收集所有违规合并，然后通过 [`_fix_merge_violations()`](../scripts/translate.py) 使用 **三级回退策略** 重新翻译。 | 程序化校验——LLM 无法绕过检查，但三级回退后仍可能有残留；残留会被计数并打印（`N line(s) still violating`）。 |

**三级回退重译行为：**

第一级 — **按时间比例切分**（两种模式均适用；需要 SRT 时间码，纯 TXT 输入会直接落到第二/三级）：

- 利用字幕每行的时间长度比例，在现有合并译文中寻找标点位置进行切分。
- 零 LLM 开销——保留原始翻译质量。
- 标点搜索窗口的宽度由 `merge_fix_preset` 控制（见 [3.1 翻译配置](#31-翻译配置)）：`"strict"` 在目标点 ±15% 内找标点；`"lenient"` 放宽到 ±30%、由 `max_deviation` 兜底为 ±25%（偏移过大仍拒绝切分）。切分越宽松，越多的超长合并能直接在第一级收尾，越少的行落入第二、三级。
- 若在目标位置附近找不到合适的标点，则落到第二级。

第二级 — **accurate 模式重译**（仅 flexible 模式有效）：

- 将连续的违规行索引按 2 行一组分组，用 accurate 模式的 system prompt（允许最多 2 行合并、包含约束提醒）重新发送给 LLM。
- LLM 仍然产生违规合并的行会落到第三级。
- **如果原始模式已经是 `accurate`，则跳过第二级**——对相同行再次用 accurate 翻译意义不大。

第三级 — **逐句重译**（两种模式均适用）：

- 每条剩余行单独发送，使用 `flexible_word_order=False` 和严格的"仅翻译这一行、不得合并"指令。
- 最后手段——没有更进一步的备选方案。

这种三级分级策略在大多数边际情况下保留了多行上下文，避免了全量逐句重译带来的质量损失。正常翻译零违规时不会产生额外 LLM 调用。

```
    [Merge Fix] Lines 42-43: split by time ratio
      New [42]: 这个版本更依赖参数控制，并在之后加入了轻微变化
      New [43]: 而那个版本则将变化放在参数之前，从而产生更柔和的效果
    [Merge Fix] Lines 86-87: split by time ratio
      New [86]: 我们可以在这里添加一个前置处理，
      New [87]: 我们可以在这里添加一个后置处理
  [Merge] Done — all 18 line(s) fixed
```

第一级对所有违规行切分成功——无需第二级或第三级调用。当第一级找不到合适的切分点时，显示剩余行数并进入第二级：

```
  [Merge] 3 line(s) remaining after Level 1, re-translating 2 window(s) in accurate mode (Level 2)...
```

如果第二级仍有未解决的行，第三级逐条处理：

```
  [Merge] 2 line(s) still violating, falling back to single-line re-translation (Level 3)...
    [Merge Fix] Line 8: re-translated individually
      Old: <翻译后仍违反约束>
      New: <单独的逐句重译>
  [Merge] Done — 2 line(s) fixed, 1 line(s) still violating
```

> **说明：** 两个限制在 `translate_config.json` 中默认均为 `null`（不限制）；也可用 `-max_merge_chars` / `-max_merge_gap` 在单次运行时覆盖。
>
> **说明：** `merge_fix_preset` 只影响上述**第一级切分**的宽松程度，不改变约束本身。设为 `"lenient"` 可显著减少落入第二、三级被 LLM 重新翻译的行数。

---

### 3.7 内容漂移检测

当 LLM 将相邻行的内容混入同一条输出时，可能产生"内容漂移"——翻译结果的行号正确，但内容被复制或混杂了相邻行的信息。该机制通过 Jaccard 字符集相似度检测并修复此类问题。

#### 相似度计算

两个字符串之间的相似度采用 **Jaccard 字符集相似度**（[`_char_sim()`](../scripts/translate.py)）：

```
_char_sim(a, b) = len(set(a) ∩ set(b)) / len(set(a) ∪ set(b))
```

即**交并比**：两字符串各自去重后取字符集合，交集大小除以并集大小。只关心字符的"有哪些"，不关心顺序。

例如：

- `"你好世界"`（字符集 `{你, 好, 世, 界}`）与 `"你好"`（`{你, 好}`）的相似度 = 2/4 = 0.5
- `"filter"`（`{f, i, l, t, e, r}`）与 `"滤波器"`（`{滤, 波, 器}`）的相似度 = 0/9 ≈ 0.0

#### 漂移检测逻辑

[`_detect_drift_pairs()`](../scripts/translate.py) 逐对检查相邻行：

1. 对第 `i` 行和第 `i+1` 行，计算翻译结果的相似度 `trans_sim = _char_sim(translation[i], translation[i+1])`
2. 计算原文的相似度 `src_sim = _char_sim(source[i], source[i+1])`
3. 计算差值 `gap = trans_sim - src_sim`
4. 若 `gap > threshold`，判定为漂移，两行均标记

**原理：** 如果原文两行说的不是同一件事（`src_sim` 低），但翻译结果却非常相似（`trans_sim` 高），说明 LLM 可能将某行的内容复制到了另一行。

#### 修复流程

被标记的行会逐条独立发送给 LLM，使用严格的一次一行提示词：

```
CRITICAL: Translate ONLY the single line provided below.
Do NOT combine it with any other text.
Output format: [1] <translation>
```

若脱离上下文后翻译结果与原来不同，则替换；否则保留原值。

#### 配置

由 `translate_config.json` 中的三个字段控制——`overflow_fix` 和 `drift_fix` 两个开关，以及共用的 `detect_threshold`：

| 设置 | 默认值 | 行为 |
|:---|:---|:-----|
| `overflow_fix` | `true` | 设为 `false` 关闭溢出修复（仅保留 Clamp 修复） |
| `drift_fix` | `false` | 设为 `true` 启用漂移检测（扫描所有相邻行对） |
| `detect_threshold` | `0.15` | 两个检测器的灵敏度——见下表 |

`detect_threshold` 灵敏度：

| 值 | 行为 |
|:---|:-----|
| `0.05` | 非常敏感——较小的字符集重叠即可触发检测；可能产生误报 |
| `0.15` | 平衡——推荐默认值 |
| `0.30` | 宽松——仅捕获翻译极度相似但原文不相似的极端情况；可能遗漏细微漂移 |

### 3.8 CJK 逐行后处理

[`_translate_impl()`](../scripts/translate.py) 在完成溢出合并修复、合并约束强制执行和内容漂移检测之后，执行第四道后处理——目标书写系统逐行检测与修复。该步骤捕获两种能绕过窗口级检测（[3.3.6 CJK 窗口级自动重试](#336-cjk-窗口级自动重试)）的失败模式，而窗口级检测只检查整窗是否有**任一**行包含目标书写系统：

- 单行本身仍是英文——只因窗口内其他行包含目标书写系统而通过检测（`_has_target_script()` 失败）；
- 单行使用了错误的东亚语言——例如日文翻译中混入简体中文（`_is_wrong_language()` 判定成功）。

**检测流程：** 扫描所有结果行，标记那些缺少目标书写系统或语言错误的行：
1. 翻译结果不为 `None`
2. `_has_target_script(text, tgt_lang)` 失败（中文目标即不含 CJK 字符，正则 `[一-鿿㐀-䶿　-〿＀-￯]`），或 `_is_wrong_language(text, tgt_lang)` 判定成功
3. 至少包含一个字母字符（排除纯标点/数字/符号行）
4. 仅针对缺书写系统的检查：是原文保留行（`results[i] == text_lines[i]`），或长度 ≥ 3 个词（排除短噪声行）

**修复流程：** 每条被标记的行独立发送给 LLM，使用无上下文的严格单行提示词：

```
CRITICAL: Translate ONLY the single line below.
Output format: [1] <translation>.
The translation MUST contain Chinese characters.
```

重试参数为 `temperature=0, cache_prompt=False`，与原行上下文无关。字符要求按目标语言构建——`Chinese characters`、`Japanese characters` 或 `Korean characters`。若新译文包含目标书写系统且语言正确则替换原值；否则保留。

```
  [Lang Fix] 3 line(s) lack the target script or are in the wrong language, re-translating individually...
    [Lang Fix] Line 5: fixed
      Old: This is the original English subtitle text.
      New: 这是原始英文字幕文本。
    [Lang Fix] Line 12: new output still lacks the target script, keeping original
  [Lang Fix] Done — 3 line(s) processed
```

### 3.9 SRT 重建与文件输出

```python
def rebuild_srt(blocks, translated_texts):
    out = []
    i = 0
    seq = 1
    while i < len(blocks):
        # 跳过被合并行吸收的块（None 翻译）
        if i < len(translated_texts) and translated_texts[i] is None:
            i += 1
            continue
        text = translated_texts[i] if i < len(translated_texts) else blocks[i]["text"]
        start = blocks[i]["start"]
        # 向前扫描：将后续 None 块的时间码合并到当前块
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

当 LLM 合并相邻行时（输出 `[2-3]` 表示合并了第 2、3 行），`translated_texts[2]`（0-based 索引 2）被设为 `None`，`rebuild_srt()` 自动将该行的时间码吸收到前一个有效块中，保证时间轴不丢失。

### 3.10 集成到 main.py

[`main.py`](../main.py) 的 CLI `__main__` 块中翻译操作通过 [`translate_file()`](../scripts/translate.py) 一行完成：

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

[`translate_file()`](../scripts/translate.py) 将 `read_input()` → `translate()` → `write_output()` 封装为一次调用，`main.py` 无需重复文件 I/O 逻辑。翻译以直接函数调用的方式在进程内运行（而非子进程），与切分流水线共享同一 `LLMCall` 层。
