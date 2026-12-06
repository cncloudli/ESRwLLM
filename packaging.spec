# -*- mode: python ; coding: utf-8 -*-
"""
PyInstaller packaging spec for ESRwLLM.

Produces a single ``dist/ESRwLLM/`` directory containing all three executables
that share one ``_internal/`` dependency folder::

    dist/ESRwLLM/
    ├── main.exe              # Transcription + translation entry point
    ├── translate.exe          # Standalone translation entry point
    ├── batch.exe              # Batch processing entry point
    ├── _internal/             # Shared dependencies
    │   ├── tools/             # tools Python modules + tools/llama/ binaries
    │   ├── torch/ / whisperx/ / …
    │   └── python3*.dll
    ├── models/                # Whisper ASR auto-copied; *.gguf user-provided
    │   └── yamnet/            # (bundled under _internal/models/yamnet, not here)
    ├── input/                 # user-created; not copied by this spec
    ├── output/                # user-created; not copied by this spec
    ├── cache/                 # user-created; not copied by this spec
    ├── docs/                  # user-copied; not copied by this spec
    ├── translate_config.json  # copied if present
    └── llm_config.json        # copied if present

Usage:
    cd ESRwLLM/
    pyinstaller packaging.spec
"""

import os
from pathlib import Path
from PyInstaller.utils.hooks import collect_data_files, collect_dynamic_libs

HOMEPATH = SPECPATH


def _collect_llama():
    """Collect every file in tools/llama/ (except .gitkeep) as bundle data.

    PyInstaller copies each entry into the bundle at ``tools/llama/<filename>``,
    preserving the relative path so that frozen-aware code can find them via
    ``_BUNDLE_DIR / "tools" / "llama" / "llama-server.exe"``.
    """
    src = os.path.join(HOMEPATH, "tools", "llama")
    if not os.path.isdir(src):
        return []
    return [
        (os.path.join(src, name), "tools/llama")
        for name in os.listdir(src)
        if name != ".gitkeep"
    ]


def _collect_hub_models():
    """Recursively collect ``models/hub/`` as bundle data.

    Contains pre-downloaded Silero VAD (~35 MB), Wav2Vec2 checkpoint
    (~360 MB), and ``nltk_data/`` (~64 MB) — all small enough to ship
    with the executable so users don't need to download them separately.
    """
    hub_src = os.path.join(HOMEPATH, "models", "hub")
    if not os.path.isdir(hub_src):
        return []
    result = []
    for root, dirs, files in os.walk(hub_src):
        rel = os.path.relpath(root, HOMEPATH)
        result.extend(
            (os.path.join(root, f), rel)
            for f in files
        )
    return result


def _collect_yamnet():
    """Collect the monolithic YAMNet model; fail the build if it is missing.

    The packaged exe has no way to run download_models.py, so a working
    ``yamnet.onnx`` is mandatory.  It is bundled into ``_internal/models/yamnet``
    (``get_bundle_dir() / "models" / "yamnet"`` at runtime).
    """
    src = os.path.join(HOMEPATH, "models", "yamnet", "yamnet.onnx")
    if not os.path.exists(src):
        raise SystemExit(
            "[Pack] YAMNet model missing: models/yamnet/yamnet.onnx\n"
            "       Run `python tools/download_models.py` before building."
        )
    return [(src, os.path.join("models", "yamnet"))]


block_cipher = None

# ---------------------------------------------------------------------------
#  Analysis — trace all imports from all three entry points
# ---------------------------------------------------------------------------
a = Analysis(
    ["main.py", "scripts/translate.py", "batch.py"],
    pathex=[HOMEPATH],
    binaries=collect_dynamic_libs("onnxruntime"),
    datas=_collect_llama() + _collect_hub_models() + collect_data_files("pyannote.audio") + collect_data_files("whisperx") + _collect_yamnet() + collect_data_files("onnxruntime") + [
        (os.path.join(HOMEPATH, "llm_config.json"), "."),
        (os.path.join(HOMEPATH, "translate_config.json"), "."),
    ],
    hiddenimports=[
        # ── Project modules used by main / translate / batch ──
        "scripts.transcribe",        # core pipeline (transcribe → align → segment → export)
        "tools.config",              # PyInstaller-aware app / bundle dir resolution
        "tools.env_check",           # ffmpeg / CUDA detection
        "tools.cache",               # word-level cache load / save
        "tools.export",              # SRT / TXT export
        "tools.extract",             # word extraction, timestamp fixing, overlap/seam dedup
        "tools._patch_transformers", # frozen-env transformers patch (must load before whisperx)
        "tools.llm_call",            # LLM backends (local llama-server + online APIs)
        "tools.segment",             # LLM 10-phase segmentation pipeline
        "tools.seg_rules",           # clause-split / contraction rules used by segment
        "tools.seg_diff",            # char-diff helpers mapping LLM punctuation to word indices
        "tools.non_split_bigrams",   # bigram phrase-protection table used by seg_rules
        "tools.download_models",     # standalone utility (not imported by entry points)
        "tools.vad_patch",           # whisperx Vad.merge_chunks gap/music-aware monkey-patch (Layer 1)
        "tools.music_detect",        # YAMNet music regions (Layer 1) + gated hallucination filter (Layer 2)
        # ── ONNX Runtime (YAMNet inference) ──
        "onnxruntime",
        "onnxruntime.capi",
        "onnxruntime.capi._pybind_state",
        "onnxruntime.capi.onnxruntime_inference_collection",
        "onnxruntime.capi.onnxruntime_validation",
        # ── WhisperX internals that PyInstaller may miss ──
        "whisperx.alignment",        # Wav2Vec2 phoneme-level forced alignment
        "whisperx.asr",
        "whisperx.vads.vad",         # Silero VAD backend (patched by vad_patch)
        "whisperx.utils",
    ],
    hookspath=[],
    hooksconfig={},
    # Exclude large GUI / data-science libs that are never used
    excludes=[
        "benchmark",       # benchmark scripts — not for distribution
        "torchcodec",      # PyInstaller bundles only its .py (PYZ) without .pyd/.dist-info;
                           # transformers' unguarded metadata.version("torchcodec") then crashes
                           # at import. Never imported by whisperx; pyannote falls back.
        "tkinter",
        "matplotlib",
        "notebook",
        "jupyter",
        "jupyter_client",
        "ipython",
        "IPython",
        "distributed",
        "tornado",
    ],
    runtime_hooks=[],
    noarchive=False,
    win_no_prefer_redirects=False,
    win_private_assemblies=False,
    cipher=block_cipher,
)

pyz = PYZ(a.pure, cipher=block_cipher)

# ---------------------------------------------------------------------------
#  EXE — one thin launcher per entry point
# ---------------------------------------------------------------------------
# ``exclude_binaries=True`` tells each EXE that its binaries live in the
# shared COLLECT directory, not embedded inside the .exe itself.
_COMMON_EXE_OPTS = dict(
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,              # upx True adds ~10 min build time for marginal gain
    upx_exclude=[],
    runtime_tmpdir=None,
    console=True,
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
    contents_directory="_internal",
)

exe_main = EXE(
    pyz,
    [s for s in a.scripts if s[0] == "main"],
    a.binaries,
    a.datas,
    [],
    exclude_binaries=True,
    name="main",
    **_COMMON_EXE_OPTS,
)

exe_translate = EXE(
    pyz,
    [s for s in a.scripts if "translate" in str(s[0])],
    a.binaries,
    a.datas,
    [],
    exclude_binaries=True,
    name="translate",
    **_COMMON_EXE_OPTS,
)

exe_batch = EXE(
    pyz,
    [s for s in a.scripts if s[0] == "batch"],
    a.binaries,
    a.datas,
    [],
    exclude_binaries=True,
    name="batch",
    **_COMMON_EXE_OPTS,
)

# ---------------------------------------------------------------------------
#  COLLECT — one shared directory with all three launchers + dependencies
# ---------------------------------------------------------------------------
coll = COLLECT(
    exe_main,
    exe_translate,
    exe_batch,
    a.binaries,
    a.datas,
    strip=False,
    upx=False,
    upx_exclude=[],
    name="ESRwLLM",
)

# ── Post-build: copy runtime data to dist root (next to exes) ──────────────
import shutil
_DIST_DIR = os.path.join(HOMEPATH, "dist", "ESRwLLM")


def _copy_tree(src, dst, label):
    """Copy a directory tree into the dist, skipping gracefully if missing."""
    if not os.path.isdir(src):
        print(f"  [Pack][WARN] {label} not found at {src} — skipping")
        return
    if os.path.isdir(dst):
        print(f"  [Pack][SKIP] {label} already present at {dst} — keeping as-is")
        return
    shutil.copytree(src, dst)
    print(f"  [Pack] Copied {label} to {dst}")


for _cfg in ("llm_config.json", "translate_config.json"):
    _src = os.path.join(HOMEPATH, _cfg)
    _dst = os.path.join(_DIST_DIR, _cfg)
    if os.path.exists(_src) and not os.path.exists(_dst):
        shutil.copy2(_src, _dst)
        print(f"  [Pack] Copied {_cfg} to {_DIST_DIR}")

# Whisper ASR model (~2.9 GB). Users can't run `hf download` without Python,
# so bundle it alongside the exes where transcribe.py looks for it
# (get_app_dir() / "models" / "faster-whisper-large-v3").  Omit the copy
# below to keep the package small if the model should be downloaded separately.
_copy_tree(
    os.path.join(HOMEPATH, "models", "faster-whisper-large-v3"),
    os.path.join(_DIST_DIR, "models", "faster-whisper-large-v3"),
    "faster-whisper-large-v3",
)
