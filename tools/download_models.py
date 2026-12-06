"""
Pre-download all models needed by ESRwLLM to local cache,
so the pipeline can run fully offline.

Usage:
    python tools/download_models.py

This will download (if not already cached) to ``models/hub/`` and
``models/yamnet/``:

  1. Silero VAD        →  models/hub/snakers4_silero-vad_master/
  2. Wav2Vec2 align    →  models/hub/checkpoints/  (360 MB)
  3. NLTK punkt_tab    →  models/hub/nltk_data/
  4. YAMNet            →  models/yamnet/yamnet.onnx (monolithic)
"""
import hashlib
import io
import os
import shutil
import sys
import urllib.request
import warnings
import zipfile
from pathlib import Path

warnings.filterwarnings("ignore")

# The user's ambient HTTP_PROXY / HTTPS_PROXY are left untouched.  Mirror
# URLs go direct (see _download_to); the official HuggingFace fallback may
# use the explicitly configured proxy returned by _find_proxy().
PROJECT_ROOT = Path(__file__).resolve().parent.parent
HUB_DIR = PROJECT_ROOT / "models" / "hub"
TORCH_CACHE = HUB_DIR                     # torch hub set_dir → models/hub/
CHECKPOINTS_DIR = HUB_DIR / "checkpoints" # Wav2Vec2 → models/hub/checkpoints/
NLTK_DIR = HUB_DIR / "nltk_data"          # NLTK data → models/hub/nltk_data/
YAMNET_DIR = PROJECT_ROOT / "models" / "yamnet"

# YAMNet monolithic model (raw-waveform input).  The hf-mirror URL is tried
# first (direct); the official huggingface.co URL is the proxy fallback.
_YAMNET_FULL_URL_DIRECT = ("https://hf-mirror.com/niobures/YAMNet/resolve/main/"
                           "yamnetonnx/yamnet.onnx")
_YAMNET_FULL_URL = ("https://huggingface.co/niobures/YAMNet/resolve/main/"
                    "yamnetonnx/yamnet.onnx")
_YAMNET_FULL_SHA256 = "04e27fca08e7a3aea2630d1a63a51e6b437c803e0ff6e26399f80870ac251dda"
_YAMNET_FULL_FILENAME = "yamnet.onnx"


def download_silero_vad() -> bool:
    target = TORCH_CACHE / "snakers4_silero-vad_master"
    if target.exists():
        print(f"[SKIP] Silero VAD already cached at {target}")
        return True

    url = "https://github.com/snakers4/silero-vad/archive/master.zip"
    zip_path = TORCH_CACHE / "silero-vad-master.zip"
    print(f"Downloading Silero VAD ({url}) ...")
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=120) as resp:
            with open(zip_path, "wb") as f:
                f.write(resp.read())
        print(f"  Downloaded ({zip_path.stat().st_size / 1024:.0f} KB)")
        with zipfile.ZipFile(zip_path, "r") as zf:
            zf.extractall(TORCH_CACHE)
        extracted = TORCH_CACHE / "silero-vad-master"
        if extracted.exists():
            if target.exists():
                shutil.rmtree(target)
            shutil.move(str(extracted), str(target))
        zip_path.unlink()
        print(f"[OK] Silero VAD → {target}")
        return True
    except Exception as e:
        print(f"[ERR] Silero VAD download failed: {e}")
        return False


def download_wav2vec2() -> bool:
    import torch
    import torchaudio

    # Point torch.hub at models/hub/ before the bundle downloads anything;
    # otherwise get_model() writes to ~/.cache/torch/hub/checkpoints and the
    # "[OK] → models/hub/checkpoints/..." line below is a lie.  This mirrors
    # scripts/transcribe.py, so the pre-downloaded file really ships with the exe.
    torch.hub.set_dir(str(HUB_DIR))

    chk_dir = TORCH_CACHE / "checkpoints"
    chk_dir.mkdir(parents=True, exist_ok=True)

    model_file = chk_dir / "wav2vec2_fairseq_base_ls960_asr_ls960.pth"
    if model_file.exists():
        print(f"[SKIP] Wav2Vec2 already cached ({model_file.stat().st_size / 1024 / 1024:.0f} MB)")
        return True

    print("Downloading Wav2Vec2 alignment model (WAV2VEC2_ASR_BASE_960H, 360 MB) ...")
    try:
        bundle = torchaudio.pipelines.WAV2VEC2_ASR_BASE_960H
        bundle.get_model()
        print(f"[OK] Wav2Vec2 → {model_file}")
        return True
    except Exception as e:
        print(f"[ERR] Wav2Vec2 download failed: {e}")
        return False


def download_nltk_data() -> bool:
    import nltk

    # Clean broken downloads
    punkt_zip = NLTK_DIR / "tokenizers" / "punkt.zip"
    if punkt_zip.exists():
        try:
            punkt_zip.unlink()
        except PermissionError:
            pass

    print("Downloading NLTK punkt_tab ...")
    try:
        nltk.data.path.insert(0, str(NLTK_DIR))
        nltk.download("punkt_tab", download_dir=str(NLTK_DIR), quiet=True)
        nltk.download("punkt", download_dir=str(NLTK_DIR), quiet=True)
        # Verify
        nltk.data.find("tokenizers/punkt")
        print("[OK] NLTK punkt ready")
        return True
    except Exception as e:
        print(f"[ERR] NLTK download failed: {e}")
        return False


def _find_proxy():
    """Explicit proxy URL for official-source downloads, or ``None``.

    Precedence: ``ESRwLLM_HTTPS_PROXY`` / ``ESRwLLM_HTTP_PROXY``, then the
    standard ``HTTPS_PROXY`` / ``HTTP_PROXY``.  There is no port scanning and
    no implicit local proxy; the hf-mirror URL always goes direct.
    """
    for var in ("ESRwLLM_HTTPS_PROXY", "ESRwLLM_HTTP_PROXY",
                "HTTPS_PROXY", "HTTP_PROXY"):
        val = os.environ.get(var)
        if val:
            return val
    return None


def _openers():
    """Return (direct, proxy-aware) urlopen openers."""
    direct = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    proxy_url = _find_proxy()
    if proxy_url:
        proxied = urllib.request.build_opener(
            urllib.request.ProxyHandler(
                {"http": proxy_url, "https": proxy_url}))
    else:
        proxied = direct
    return direct, proxied


def _download_to(url, dest: Path, sha256=None, proxy=False, desc="model"):
    """Download ``url`` to ``dest``, optionally verifying sha256.

    Raises on failure (network error or checksum mismatch).
    """
    direct, proxied = _openers()
    opener = proxied if proxy else direct
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with opener.open(req, timeout=180) as resp:
        data = resp.read()
    if sha256:
        actual = hashlib.sha256(data).hexdigest()
        if actual != sha256:
            raise RuntimeError(f"sha256 mismatch for {url}:\n  got {actual}\n  want {sha256}")
    dest.write_bytes(data)
    print(f"  {desc} → {dest} ({dest.stat().st_size / 1024 / 1024:.1f} MB, sha256 OK)")


def download_yamnet() -> bool:
    """Download the monolithic YAMNet model to ``models/yamnet/yamnet.onnx``."""
    yamnet_dir = YAMNET_DIR
    yamnet_dir.mkdir(parents=True, exist_ok=True)
    full_path = yamnet_dir / _YAMNET_FULL_FILENAME

    if full_path.exists():
        print(f"[SKIP] YAMNet model already cached at {full_path}")
        return True

    for url, use_proxy in ((_YAMNET_FULL_URL_DIRECT, False),
                           (_YAMNET_FULL_URL, True)):
        host = url.split("/")[2]
        print(f"Downloading YAMNet model ({host}) ...")
        try:
            _download_to(url, full_path,
                         sha256=_YAMNET_FULL_SHA256, proxy=use_proxy,
                         desc="YAMNet model")
            print(f"[OK] YAMNet model → {full_path}")
            return True
        except Exception as e:
            print(f"  [{host}] failed: {e}")
            if full_path.exists():
                full_path.unlink(missing_ok=True)

    print("[ERR] YAMNet model download failed")
    return False


def main():
    print("=" * 55)
    print("  ESRwLLM — Model Pre-downloader")
    print("=" * 55)
    print()

    ok = 0
    fail = 0

    print("── Silero VAD ───────────────────────────────────")
    if download_silero_vad():
        ok += 1
    else:
        fail += 1

    print()
    print("── Wav2Vec2 Alignment ───────────────────────────")
    if download_wav2vec2():
        ok += 1
    else:
        fail += 1

    print()
    print("── NLTK punkt_tab ───────────────────────────────")
    if download_nltk_data():
        ok += 1
    else:
        fail += 1

    print()
    print("── YAMNet (monolithic model) ─────────────────────")
    if download_yamnet():
        ok += 1
    else:
        fail += 1

    print()
    print("── Summary ──────────────────────────────────────")
    print(f"  {ok} / {ok + fail} models ready")
    if fail > 0:
        print("  Some downloads failed — check errors above")
    else:
        print("  All models pre-downloaded! Run `python main.py -i <video>` offline.")
    print("=" * 55)


if __name__ == "__main__":
    main()
