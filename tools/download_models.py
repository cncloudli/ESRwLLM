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

# Silero VAD source archive.  GitHub is commonly unreachable from restricted
# networks, so public mirrors are tried first (direct) and the official archive
# last (through the explicitly configured proxy).
_SILERO_URL_OFFICIAL = "https://github.com/snakers4/silero-vad/archive/master.zip"
_SILERO_URL_GHPROXY_NET = "https://ghproxy.net/" + _SILERO_URL_OFFICIAL
_SILERO_URL_GHPROXY_COM = "https://gh-proxy.com/" + _SILERO_URL_OFFICIAL
_SILERO_URL_GHFAST = "https://ghfast.top/" + _SILERO_URL_OFFICIAL


def download_silero_vad() -> bool:
    target = TORCH_CACHE / "snakers4_silero-vad_master"
    if target.exists():
        print(f"[SKIP] Silero VAD already cached at {target}")
        return True

    zip_path = TORCH_CACHE / "silero-vad-master.zip"
    for url, use_proxy in ((_SILERO_URL_GHPROXY_NET, False),
                           (_SILERO_URL_GHPROXY_COM, False),
                           (_SILERO_URL_GHFAST, False),
                           (_SILERO_URL_OFFICIAL, True)):
        host = url.split("/")[2]
        print(f"Downloading Silero VAD ({host}, "
              f"{'proxy' if use_proxy else 'direct'}) ...")
        try:
            _download_to(url, zip_path, proxy=use_proxy,
                         desc="Silero VAD archive")
            with zipfile.ZipFile(zip_path, "r") as zf:
                zf.extractall(TORCH_CACHE)
            extracted = TORCH_CACHE / "silero-vad-master"
            if extracted.exists():
                if target.exists():
                    shutil.rmtree(target)
                shutil.move(str(extracted), str(target))
            zip_path.unlink(missing_ok=True)
            print(f"[OK] Silero VAD → {target}")
            return True
        except Exception as e:
            print(f"  [{host}] failed: {e}")
            zip_path.unlink(missing_ok=True)

    print("[ERR] Silero VAD download failed")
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


def _nltk_sees_proxy() -> bool:
    """True when urllib (and therefore nltk) would route a request via a proxy.

    Checks the environment and, on Windows, the Internet Settings registry keys
    -- ``getproxies()`` covers both, which matters because a machine can be
    proxied purely by registry without any HTTP_PROXY set.
    """
    try:
        proxies = urllib.request.getproxies()
    except Exception:
        return False
    return bool(proxies.get("https") or proxies.get("http"))


def download_nltk_data() -> bool:
    import nltk

    NLTK_DIR.mkdir(parents=True, exist_ok=True)

    # Only remove archives that are actually broken.  Deleting a healthy
    # punkt.zip makes nltk report NOT_INSTALLED (its status check keys on the
    # zip, not on the extracted directory) and re-download 13 MB every run.
    for name in ("punkt.zip", "punkt_tab.zip"):
        zp = NLTK_DIR / "tokenizers" / name
        try:
            if zp.exists() and (zp.stat().st_size == 0 or not zipfile.is_zipfile(zp)):
                zp.unlink()
        except OSError:
            pass

    # Already extracted → nothing to do.  Skipping nltk.download() also avoids
    # fetching the package index, which is slow and noisy (nltk refuses
    # proxied fetches) on restricted networks.
    tokenizers_dir = NLTK_DIR / "tokenizers"
    if (tokenizers_dir / "punkt").is_dir() and (tokenizers_dir / "punkt_tab").is_dir():
        print(f"[SKIP] NLTK punkt/punkt_tab already extracted at {tokenizers_dir}")
        return True

    print("Downloading NLTK punkt_tab ...")
    saved_path = list(nltk.data.path)
    proxied = _nltk_sees_proxy()
    saved_optin = os.environ.get("NLTK_ALLOW_PROXIED_URLOPEN")
    try:
        # Restrict the search path to the project directory: nltk.download()
        # calls os.path.realpath() on every entry of nltk.data.path, and a
        # default entry on an unreachable volume (e.g. an empty E:\nltk_data
        # card reader) raises OSError [WinError 1005] before anything has been
        # downloaded.
        nltk.data.path[:] = [str(NLTK_DIR)]
        # nltk >= 3.10.3 refuses any fetch that leaves through a proxy
        # (CWE-918) unless the operator asserts the proxy is trusted; on
        # Windows urllib also picks up the registry proxy, so this fires even
        # with HTTPS_PROXY unset.  Here the proxy is the user's own and the
        # target is nltk's official index, so opt in for this download only.
        if proxied:
            os.environ["NLTK_ALLOW_PROXIED_URLOPEN"] = "1"
        # raise_on_error turns nltk's silent ``return False`` into an exception
        # that carries the real reason (without it the failure surfaces as a
        # LookupError with an empty message and the user sees nothing).
        nltk.download("punkt_tab", download_dir=str(NLTK_DIR), quiet=True,
                      raise_on_error=True)
        nltk.download("punkt", download_dir=str(NLTK_DIR), quiet=True,
                      raise_on_error=True)
        # punkt_tab is what WhisperX alignment actually uses; punkt is kept for
        # older whisperx versions.  Explicit ``paths=`` keeps the check local.
        nltk.data.find("tokenizers/punkt_tab", paths=[str(NLTK_DIR)])
        nltk.data.find("tokenizers/punkt", paths=[str(NLTK_DIR)])
        print("[OK] NLTK punkt_tab ready")
        return True
    except Exception as e:
        reason = str(e).strip() or type(e).__name__
        print(f"[ERR] NLTK download failed: {reason}")
        if proxied or "proxied" in reason.lower() or "Security Violation" in reason:
            print("      nltk refuses to download through a proxy unless it is")
            print("      treated as trusted. Download punkt_tab manually, or run")
            print("      with NLTK_ALLOW_PROXIED_URLOPEN=1.")
        print("      Manual route: https://raw.githubusercontent.com/nltk/nltk_data/"
              "gh-pages/packages/tokenizers/punkt_tab.zip")
        return False
    finally:
        nltk.data.path[:] = saved_path
        if saved_optin is None:
            os.environ.pop("NLTK_ALLOW_PROXIED_URLOPEN", None)
        else:
            os.environ["NLTK_ALLOW_PROXIED_URLOPEN"] = saved_optin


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

    The payload is written to ``dest.part`` and renamed on success, so a failed
    or truncated download never leaves a file that the ``dest.exists()`` skip
    check would mistake for a complete one.

    Raises on failure (network error or checksum mismatch).
    """
    direct, proxied = _openers()
    opener = proxied if proxy else direct
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    tmp = dest.with_name(dest.name + ".part")
    hasher = hashlib.sha256()
    try:
        with opener.open(req, timeout=180) as resp, open(tmp, "wb") as f:
            while True:
                chunk = resp.read(1 << 20)  # 1 MB
                if not chunk:
                    break
                f.write(chunk)
                hasher.update(chunk)
        if sha256:
            actual = hasher.hexdigest()
            if actual != sha256:
                raise RuntimeError(f"sha256 mismatch for {url}:\n  got {actual}\n  want {sha256}")
        tmp.replace(dest)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise
    suffix = ", sha256 OK" if sha256 else ""
    print(f"  {desc} → {dest} ({dest.stat().st_size / 1024 / 1024:.1f} MB{suffix})")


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
