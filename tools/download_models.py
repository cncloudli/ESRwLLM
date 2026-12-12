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


_NLTK_RAW = ("https://raw.githubusercontent.com/nltk/nltk_data/gh-pages/"
             "packages/tokenizers/{}.zip")

# Direct mirrors first, the official GitHub raw URL last (through the proxy).
# jsDelivr and the gh-proxy services are reachable from mainland China, which
# raw.githubusercontent.com is not.
def _nltk_sources(name: str):
    """Ordered ``(url, use_proxy)`` candidates for one tokenizer package."""
    raw = _NLTK_RAW.format(name)
    return (
        (f"https://cdn.jsdelivr.net/gh/nltk/nltk_data@gh-pages/packages/"
         f"tokenizers/{name}.zip", False),
        ("https://ghfast.top/" + raw, False),
        ("https://gh-proxy.com/" + raw, False),
        ("https://ghproxy.net/" + raw, False),
        (raw, True),
    )


def _install_nltk_package(name: str, marker: str) -> bool:
    """Download and extract one tokenizer package from the mirror chain.

    ``marker`` is an archive member that must exist (e.g. ``punkt_tab/english/``)
    so a mirror serving an error page or a truncated archive is rejected instead
    of being extracted.
    """
    tokenizers_dir = NLTK_DIR / "tokenizers"
    target = tokenizers_dir / name
    if target.is_dir() and any(target.iterdir()):
        print(f"[SKIP] NLTK {name} already extracted at {target}")
        return True

    zip_path = tokenizers_dir / f"{name}.zip"
    for url, use_proxy in _nltk_sources(name):
        host = url.split("/")[2]
        try:
            print(f"Downloading NLTK {name} from {host} "
                  f"({'via proxy' if use_proxy else 'direct'}) ...")
            _download_to(url, zip_path, proxy=use_proxy, desc=f"NLTK {name}.zip",
                         timeout=30)
            with zipfile.ZipFile(zip_path) as zf:
                names = zf.namelist()
                if marker not in names:
                    raise RuntimeError(f"unexpected archive layout: {names[:3]}")
                zf.extractall(tokenizers_dir)
            missing = marker.split("/", 1)[1]
            if not (target / missing).exists():
                raise RuntimeError("extracted, but the expected file is missing")
            print(f"[OK] NLTK {name} -> {target}")
            return True
        except Exception as e:
            print(f"  [{host}] failed: {e}")
            try:
                zip_path.unlink(missing_ok=True)
            except OSError:
                pass

    print(f"[ERR] NLTK {name} download failed.")
    print(f"      Put {name}.zip into {tokenizers_dir} by hand "
          "(packages/tokenizers/ of the nltk_data gh-pages branch).")
    return False


def download_nltk_data() -> bool:
    """Fetch punkt / punkt_tab into ``models/hub/nltk_data/tokenizers``.

    ``nltk.download()`` is deliberately not used.  nltk >= 3.10.3 refuses a
    fetch as soon as ``urllib.request.getproxies()`` returns a non-empty dict,
    and a lone ``NO_PROXY`` (``{'no': '127.0.0.1,...'}``) already does that --
    many shells, IDEs and agent runtimes set it by default.  Opting in with
    NLTK_ALLOW_PROXIED_URLOPEN=1 is then worse than useless: no real proxy
    exists, so nltk opens a *direct* connection to raw.githubusercontent.com
    without any socket timeout and hangs instead of failing.  Downloading the
    package ZIPs ourselves keeps the proxy choice, the timeout and the mirror
    fallback under our control.
    """
    NLTK_DIR.mkdir(parents=True, exist_ok=True)
    tokenizers_dir = NLTK_DIR / "tokenizers"
    tokenizers_dir.mkdir(parents=True, exist_ok=True)

    # Only remove archives that are actually broken.  Deleting a healthy
    # punkt.zip makes nltk report NOT_INSTALLED (its status check keys on the
    # zip, not on the extracted directory) and re-download 13 MB every run.
    for name in ("punkt.zip", "punkt_tab.zip"):
        zp = tokenizers_dir / name
        try:
            if zp.exists() and (zp.stat().st_size == 0 or not zipfile.is_zipfile(zp)):
                zp.unlink()
        except OSError:
            pass

    # punkt_tab is what WhisperX alignment actually uses; punkt is kept for
    # older whisperx versions and is cheap.
    ok = True
    for name, marker in (("punkt_tab", "punkt_tab/english/"),
                         ("punkt", "punkt/english.pickle")):
        ok = _install_nltk_package(name, marker) and ok

    if ok:
        print(f"[OK] NLTK punkt/punkt_tab ready at {tokenizers_dir}")
    return ok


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


def _download_to(url, dest: Path, sha256=None, proxy=False, desc="model",
                 timeout=180):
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
        with opener.open(req, timeout=timeout) as resp, open(tmp, "wb") as f:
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
