"""Environment checks: FFmpeg availability & CUDA readiness."""

import subprocess
import sys

import torch


def check_ffmpeg():
    """Verify FFmpeg is installed and callable."""
    try:
        subprocess.run(
            ["ffmpeg", "-version"],
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True,
        )
        print("[OK] FFmpeg ready")
    except Exception:
        print("[ERR] FFmpeg not found!  Run: winget install Gyan.FFmpeg")
        sys.exit(1)


def _has_nvidia_gpu() -> bool:
    """True when nvidia-smi can enumerate at least one GPU (driver installed)."""
    try:
        res = subprocess.run(
            ["nvidia-smi", "-L"], capture_output=True, text=True,
            check=True, timeout=15,
        )
    except Exception:
        return False
    return "GPU" in (res.stdout or "")


def _no_cuda_reason() -> str:
    """Explain *why* no CUDA device is available, not just that it is not."""
    base = torch.__version__.split("+")[0]
    if torch.version.cuda is None:
        if _has_nvidia_gpu():
            return (
                "CUDA not detected: this torch build has no CUDA support "
                f"(torch {torch.__version__}, torch.version.cuda is None), i.e. "
                "the CPU-only wheel was installed from PyPI. Reinstall it from "
                "the CUDA index, e.g.\n"
                f"       pip install torch=={base}+cu128 torchaudio=={base}+cu128 "
                "torchvision --index-url https://download.pytorch.org/whl/cu128"
            )
        return "CUDA not detected (CPU-only torch build, no NVIDIA GPU found)"
    if _has_nvidia_gpu():
        return (
            f"CUDA not detected: torch {torch.__version__} is built for CUDA "
            f"{torch.version.cuda} and an NVIDIA GPU is present, but no usable "
            "device was found - check the NVIDIA driver version"
        )
    return "CUDA not detected (no NVIDIA GPU found)"


def check_cuda():
    """Verify CUDA GPU is available and usable (kernel-launch test).

    Returns True if CUDA is usable, False otherwise.
    """
    if torch.cuda.is_available():
        gpu_name = torch.cuda.get_device_name(0)
        gpu_mem = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
        try:
            t = torch.tensor([1.0, 2.0]).cuda()
            t.sum()  # force a real kernel launch
            del t
            print(f"[OK] CUDA ready | GPU: {gpu_name} | VRAM: {gpu_mem:.1f} GB")
        except Exception as e:
            print(f"[WARN] GPU {gpu_name} detected but not usable ({e})")
            print("[WARN] Falling back to CPU (slower)")
            return False
    else:
        print(f"[WARN] {_no_cuda_reason()}")
        print("[WARN] Falling back to CPU (slower)")
    return torch.cuda.is_available()
