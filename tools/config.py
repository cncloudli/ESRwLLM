"""
System configuration — environment variables & CDN bypass list.

Runs at import time to extend ``NO_PROXY`` for PyTorch/HuggingFace CDNs and
to provide a default GPU selection.  No proxy is installed by default; the
user's existing ``HTTP_PROXY`` / ``HTTPS_PROXY`` are left untouched.

Also exposes ``get_app_dir()`` and ``get_bundle_dir()`` for PyInstaller-aware
path resolution.  Use these instead of ``Path(__file__).parent`` in entry-point
scripts so that user-facing paths (models/, input/, output/, cache/,
translate_config.json, llm_config.json) stay alongside the .exe while
bundled internal files
(tools/llama/) are found inside the package.
"""

import os
import sys
from pathlib import Path

# No proxy is installed by default.  If the user sets HTTP_PROXY /
# HTTPS_PROXY, they are left untouched; only the CDN bypass list is extended.
# Some CDNs (download.pytorch.org, huggingface.co) work best direct even when
# a proxy is configured.
_NO_PROXY = os.environ.get('NO_PROXY') or os.environ.get('no_proxy') or ''
_NO_PROXY += ',*.pytorch.org,*.huggingface.co,huggingface.co,github.com,s3.amazonaws.com'

os.environ['NO_PROXY'] = _NO_PROXY
os.environ['no_proxy'] = _NO_PROXY

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")


# ══════════════════════════════════════════════════════════════════════════════
#  PyInstaller-aware path resolution helpers
# ══════════════════════════════════════════════════════════════════════════════


def get_app_dir():
    """Directory for **user-visible** data (models/, input/, output/, cache/, config).

    When packaged (PyInstaller ``--onedir``), this is the directory containing
    the .exe — so ``models/``, ``input/``, ``output/``, ``cache/``,
    ``translate_config.json`` and ``llm_config.json`` sit alongside the executable.

    When running as a plain Python script, this is the project root.
    """
    if getattr(sys, "frozen", False):
        return Path(sys.executable).parent.resolve()
    # In development: __file__ = tools/config.py → parent.parent = project root
    return Path(__file__).resolve().parent.parent


def get_bundle_dir():
    """Directory containing **bundled internal files** (tools/llama/*, compiled modules).

    * ``--onedir`` mode → the ``_internal/`` folder next to the .exe.
    * ``--onefile`` mode → the MEIPASS temporary extraction directory.
    * Plain script mode → the project root (same as :func:`get_app_dir`).
    """
    if getattr(sys, "frozen", False):
        internal = Path(sys.executable).parent / "_internal"
        if internal.is_dir():
            return internal
        if hasattr(sys, "_MEIPASS"):
            return Path(sys._MEIPASS)
    return Path(__file__).resolve().parent.parent
