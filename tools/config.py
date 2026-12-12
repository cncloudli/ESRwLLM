"""
System configuration — environment variables, stdio encoding & CDN bypass list.

Runs at import time to provide a default GPU selection and — only when the user
has NOT configured a proxy (or explicitly asked for it via
``ESRwLLM_FORCE_DIRECT=1``) — to extend ``NO_PROXY`` for PyTorch/HuggingFace
CDNs.  No proxy is installed by default and a configured proxy is never
overridden for those hosts, because on restricted networks a direct connection
to github.com / huggingface.co simply fails.

Also exposes ``configure_stdio()`` (UTF-8 stdout/stderr with
``errors="replace"``, so non-GBK characters in a transcript cannot abort the
run on a CP936 console) and ``get_app_dir()`` / ``get_bundle_dir()`` for
PyInstaller-aware path resolution.  Use these instead of ``Path(__file__).parent`` in entry-point
scripts so that user-facing paths (models/, input/, output/, cache/,
translate_config.json, llm_config.json) stay alongside the .exe while
bundled internal files
(tools/llama/) are found inside the package.
"""

import os
import sys
from pathlib import Path

# Hosts that some CDNs serve best when contacted directly.  They are appended to
# NO_PROXY only when the user has no proxy configured, or when
# ESRwLLM_FORCE_DIRECT=1 is set: silently bypassing a configured proxy for
# github.com / huggingface.co makes runtime fallback downloads fail on
# restricted networks (GitHub unreachable, HF blocked).
_DIRECT_HOSTS = ('*.pytorch.org,*.huggingface.co,huggingface.co,'
                 'github.com,s3.amazonaws.com')
_PROXY_VARS = ('HTTPS_PROXY', 'https_proxy', 'HTTP_PROXY', 'http_proxy',
               'ALL_PROXY', 'all_proxy')


def _truthy(value):
    return (value or '').strip().lower() in ('1', 'true', 'yes', 'on')


def _configure_no_proxy():
    force_direct = _truthy(os.environ.get('ESRwLLM_FORCE_DIRECT'))
    if not force_direct and any(os.environ.get(v) for v in _PROXY_VARS):
        # A proxy is configured — leave NO_PROXY exactly as the user set it.
        return
    existing = os.environ.get('NO_PROXY') or os.environ.get('no_proxy') or ''
    value = ','.join(part for part in (existing, _DIRECT_HOSTS) if part)
    os.environ['NO_PROXY'] = value
    os.environ['no_proxy'] = value


_configure_no_proxy()

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")


def configure_stdio():
    """Make stdout/stderr survive characters the console code page lacks.

    On a CP936 (Chinese Windows) console — or, more commonly, when stdout is a
    pipe whose encoding is inherited from the OEM code page — printing ``ñ`` /
    ``ø`` / ``đ`` / emoji raises ``UnicodeEncodeError`` and aborts the run
    (a partly translated file is then lost because output is written at the
    end).  Forcing UTF-8 with ``errors="replace"`` keeps the run alive; a real
    Windows console is UTF-8 internally, so this is a no-op there.

    Safe to call more than once, and a no-op when the streams are not
    ``TextIOWrapper`` instances (redirected streams, pytest capture, or a
    windowed PyInstaller build where ``sys.stdout`` is ``None``).
    """
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except (AttributeError, ValueError, OSError, UnicodeError):
            pass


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
