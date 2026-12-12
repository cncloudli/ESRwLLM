"""
translate.py — LLM-based subtitle translation

Translates subtitle/text files to a target language using an LLM backend
(see :mod:`tools.llm_call`). Designed for both standalone use and integration
from ``main.py`` via the ``-translate`` flag.

Can translate SRT (preserving timecodes) and plain TXT files.

Standalone usage:
  python scripts/translate.py -i output/input.txt          # → output/input_CN.txt + .srt
  python scripts/translate.py -i output/input.srt          # preserves SRT timecodes
  python scripts/translate.py -i output/input.txt -o output/my_trans.srt
  python scripts/translate.py -i output/input.txt -tgt_lang Japanese -tgt_lang_code JP

══════════════════════════════════════════════════════════════════════════════
  USER CONFIGURATION  —  edit ``translate_config.json`` in the project root to customise behaviour.
══════════════════════════════════════════════════════════════════════════════
"""

import json
import os
import re
import sys
import time
import argparse
from pathlib import Path

# ── Project root — must be on sys.path before tools imports ──────────────────
_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from tools.llm_call import (create_llm_call, load_api_config, BACKEND_CHOICES,
                            api_key_for_backend, strip_reasoning, get_min_tokens)
from tools.config import configure_stdio

# UTF-8 stdout/stderr with errors="replace": on a CP936 console a source cue
# containing ñ / ø / đ / ẹ would otherwise raise UnicodeEncodeError while the
# window is being logged, losing the whole translation (output is written once,
# after every window has been processed).
configure_stdio()

# ── Base directories for config/data paths ──────────────────────────────────
if getattr(sys, "frozen", False):
    BASE_DIR = Path(sys.executable).parent.resolve()
    _BUNDLE_DIR = (BASE_DIR / "_internal") if (BASE_DIR / "_internal").is_dir() else BASE_DIR
else:
    BASE_DIR = Path(__file__).resolve().parent.parent  # scripts/ → project root
    _BUNDLE_DIR = BASE_DIR

# ══════════════════════════════════════════════════════════════════════════════
#  CONFIG LOADER  —  loads translation config from ``translate_config.json``
#  (API keys are handled by :func:`tools.llm_call.load_api_config`)
# ══════════════════════════════════════════════════════════════════════════════

def _load_translation_config():
    """Load translation-specific configuration from JSON file.

    Searches ``_BUNDLE_DIR`` first (bundled in ``_internal/`` for frozen exe),
    then ``BASE_DIR`` (user-edited copy next to the exe or project root).
    """
    defaults = {
        "source_lang": "English",
        "target_lang": "Chinese",
        "target_lang_code": "CN",
        "add_punctuation": False,
        "allow_flexible_word_order": False,
        "allow_simplify_wording": False,
        "number_mode": "auto",
        "space_between_cjk_and_latin": "auto",
        "glossary": [],
        "custom_system_prompt": None,
        "cache_prompt": False,
        # Content-drift / overflow repair.  ``overflow_fix`` / ``drift_fix``
        # enable each detector independently (overflow first, then drift);
        # ``detect_threshold`` is the shared similarity-gap threshold.
        "overflow_fix": True,
        "drift_fix": False,
        "detect_threshold": 0.15,
        "max_merge_chars": None,
        "max_merge_gap_seconds": None,
        # Level-1 merge-fix split tightness.  "strict" keeps the historical
        # behaviour; "lenient" widens the punctuation search so more
        # over-length merges are split without an LLM re-translation
        # (fewer Level-2/3 fallbacks).  See _MERGE_FIX_PRESETS below.
        "merge_fix_preset": "strict",
    }

    # Search: BASE_DIR (user-edited next to exe) → _BUNDLE_DIR (bundled default)
    candidates = [BASE_DIR / "translate_config.json"]
    if BASE_DIR != _BUNDLE_DIR:
        candidates.append(_BUNDLE_DIR / "translate_config.json")

    for config_path in candidates:
        if config_path.exists():
            try:
                with open(config_path, "r", encoding="utf-8") as f:
                    overrides = json.load(f)
                result = {**defaults, **overrides}
                result.pop("_", None)
                result.pop("_comment", None)
                available_keys = [k for k in overrides if k not in ("_", "_comment")]
                if available_keys:
                    print(f"  [Config] Loaded: {config_path}")
                return result
            except Exception as e:
                print(f"  [WARN] Failed to parse {config_path}: {e}")
    return dict(defaults)


CFG = _load_translation_config()

# Convenience aliases (read-only after startup)
SOURCE_LANG = CFG["source_lang"]
TARGET_LANG = CFG["target_lang"]
TARGET_LANG_CODE = CFG["target_lang_code"]

# ══════════════════════════════════════════════════════════════════════════════
#  Language code mapping  —  bidirectional lookup for validation & auto-fill
# ══════════════════════════════════════════════════════════════════════════════

_LANG_TO_CODE = {
    "chinese": "CN",
    "english": "EN",
    "japanese": "JP",
    "korean": "KR",
    "french": "FR",
    "german": "DE",
    "spanish": "ES",
    "italian": "IT",
    "portuguese": "PT",
    "russian": "RU",
    "arabic": "AR",
    "hindi": "HI",
    "thai": "TH",
    "vietnamese": "VN",
    "dutch": "NL",
    "polish": "PL",
    "turkish": "TR",
    "indonesian": "ID",
    "malay": "MS",
    "swedish": "SV",
    "norwegian": "NO",
    "danish": "DA",
    "finnish": "FI",
    "greek": "EL",
    "hebrew": "HE",
    "romanian": "RO",
    "czech": "CS",
    "hungarian": "HU",
    "ukrainian": "UK",
}

_CODE_TO_LANG = {v: k for k, v in _LANG_TO_CODE.items()}


def _resolve_language_params(tgt_lang=None, tgt_code=None, src_lang=None):
    """Resolve and validate language parameters with auto-completion.

    Priority: explicit argument (CLI / function parameter) > config file > hardcoded default.
    If only one of ``tgt_lang`` / ``tgt_code`` is given, the other is
    auto-completed from the built-in mapping table (``_LANG_TO_CODE`` /
    ``_CODE_TO_LANG``).
    If both are given, they are validated for consistency.
    If neither is given, config file defaults are used.

    Returns:
        ``(resolved_tgt_lang, resolved_tgt_code, resolved_src_lang)``.
    """
    resolved_src = src_lang or SOURCE_LANG

    # Determine what was explicitly provided
    tgt_from_cli = tgt_lang is not None
    code_from_cli = tgt_code is not None

    # Start with config values as baseline
    resolved_tgt = TARGET_LANG
    resolved_code = TARGET_LANG_CODE

    # Apply explicit overrides
    if tgt_from_cli:
        resolved_tgt = tgt_lang
    if code_from_cli:
        resolved_code = tgt_code

    # Validate / auto-complete the target language + code pair
    if tgt_from_cli and code_from_cli:
        _validate_lang_code_pair(resolved_tgt, resolved_code)
    elif tgt_from_cli and not code_from_cli:
        mapped = _LANG_TO_CODE.get(resolved_tgt.lower().strip())
        if mapped:
            resolved_code = mapped
            print(f"  [Lang] Auto-completed -tgt_lang_code → {resolved_code}")
    elif code_from_cli and not tgt_from_cli:
        mapped = _CODE_TO_LANG.get(resolved_code.upper().strip())
        if mapped:
            resolved_tgt = mapped
            print(f"  [Lang] Auto-completed -tgt_lang → {resolved_tgt}")
    # else: neither → keep config defaults

    return resolved_tgt, resolved_code, resolved_src


def _validate_lang_code_pair(tgt, code):
    """Exit with an error if *tgt* and *code* are inconsistent."""
    expected_code = _LANG_TO_CODE.get(tgt.lower().strip())
    expected_lang = _CODE_TO_LANG.get(code.upper().strip())
    if expected_code and expected_code != code.upper().strip():
        print(f"[ERR] -tgt_lang '{tgt}' maps to code '{expected_code}', "
              f"but -tgt_lang_code '{code}' was given. "
              f"These must be consistent.")
        sys.exit(1)
    if expected_lang and expected_lang != tgt.lower().strip():
        print(f"[ERR] -tgt_lang_code '{code}' maps to language "
              f"'{expected_lang.capitalize()}', but -tgt_lang '{tgt}' was "
              f"given. These must be consistent.")
        sys.exit(1)
ADD_PUNCTUATION = CFG["add_punctuation"]
ALLOW_FLEXIBLE_WORD_ORDER = CFG["allow_flexible_word_order"]
ALLOW_SIMPLIFY_WORDING = CFG["allow_simplify_wording"]
NUMBER_MODE = CFG["number_mode"]
SPACE_BETWEEN_CJK_AND_LATIN = CFG["space_between_cjk_and_latin"]
GLOSSARY = CFG["glossary"]
CUSTOM_SYSTEM_PROMPT = CFG["custom_system_prompt"]
CACHE_PROMPT = CFG["cache_prompt"]
OVERFLOW_FIX = bool(CFG["overflow_fix"])
DRIFT_FIX = bool(CFG["drift_fix"])
# Shared similarity-gap threshold for overflow & drift detection.
# Always a number — enable/disable is controlled solely by OVERFLOW_FIX
# and DRIFT_FIX (a non-numeric value falls back to the default).
DETECT_THRESHOLD = CFG["detect_threshold"]
if (not isinstance(DETECT_THRESHOLD, (int, float))
        or isinstance(DETECT_THRESHOLD, bool)):
    print(f"  [WARN] detect_threshold must be a number, got "
          f"{DETECT_THRESHOLD!r} — using 0.15")
    DETECT_THRESHOLD = 0.15
MAX_MERGE_CHARS = CFG["max_merge_chars"]
MAX_MERGE_GAP_SECONDS = CFG["max_merge_gap_seconds"]
# Level-1 merge-split presets → (search_ratio, max_deviation) for
# _split_merged_by_time_ratio.  "strict" is the historical default; "lenient"
# widens the punctuation search window while keeping the deviation bound, so
# effective acceptance goes from ±15% to ±25% of the merged text length.
_MERGE_FIX_PRESETS = {
    "strict":  {"search_ratio": 0.15, "max_deviation": 0.25},
    "lenient": {"search_ratio": 0.30, "max_deviation": 0.25},
}
MERGE_FIX_PRESET = CFG["merge_fix_preset"]
if MERGE_FIX_PRESET not in _MERGE_FIX_PRESETS:
    print(f"  [WARN] merge_fix_preset must be one of "
          f"{sorted(_MERGE_FIX_PRESETS)}, got {MERGE_FIX_PRESET!r} — "
          f"using 'strict'")
    MERGE_FIX_PRESET = "strict"

_SRT_TIME_RE = re.compile(
    r"(\d{2}:\d{2}:\d{2}[,.]\d{3})\s*-->\s*(\d{2}:\d{2}:\d{2}[,.]\d{3})"
)


# ══════════════════════════════════════════════════════════════════════════════
#  Prompt building
# ══════════════════════════════════════════════════════════════════════════════

def _srt_time_to_seconds(ts):
    """Convert SRT timestamp ``HH:MM:SS,mmm`` or ``HH:MM:SS.mmm`` to float seconds."""
    ts = ts.replace(",", ".")
    h, m, s = ts.split(":")
    return float(h) * 3600 + float(m) * 60 + float(s)


def _build_system_prompt(tgt_lang, src_lang, add_punct, glossary,
                         flexible_word_order=None,
                         simplify_wording=None,
                         number_mode=None,
                         max_merge_chars=None,
                         max_merge_gap_seconds=None,
                         model=None):
    """Build the system (instruction) prompt from user configuration."""
    if CUSTOM_SYSTEM_PROMPT:
        return CUSTOM_SYSTEM_PROMPT

    flexible_word_order = (
        ALLOW_FLEXIBLE_WORD_ORDER if flexible_word_order is None
        else flexible_word_order
    )
    simplify_wording = (
        ALLOW_SIMPLIFY_WORDING if simplify_wording is None
        else simplify_wording
    )
    number_mode = (
        NUMBER_MODE if number_mode is None
        else number_mode
    )

    parts = [
        f"Translate each line of {src_lang} text below to {tgt_lang}."
    ]
    parts.append(
        f"CRITICAL — Output language: every [N] line must be written "
        f"entirely in {tgt_lang}. Never output text in any other language."
    )
    if add_punct:
        parts.append(
            "Add appropriate punctuation in the translation, "
            "including commas and sentence-ending punctuation (。？！). "
            "Every sentence should end with proper punctuation."
        )
    if flexible_word_order:
        parts.append(
            "IMPORTANT — Word reordering is permitted. "
            "You may adjust word order and redistribute content "
            "across adjacent lines within a batch to produce "
            "natural-sounding translations. "
            "You may also merge multiple short adjacent lines into "
            "a single translated sentence — use the range output "
            "format to indicate this."
        )
    else:
        parts.append(
            "CRITICAL — Translate each line independently. "
            "Do NOT rearrange or redistribute content across lines. "
            "However, if two short adjacent lines read more naturally "
            "as a single sentence in the target language, you may "
            "merge them — use the range output format to indicate "
            "which source lines were combined."
        )
    if simplify_wording:
        parts.append(
            "Condense colloquial or verbose expressions into concise, "
            "natural-sounding language — remove filler words, redundancies, "
            "and rambling constructions. CRITICAL: Preserve ALL substantive "
            "information. NEVER change the meaning or omit key details."
        )
    if glossary:
        terms = ", ".join(glossary)
        parts.append(
            "CRITICAL — Do NOT translate these terms. "
            "Preserve them EXACTLY as written in the source language: "
            f"{terms}. "
            "You must keep these words in their original form, even if you "
            "know their translation."
        )
    if number_mode and number_mode != "auto":
        _frag = _number_format_prompt(number_mode, tgt_lang)
        if _frag:
            parts.append(_frag)
    if max_merge_chars is not None:
        parts.append(
            f"CRITICAL — Merge length limit: When merging multiple source "
            f"lines into a single [N-M] output, the translated text MUST "
            f"NOT exceed {max_merge_chars} characters. "
            f"If a merged translation would be longer than "
            f"{max_merge_chars} characters, split it into separate "
            f"[N] [N+1] ... lines instead."
        )
    if max_merge_gap_seconds is not None:
        parts.append(
            f"CRITICAL — Merge time gap limit: Do NOT merge subtitle lines "
            f"whose timestamps are more than {max_merge_gap_seconds} seconds "
            f"apart. Lines that are far apart in time should be translated "
            f"independently, each with its own [N] tag."
        )
    parts.append(
        'CRITICAL — Output format: Start each line with the source line '
        'number in brackets, followed by the translation.\n'
        'Examples:\n'
        '[1] Translation of source line 1.\n'
        '[2-3] Merged translation of source lines 2 and 3.\n'
        '[4] Translation of source line 4.\n'
        'If a single output covers source lines N through M, use [N-M] — '
        'this lets the system merge their timestamps.\n'
        "Output ONLY these bracketed lines. Do not include "
        "any explanations, notes, or meta-commentary — not a single extra word."
    )

    return "\n".join(parts)



def _build_window_user_prompt(ctx_lines, tr_start_idx, tr_end_idx,
                               show_timecodes=False):
    """Build a user prompt with context-only and translate sections.

    Args:
        ctx_lines: list of strings or SRT block dicts in the context window.
        tr_start_idx: 0-based index within *ctx_lines* to start translating.
        tr_end_idx: 0-based exclusive end index.
        show_timecodes: if True and items are SRT block dicts, include
                        ``[start --> end]`` in the prompt.

    The translate section numbers its lines **from 1**, so the LLM's output
    format ``[1] text`` maps directly to the first translate line.
    Context-only lines are prefixed with a clear marker so the LLM knows not
    to translate them.
    """
    def _format_line(item, idx=None, context_label=None):
        if isinstance(item, dict):
            tc = f" [{item['start']} --> {item['end']}]" if show_timecodes else ""
            if idx:
                return f"{idx}{tc} {item['text']}"
            label = f"({context_label})" if context_label else " "
            return f"{label}{tc} {item['text']}"
        if idx:
            return f"{idx} {item}"
        label = f"({context_label})" if context_label else " "
        return f"{label} {item}"

    parts = []

    context_before = ctx_lines[:tr_start_idx]
    translate_part = ctx_lines[tr_start_idx:tr_end_idx]
    context_after = ctx_lines[tr_end_idx:]

    if context_before:
        parts.append("CONTEXT (reference only, do not translate):")
        for item in context_before:
            parts.append(_format_line(item, context_label="BEFORE"))
        parts.append("")

    parts.append("TRANSLATE THESE LINES (output [1], [2], ...):")
    for i, item in enumerate(translate_part, 1):
        parts.append(_format_line(item, idx=i))
    parts.append("")

    if context_after:
        parts.append("CONTEXT (reference only, do not translate):")
        for item in context_after:
            parts.append(_format_line(item, context_label="AFTER"))

    return "\n".join(parts)


_ANSI_RE = re.compile(r"\x1B(?:[@-Z\\-_]|\[[0-?]*[ -/]*[@-~])")


def _strip_ansi(text):
    """Strip ANSI escape sequences from *text*."""
    return _ANSI_RE.sub("", text)


# ══════════════════════════════════════════════════════════════════════════════
#  SRT parsing / reconstruction
# ══════════════════════════════════════════════════════════════════════════════

def parse_srt(text):
    """Parse SRT text into a list of ``{start, end, text}`` dicts."""
    blocks = []
    lines = text.strip().split("\n")
    i = 0
    while i < len(lines):
        line = lines[i].strip()
        if not line:
            i += 1
            continue
        if not line.isdigit():
            i += 1
            continue
        i += 1
        if i >= len(lines):
            break
        m = _SRT_TIME_RE.match(lines[i].strip())
        if not m:
            i += 1
            continue
        start = m.group(1).replace(".", ",")
        end = m.group(2).replace(".", ",")
        i += 1
        text_lines = []
        while i < len(lines) and lines[i].strip():
            text_lines.append(lines[i].strip())
            i += 1
        text = " ".join(text_lines)
        blocks.append({"start": start, "end": end, "text": text})
        i += 1
    return blocks


def rebuild_srt(blocks, translated_texts):
    """Reconstruct SRT string, merging timecodes for merged translations.

    When ``translated_texts[i]`` is ``None``, the LLM merged that line's
    content into an adjacent translation.  The block's timecode is absorbed
    into the nearest surviving block so timing stays correct.
    """
    out = []
    i = 0
    seq = 1  # sequential subtitle number
    while i < len(blocks):
        # Skip blocks that were absorbed by a neighbor (None translation)
        if i < len(translated_texts) and translated_texts[i] is None:
            i += 1
            continue

        # Keep original text for blocks beyond translated range (safety)
        text = translated_texts[i] if i < len(translated_texts) else blocks[i]["text"]
        start = blocks[i]["start"]

        # Look ahead: absorb trailing Nones into this block's timecode
        end = blocks[i]["end"]
        j = i + 1
        while j < len(blocks):
            if j < len(translated_texts) and translated_texts[j] is not None:
                break  # reached a block with its own translation
            end = blocks[j]["end"]
            j += 1

        out.append(str(seq))
        seq += 1
        out.append(f"{start} --> {end}")
        out.append(text)
        out.append("")
        i = j

    return "\n".join(out)


# ══════════════════════════════════════════════════════════════════════════════
#  Post-processing
# ══════════════════════════════════════════════════════════════════════════════

def _add_cjk_latin_spacing(text):
    """Insert, remove, or keep spaces between CJK characters and Latin letters/digits.

    - True / "true":   insert a space between CJK and Latin characters/digits.
    - False / "false": strip any spaces between CJK and Latin characters/digits
                       (overrides the LLM's own spacing habits).
    - "auto":          return the LLM output unchanged.
    """
    val = SPACE_BETWEEN_CJK_AND_LATIN
    if isinstance(val, str) and val.lower() == "auto":
        return text
    if val is True or (isinstance(val, str) and val.lower() == "true"):
        text = re.sub(r"([一-鿿])([a-zA-Z])", r"\1 \2", text)
        text = re.sub(r"([a-zA-Z])([一-鿿])", r"\1 \2", text)
        text = re.sub(r"([一-鿿])(\d)", r"\1 \2", text)
        text = re.sub(r"(\d)([一-鿿])", r"\1 \2", text)
    else:
        text = re.sub(r"([一-鿿]) ([a-zA-Z])", r"\1\2", text)
        text = re.sub(r"([a-zA-Z]) ([一-鿿])", r"\1\2", text)
        text = re.sub(r"([一-鿿]) (\d)", r"\1\2", text)
        text = re.sub(r"(\d) ([一-鿿])", r"\1\2", text)
    return text


def _strip_template_tokens(text):
    """Remove LLM template tokens like <|end|>, <|assistant|>, etc."""
    return re.sub(r"<\|.*?\|>", "", text).strip()


def _strip_end_punct(text):
    """Remove sentence-ending punctuation from the end of the string.

    Strips 。？！.!? from the very end.
    Keeps commas (，,), colons, ellipsis-like sequences, and all internal punctuation intact.
    """
    return text.rstrip("。？！.!?")


# ── Writing-system detection (target-language output verification) ────────
# The pipeline's only output check was "does any CJK character exist", which
# cannot tell simplified Chinese from Japanese (both contain CJK ideographs).
# A Japanese-target window that came back Chinese passed every check.  These
# helpers discriminate the actual writing system so wrong-language output can
# be rejected and retried.  For non-CJK targets they are no-ops.

# Any CJK ideograph or CJK punctuation/fullwidth form (pre-existing semantics).
_CJK_CHECK_RE = re.compile(r"[一-鿿㐀-䶿　-〿＀-￯]")
# Hiragana, katakana, and the long-vowel mark ー (U+3041-3096, 30A1-30FA, 30FC).
_KANA_RE = re.compile(r"[ぁ-ゖァ-ヺー]")
# Hangul syllable blocks (U+AC00-D7A3).
_HANGUL_RE = re.compile(r"[가-힣]")
# CJK ideographs only (incl. Extension A), excluding kana/hangul/punctuation.
_CJK_IDEOGRAPH_RE = re.compile(r"[㐀-鿿]")

# Bracketed timecodes some models echo from the user prompt; hoisted here so
# the LLM-response parser below can reuse it.
_LEADING_TC_RE = re.compile(
    r"^\[\d{2}:\d{2}:\d{2}[，,.]\d{3}\s*-->\s*\d{2}:\d{2}:\d{2}[，,.]\d{3}\]\s*"
)
# Primary translation-response format: "[N] text" or "[N-M] text".
_PARSE_ITEM_RE = re.compile(
    r"\[(\d+)(?:\s*-\s*(\d+))?\]\s*"
    r"(?:\[([\d:,]+\s*-->\s*[\d:,]+)\]\s*)?"
    r"(.+)",
)


def _has_target_script(text, tgt_lang):
    """True if *text* contains any character of the target language's script.

    Stricter than the plain CJK check for CJK targets: Japanese requires
    kana-or-kanji, Korean hangul-or-kanji, Chinese the CJK check.  Returns
    True unconditionally for non-CJK targets so the CJK-oriented verification
    blocks skip entirely (they are meaningless there — this also prevents the
    old "no CJK" retry from firing on every window for a Spanish/French target).
    """
    lang = tgt_lang.strip().lower()
    if "japanese" in lang:
        return bool(_KANA_RE.search(text)) or bool(_CJK_IDEOGRAPH_RE.search(text))
    if "korean" in lang:
        return bool(_HANGUL_RE.search(text)) or bool(_CJK_IDEOGRAPH_RE.search(text))
    if any(k in lang for k in ("chinese", "mandarin", "cantonese")):
        return bool(_CJK_CHECK_RE.search(text))
    return True


def _is_wrong_language(text, tgt_lang):
    """True if *text* is written in the wrong East-Asian script for *tgt_lang*.

    Chinese and Japanese both contain CJK ideographs, so the CJK check can't
    tell them apart.  A Japanese-target line with kanji but no kana is almost
    certainly simplified Chinese (natural Japanese sentences include kana), and
    a Chinese-target line containing kana/hangul has leaked Japanese/Korean.
    Only meaningful for CJK targets — returns False otherwise.

    The ``len > 2`` guard keeps short all-kanji Japanese lines (e.g. a two-char
    name like 東京) from being misread as Chinese.
    """
    lang = tgt_lang.strip().lower()
    has_cjk = bool(_CJK_IDEOGRAPH_RE.search(text))
    has_kana = bool(_KANA_RE.search(text))
    has_hangul = bool(_HANGUL_RE.search(text))
    if "japanese" in lang:
        return (has_cjk or has_hangul) and not has_kana and len(text) > 2
    if "korean" in lang:
        return (has_cjk or has_kana) and not has_hangul and len(text) > 2
    if any(k in lang for k in ("chinese", "mandarin", "cantonese")):
        return has_kana or has_hangul
    return False


def _lang_descriptor(tgt_lang):
    """Natural-language name for *tgt_lang*, used in retry prompts."""
    lang = tgt_lang.strip().lower()
    if "japanese" in lang:
        return "Japanese"
    if "korean" in lang:
        return "Korean"
    if any(k in lang for k in ("chinese", "mandarin", "cantonese")):
        return "Chinese"
    return tgt_lang


def _parse_llm_response(response, actual_tr):
    """Parse an LLM translation response into ``(parsed_items, fallback_lines)``.

    Each output line is expected to be ``[N] text`` or ``[N-M] text``, where
    N/M are 1-based line numbers in the translate section.  Also accepts the
    legacy ``Line N:`` and bare ``N`` prefixes some models emit.  Unparseable
    lines are returned as *fallback_lines*.
    """
    parsed_items = []
    fallback_lines = []
    for resp_line in response.split("\n"):
        resp_line = _strip_template_tokens(resp_line.strip())
        resp_line = _LEADING_TC_RE.sub("", resp_line).strip()
        if not resp_line:
            continue
        m = _PARSE_ITEM_RE.match(resp_line)
        if m:
            n = int(m.group(1)) - 1       # 0‑based in translate section
            m_n = int(m.group(2)) - 1 if m.group(2) else n
            llm_tc = m.group(3)
            text = m.group(4).strip()
            parsed_items.append((n, m_n, llm_tc, text))
        else:
            # Fallback: old "N:" format
            m2 = re.match(r"(?:Line\s*)?(\d+)\s*[:：]\s*(.+)",
                          resp_line, re.IGNORECASE)
            if m2:
                n = int(m2.group(1)) - 1
                text = m2.group(2).strip()
                if 0 <= n < actual_tr:
                    parsed_items.append((n, n, None, text))
            else:
                # Fallback: bare "N" prefix — some models drop the brackets
                m3 = re.match(r"(\d+)\s+(.+)", resp_line)
                if m3:
                    n = int(m3.group(1)) - 1
                    text = m3.group(2).strip()
                    if 0 <= n < actual_tr:
                        text = _LEADING_TC_RE.sub("", text).strip()
                        parsed_items.append((n, n, None, text))
                else:
                    fallback_lines.append(resp_line)
    return parsed_items, fallback_lines


# Languages that use full-width punctuation (，。！？ etc.)
_FULLWIDTH_PUNCT_LANGUAGES = frozenset({
    "chinese", "mandarin", "cantonese",
    "japanese",
    "korean",
})


def _needs_fullwidth_punct(lang):
    """Check if the target language uses full-width punctuation."""
    return lang.strip().lower() in _FULLWIDTH_PUNCT_LANGUAGES


# Characters treated as transparent when judging a comma's context: quotes
# (halfwidth, curly, fullwidth) and ASCII parentheses.  A comma next to
# ``"你好"、"再见"`` must still be judged as CJK context — the quote char
# itself is not CJK, but the quoted content is.
_COMMA_CTX_TRANSPARENT = frozenset("\"'" + "“”‘’＂()")

# CJK context detector — same char ranges used by the CJK checks elsewhere.
# Includes fullwidth punctuation, so a neighbor like ``、``/``。`` counts as
# CJK context.
_CJK_CTX_RE = re.compile(r"[一-鿿㐀-䶿　-〿＀-￯]")


def _normalize_commas(text, tgt_lang):
    """Normalize the comma family (, ， 、) by the surrounding context.

    For CJK target languages only.  Each comma-family character is judged by
    the nearest non-space, non-quote character on either side:

    - CJK context (either side is a CJK char / fullwidth punctuation):
      half-width "," becomes full-width "，"; existing "，" and "、" kept.
      Fullwidth punctuation takes no surrounding whitespace — any space
      adjacent to the comma is removed ("你好, 世界" → "你好，世界").
    - English context (both sides Latin/digits): any of ", 、" becomes
      ", " — except a thousands separator (digit,comma,exactly-3-digits),
      which keeps its half-width comma with no space ("1,000").

    This keeps commas inside preserved English text (e.g. a glossary-term
    list "A, B, C") and number thousands separators half-width, while still
    giving Chinese sentences their full-width comma.  It also repairs
    fullwidth forms ("A、B" → "A, B") the LLM emitted inside English text.
    """
    if not _needs_fullwidth_punct(tgt_lang):
        return text
    n = len(text)
    out = []
    i = 0
    while i < n:
        ch = text[i]
        if ch not in (",", "，", "、"):
            out.append(ch)
            i += 1
            continue
        # nearest context char to the left / right (skip whitespace & quotes)
        left, right = None, None
        j = i - 1
        while j >= 0:
            c = text[j]
            if c in _COMMA_CTX_TRANSPARENT:
                j -= 1
                continue
            if not c.isspace():
                left = c
                break
            j -= 1
        j = i + 1
        while j < n:
            c = text[j]
            if c in _COMMA_CTX_TRANSPARENT:
                j += 1
                continue
            if not c.isspace():
                right = c
                break
            j += 1
        if (left is not None and _CJK_CTX_RE.search(left)) or \
           (right is not None and _CJK_CTX_RE.search(right)):
            # CJK context — fullwidth punctuation takes no surrounding space
            while out and out[-1].isspace():
                out.pop()
            out.append("，" if ch == "," else ch)
            i += 1
            while i < n and text[i].isspace():
                i += 1
            continue
        # English context
        if left is not None and left.isdigit() and \
                re.match(r"\d{3}(?!\d)", text[i + 1:]):
            out.append(",")          # thousands separator — keep half-width
            i += 1
            continue
        out.append(",")
        i += 1
        if i < n and not text[i].isspace():
            out.append(" ")          # English spacing, unless already there
    return "".join(out)


def _normalize_quotes(text, tgt_lang):
    """Convert double quotes based on the quoted content's language.

    For CJK target languages: if the quoted content contains CJK characters,
    use fullwidth quotes (""); otherwise keep halfwidth ("").
    For non-CJK languages: always keep halfwidth.
    """
    if not _needs_fullwidth_punct(tgt_lang):
        return text
    return re.sub(
        r'"([^"]*)"',
        lambda m: '“' + m.group(1) + '”'
        if re.search(r'[一-鿿]', m.group(1))
        else '"' + m.group(1) + '"',
        text,
    )


# ── Number normalization (output-side enforcement of number_mode) ────────
# English number words 0–20, matched as standalone words only.  Prompt-level
# number rules are suggestions; online LLMs sometimes leave numbers in the
# source form — most often a number right after a glossary term that was
# preserved verbatim.  This is the output-side safety net.

_EN_NUM_WORD = (
    r"zero|one|two|three|four|five|six|seven|eight|nine"
    r"|ten|eleven|twelve|thirteen|fourteen|fifteen|sixteen|seventeen|eighteen|nineteen|twenty"
)
# Words that extend a number into a compound ("twenty one", "one hundred").
# When a matched word is adjacent to one of these the whole phrase is out of
# the 0–20 scope and is left untouched rather than half-converted.
_EN_NUM_COMPOUND_TAIL = (
    _EN_NUM_WORD
    + r"|thirty|forty|fifty|sixty|seventy|eighty|ninety"
    + r"|hundred|thousand|million|billion"
)
_EN_NUM_WORD_RE = re.compile(
    r"(?<![A-Za-z-])(" + _EN_NUM_WORD + r")(?![A-Za-z-])",
    re.IGNORECASE,
)
_EN_COMPOUND_TAIL_RE = re.compile(r"\s+(?:" + _EN_NUM_COMPOUND_TAIL + r")")
_EN_COMPOUND_HEAD_RE = re.compile(r"(?:" + _EN_NUM_COMPOUND_TAIL + r")\s+$")

_EN_WORD_TO_DIGIT = {
    "zero": "0", "one": "1", "two": "2", "three": "3", "four": "4",
    "five": "5", "six": "6", "seven": "7", "eight": "8", "nine": "9",
    "ten": "10", "eleven": "11", "twelve": "12", "thirteen": "13",
    "fourteen": "14", "fifteen": "15", "sixteen": "16", "seventeen": "17",
    "eighteen": "18", "nineteen": "19", "twenty": "20",
}

# Chinese & Japanese share the written forms for 0–20.
_EN_WORD_TO_CJK = {
    "zero": "零", "one": "一", "two": "二", "three": "三", "four": "四",
    "five": "五", "six": "六", "seven": "七", "eight": "八", "nine": "九",
    "ten": "十", "eleven": "十一", "twelve": "十二", "thirteen": "十三",
    "fourteen": "十四", "fifteen": "十五", "sixteen": "十六",
    "seventeen": "十七", "eighteen": "十八", "nineteen": "十九",
    "twenty": "二十",
}

_EN_WORD_TO_KO = {
    "zero": "영", "one": "일", "two": "이", "three": "삼", "four": "사",
    "five": "오", "six": "육", "seven": "칠", "eight": "팔", "nine": "구",
    "ten": "십", "eleven": "십일", "twelve": "십이", "thirteen": "십삼",
    "fourteen": "십사", "fifteen": "십오", "sixteen": "십육",
    "seventeen": "십칠", "eighteen": "십팔", "nineteen": "십구",
    "twenty": "이십",
}

# number_mode == "tgt_lang" → per-target numeral tables (lowercased names).
_TGT_NUM_TABLES = {
    "chinese": _EN_WORD_TO_CJK,
    "mandarin": _EN_WORD_TO_CJK,
    "cantonese": _EN_WORD_TO_CJK,
    "japanese": _EN_WORD_TO_CJK,
    "korean": _EN_WORD_TO_KO,
}


def _tgt_num_table(tgt_lang):
    """Pick the numeral table for *tgt_lang* (or None if it has no entry).

    Substring match on the lowercased language name, identical to the lookup
    ``_normalize_numbers`` uses — prompt examples and output-side enforcement
    therefore always agree on what counts as a native numeral.
    """
    lang = tgt_lang.strip().lower()
    for key, t in _TGT_NUM_TABLES.items():
        if key in lang:
            return t
    return None


def _number_format_prompt(number_mode, tgt_lang):
    """Build the number-format instruction for *number_mode* (or None).

    ``tgt_lang``-specific examples are drawn from ``_TGT_NUM_TABLES`` (0–20
    words), the same tables ``_normalize_numbers`` rewrites against, so the
    examples are always real native numerals and stay inside the enforcement
    range.  Languages without a table get a generic instruction.
    """
    lang_name = _lang_descriptor(tgt_lang)
    table = _tgt_num_table(tgt_lang)

    if number_mode == "src_lang":
        return (
            "CRITICAL — Number preservation rule: Preserve ALL numbers "
            "EXACTLY as they appear in the source text. Do not convert "
            "any numerals or number words between languages or formats. "
            "The output numbers must look identical to the source numbers."
        )
    if number_mode == "digits":
        if table is None:
            return (
                "CRITICAL — Number format rule: ALL numbers MUST use Arabic "
                "digits (0‑9) only. Write \"20\" — NOT \"twenty\". "
                "Write \"5\" — NOT \"five\". This applies to every number "
                "in the output without exception."
            )
        return (
            "CRITICAL — Number format rule: ALL numbers MUST use Arabic "
            "digits (0‑9) only. Write \"20\" — NOT \"twenty\" and NOT "
            f"\"{table['twenty']}\". Write \"5\" — NOT \"five\" and NOT "
            f"\"{table['five']}\". This applies to every number in the "
            "output without exception."
        )
    if number_mode == "tgt_lang":
        if table is None:
            return (
                "CRITICAL — Number format rule: ALL numbers MUST use the "
                "target language's native numeric form. When translating to "
                f"{lang_name}, write numbers in its own numerals — never "
                "leave English number words like \"twenty\" or \"five\". "
                "This applies to every number in the output without exception."
            )
        return (
            "CRITICAL — Number format rule: ALL numbers MUST use the "
            "target language's native numeric form. When translating to "
            f"{lang_name}: write \"{table['twenty']}\" — NOT 20 and NOT "
            f"\"twenty\". Write \"{table['five']}\" — NOT 5 and NOT "
            "\"five\". This applies to every number in the output "
            "without exception."
        )
    return None


def _normalize_numbers(text, tgt_lang):
    """Enforce ``NUMBER_MODE`` on the output by rewriting standalone English
    number words (0–20).

    - ``digits``:   "twenty" → "20"
    - ``tgt_lang``: "twenty" → "二十" (or the target language's numerals)
    - otherwise, or source not English, or no matching target table: no-op.

    Full-word matching only: "one" inside "drone"/"twenty-one", or as part
    of a compound phrase ("twenty one", "one hundred"), is left untouched.
    """
    mode = NUMBER_MODE
    if not mode or mode == "auto" or "english" not in SOURCE_LANG.lower():
        return text
    if mode == "digits":
        table = _EN_WORD_TO_DIGIT
    elif mode == "tgt_lang":
        table = _tgt_num_table(tgt_lang)
        if table is None:
            return text
    else:
        return text

    def _sub(m):
        before = text[:m.start()]
        after = text[m.end():]
        if _EN_COMPOUND_TAIL_RE.match(after) or _EN_COMPOUND_HEAD_RE.search(before):
            return m.group(0)
        return table[m.group(1).lower()]

    return _EN_NUM_WORD_RE.sub(_sub, text)


def post_process(text, tgt_lang="Chinese", add_punct=True):
    """Run all post-processing steps on a translated string."""
    text = _strip_template_tokens(text)
    if not add_punct:
        text = _strip_end_punct(text)
    text = _normalize_numbers(text, tgt_lang)
    text = _normalize_commas(text, tgt_lang)
    text = _normalize_quotes(text, tgt_lang)
    return _add_cjk_latin_spacing(text)


# ══════════════════════════════════════════════════════════════════════════════
#  Translation engine
# ══════════════════════════════════════════════════════════════════════════════

def translate(texts,
              transl_backend="local", transl_model=None,
              api_key="", base_url="", gpu_layers=None,
              tgt_lang=None, src_lang=None,
              add_punct=None, glossary=None, flexible_word_order=None,
              simplify_wording=None, number_mode=None, mode="accurate",
              max_merge_chars=None, max_merge_gap_seconds=None):
    """Translate subtitle/text lines via LLM.

    Creates an LLM backend internally, starts/stops it, and runs the
    sliding-window translation engine.

    Args:
        texts: list of source-language strings, or list of SRT block dicts
               from ``parse_srt``.
        transl_backend: LLM backend name (local, deepseek, openai, …).
        transl_model: model name (None → per-backend default).
        api_key: API key for online backends.
        base_url: base URL override for online backends.
        gpu_layers: GPU offload layers (local backend only; None = auto).
        tgt_lang: target language name.
        src_lang: source language name.
        add_punct: add punctuation in translation.
        glossary: terms to keep untranslated.
        flexible_word_order: allow cross-line rephrasing.
        simplify_wording: condense colloquial text.
        number_mode: number handling mode.
        mode: "accurate" or "flexible".
        max_merge_chars: reject LLM merges whose translated text exceeds
            this character count, re-translating lines individually
            (None → no limit, from config). Uses ``len()`` — CJK
            characters count as 1 each, same as ASCII.
        max_merge_gap_seconds: reject LLM merges spanning a time gap wider
            than this, re-translating lines individually. Applies to
            timecoded input only (None → no limit, from config).

    Returns:
        list of translated strings (same order as *texts*), or ``None``
        on critical failure.
    """
    llm_call = create_llm_call(
        backend=transl_backend, model=transl_model,
        api_key=api_key, base_url=base_url, gpu_layers=gpu_layers,
    )
    if transl_backend == "local":
        if not llm_call.start():
            print("[ERR] LLM server failed to start", flush=True)
            return None

    try:
        return _translate_impl(
            texts, llm_call,
            tgt_lang=tgt_lang, src_lang=src_lang,
            add_punct=add_punct, glossary=glossary,
            flexible_word_order=flexible_word_order,
            simplify_wording=simplify_wording,
            number_mode=number_mode, mode=mode,
            max_merge_chars=max_merge_chars,
            max_merge_gap_seconds=max_merge_gap_seconds,
            online=(transl_backend != "local"),
        )
    finally:
        llm_call.stop()


def _translate_impl(texts, llm_call, tgt_lang=None, src_lang=None,
                    add_punct=None, glossary=None, flexible_word_order=None,
                    simplify_wording=None, number_mode=None, mode="accurate",
                    max_merge_chars=None, max_merge_gap_seconds=None,
                    online=False):
    """Translate a list of text strings via the LLM server.

    Args:
        texts: list of source-language strings, OR list of SRT block dicts
               (from ``parse_srt``).  When SRT blocks are passed, timecodes
               are automatically included in the prompt.
        llm_call: started :class:`tools.llm_call.LLMCall` instance.
        tgt_lang: target language name (default: ``TARGET_LANG``).
        src_lang: source language name (default: ``SOURCE_LANG``).
        add_punct: punctuation flag (default: ``ADD_PUNCTUATION``).
        glossary: terms to keep untranslated (default: ``GLOSSARY``).
        flexible_word_order: allow cross-line rephrasing (default: ``ALLOW_FLEXIBLE_WORD_ORDER``).
        simplify_wording: condense colloquial/verbose text (default: ``ALLOW_SIMPLIFY_WORDING``).
        number_mode: number handling mode (default: ``NUMBER_MODE``).
        mode: "accurate" or "flexible" (default: "accurate").
        max_merge_chars: reject LLM merges exceeding this character count
            (None → no limit, from config). Uses ``len()`` — CJK
            characters count as 1 each, same as ASCII.
        max_merge_gap_seconds: reject LLM merges spanning a wider time gap
            (None → no limit, from config; timecoded input only).
        online: True for online backends (controls rate-limiting sleep).

    Returns:
        List of translated strings (same order as *texts*), or ``None`` on
        critical failure.
    """
    tgt_lang = tgt_lang or TARGET_LANG
    src_lang = src_lang or SOURCE_LANG
    add_punct = ADD_PUNCTUATION if add_punct is None else add_punct
    glossary = GLOSSARY if glossary is None else glossary
    simplify_wording = (ALLOW_SIMPLIFY_WORDING if simplify_wording is None
                        else simplify_wording)
    number_mode = NUMBER_MODE if number_mode is None else number_mode

    # Auto-detect SRT blocks (dicts with start/end/text) vs plain strings
    if texts and isinstance(texts[0], dict) and "start" in texts[0]:
        blocks = texts
        text_lines = [b["text"] for b in blocks]
    else:
        blocks = None
        text_lines = texts

    results = [None] * len(text_lines)

    # ── Sliding-window parameters (mode-dependent) ────────────────────
    if mode == "flexible":
        tr_size, ctx_size, first_step, later_step = 4, 8, 2, 4
        show_tc = True
        mode_label = "flexible"
    else:
        tr_size, ctx_size, first_step, later_step = 2, 4, 1, 2
        show_tc = False
        mode_label = "accurate"

    # ── Mode-based parameter guard ─────────────────────────────────────
    # allow_flexible_word_order and allow_simplify_wording only have
    # meaning in flexible mode; force them off in accurate mode even if
    # the user mistakenly enabled them in translate_config.json.
    if mode != "flexible":
        flexible_word_order = False
        simplify_wording = False

    _merge_chars = MAX_MERGE_CHARS if max_merge_chars is None else max_merge_chars
    _merge_gap = MAX_MERGE_GAP_SECONDS if max_merge_gap_seconds is None else max_merge_gap_seconds

    system = _build_system_prompt(tgt_lang, src_lang, add_punct, glossary,
                                  flexible_word_order, simplify_wording,
                                  number_mode,
                                  max_merge_chars=_merge_chars,
                                  max_merge_gap_seconds=_merge_gap,
                                  model=getattr(llm_call, 'model', ''))

    ctx_start = 0
    tr_start = 0
    ctx_step = first_step
    overflow_records = []
    merge_violations = []  # (global_n, global_m_n) tuples for invalid merges

    while tr_start < len(text_lines):
        tr_end = min(tr_start + tr_size, len(text_lines))
        actual_tr = tr_end - tr_start

        # Ensure context window covers the translate window
        ctx_end = max(ctx_start + ctx_size, tr_end)
        ctx_end = min(ctx_end, len(text_lines))
        if ctx_start > tr_start:
            ctx_start = tr_start

        # Slice the window from source
        ctx_slice = (blocks[ctx_start:ctx_end] if blocks
                     else text_lines[ctx_start:ctx_end])
        tr_local_start = tr_start - ctx_start
        tr_local_end = tr_end - ctx_start

        # Build user prompt with context/translate sections
        user = _build_window_user_prompt(
            ctx_slice, tr_local_start, tr_local_end,
            show_timecodes=show_tc,
        )

        print(f"  [Translate] ({mode_label}) Lines "
              f"{tr_start + 1}–{tr_end}/{len(text_lines)}", flush=True)

        # ── API call ──────────────────────────────────────────────────
        response = llm_call.chat(system, user,
                                  max_tokens=get_min_tokens(
                                      getattr(llm_call, 'model', ''),
                                      len(user)),
                                  temperature=0.1, cache_prompt=CACHE_PROMPT)
        if response:
            response = strip_reasoning(response)

        retry_delays = [5, 15, 30]
        for attempt, delay in enumerate(retry_delays):
            if response and response.strip():
                break
            reason = "LLM call failed" if response is None else "Empty response"
            print(f"    [WARN] {reason}, retrying in {delay}s "
                  f"({attempt + 1}/{len(retry_delays)})...")
            time.sleep(delay)
            response = llm_call.chat(system, user,
                                   max_tokens=get_min_tokens(
                                       getattr(llm_call, 'model', ''),
                                       len(user)),
                                   temperature=0.1, cache_prompt=CACHE_PROMPT)
            if response:
                response = strip_reasoning(response)
        if not response or not response.strip():
            print(f"    [WARN] LLM call failed after retries, "
                  f"keeping original text")
            for j in range(actual_tr):
                results[tr_start + j] = text_lines[tr_start + j]
            ctx_start += ctx_step
            tr_start += tr_size
            ctx_step = later_step
            continue

        if tr_start + tr_size < len(text_lines):
            time.sleep(0.8)

        # Strip cached prompt history
        response = re.split(r"<\|", response)[0].strip()

        # ── Parse LLM response ───────────────────────────────────────
        # Each output line is expected to be formatted as:
        #   [N] text  or  [N-M] text
        # N and M refer to the 1-based numbering in the "TRANSLATE" section.
        parsed_items, fallback_lines = _parse_llm_response(response, actual_tr)

        # ── Target-script verification: retry if output lacks the target ──
        # Some models echo source text verbatim instead of translating, or
        # (for CJK targets) translate into the WRONG East-Asian script
        # (e.g. simplified Chinese for a Japanese target).  Both pass a
        # plain "does it contain CJK" test, so we verify the target's own
        # writing system.  Non-CJK targets are trivially satisfied.
        _all_output_texts = (
            [t for _, _, _, t in parsed_items]
            if parsed_items else fallback_lines
        )
        if _all_output_texts and not any(
            _has_target_script(t, tgt_lang) for t in _all_output_texts
        ):
            _desc = _lang_descriptor(tgt_lang)
            print(f"    [WARN] Window {tr_start+1}–{tr_end}: LLM output "
                  f"lacks the target script ({_desc}) — retrying…", flush=True)
            for retry_idx in range(2):
                retry_system = (
                    "CRITICAL — You failed in your previous attempt. "
                    f"You output the source text instead of translating "
                    f"to {_desc}.\n\n"
                    "This is your retry. You MUST now:\n"
                    f"1. Translate EVERY source line to {_desc}.\n"
                    f"2. Output ONLY {_desc} text in every [N] line.\n"
                    "3. If unsure about a term, embed the English word "
                    f"inside the {_desc} sentence — do NOT leave the "
                    "entire line untranslated.\n\n"
                    f"Output ONLY [N] lines with {_desc} translations. "
                    "No English text in the [N] lines."
                )
                retry_resp = llm_call.chat(
                    retry_system, user,
                    max_tokens=get_min_tokens(
                        getattr(llm_call, 'model', ''), len(user)),
                    temperature=0, cache_prompt=False,
                )
                if retry_resp:
                    retry_resp = strip_reasoning(retry_resp)
                    retry_resp = re.split(r"<\|", retry_resp)[0].strip()

                # Re-parse the retry response
                new_parsed, new_fallback = _parse_llm_response(
                    retry_resp or "", actual_tr)

                if new_parsed and any(
                    _has_target_script(text, tgt_lang)
                    for _, _, _, text in new_parsed
                ):
                    print(f"    [OK] Retry produced {_desc} content — using it")
                    parsed_items = new_parsed
                    fallback_lines = new_fallback
                    break
                elif not new_parsed and new_fallback:
                    # LLM still ignored format — check fallback target script
                    if any(_has_target_script(t, tgt_lang)
                           for t in new_fallback):
                        print(f"    [INFO] Retry fallback has {_desc} "
                              f"content — using it")
                        fallback_lines = new_fallback
                        parsed_items = []
                        break
                    else:
                        print(f"    [WARN] Retry {retry_idx + 1} fallback "
                              f"also lacks the target script, retrying…")
                        # Continue loop for another retry
                else:
                    print(f"    [WARN] Retry {retry_idx + 1} also produced "
                          f"no {_desc}, retrying…" if retry_idx == 0
                          else f"    [WARN] Retry {retry_idx + 1} also "
                          f"produced no {_desc}, keeping original")
            else:
                # All retries exhausted — keep the original output
                print(f"    [WARN] Target-script retry exhausted — keeping "
                      f"original output for window {tr_start+1}–{tr_end}")

        # ── Wrong-script verification (CJK targets) ─────────────────────
        # Even when the output has the target's script, a window may still
        # be written in the WRONG East-Asian language (e.g. all simplified
        # Chinese for a Japanese target).  Retry such windows with a
        # language-pinning prompt; mixed windows are left to the per-line
        # post-process fix below.
        _window_texts = (
            [t for _, _, _, t in parsed_items]
            if parsed_items else fallback_lines
        )
        if _window_texts and all(
            _is_wrong_language(t, tgt_lang) for t in _window_texts
        ):
            _desc = _lang_descriptor(tgt_lang)
            print(f"    [WARN] Window {tr_start+1}–{tr_end}: output in the "
                  f"wrong language (expected {_desc}) — retrying…", flush=True)
            for retry_idx in range(2):
                wrong_system = (
                    "CRITICAL — You failed in your previous attempt. "
                    "Your [N] lines were written in the wrong language.\n\n"
                    f"The target language is {_desc}. You MUST now:\n"
                    f"1. Translate EVERY source line into {_desc}.\n"
                    f"2. Write EVERY [N] line entirely in {_desc}.\n"
                    "3. Never output simplified Chinese, Japanese, or Korean "
                    "unless it IS the target language.\n\n"
                    f"Output ONLY [N] lines written in {_desc}."
                )
                retry_resp = llm_call.chat(
                    wrong_system, user,
                    max_tokens=get_min_tokens(
                        getattr(llm_call, 'model', ''), len(user)),
                    temperature=0, cache_prompt=False,
                )
                if retry_resp:
                    retry_resp = strip_reasoning(retry_resp)
                    retry_resp = re.split(r"<\|", retry_resp)[0].strip()

                new_parsed, new_fallback = _parse_llm_response(
                    retry_resp or "", actual_tr)
                new_texts = (
                    [t for _, _, _, t in new_parsed]
                    if new_parsed else new_fallback
                )
                if new_texts and not all(
                    _is_wrong_language(t, tgt_lang) for t in new_texts
                ):
                    print(f"    [OK] Retry produced {_desc} — using it")
                    parsed_items = new_parsed
                    fallback_lines = new_fallback
                    break
                print(f"    [WARN] Retry {retry_idx + 1} still wrong "
                      f"language, retrying…")
            else:
                print(f"    [WARN] Wrong-language retry exhausted — keeping "
                      f"original output for window {tr_start+1}–{tr_end}")

        # ── Resolve positions ────────────────────────────────────────
        translated_local = {}

        if not parsed_items:
            # LLM ignored format — treat as one-per-line fallback
            for j, rl in enumerate(fallback_lines):
                if j < actual_tr:
                    translated_local[j] = rl
        else:
            # Trust sequence numbers — [N] maps to position N, [N-M] merges
            for n, m_n, _tc, text in parsed_items:
                if 0 <= n < actual_tr:
                    merge_end = min(m_n, actual_tr - 1)
                    translated_local[n] = text
                    for j in range(n + 1, merge_end + 1):
                        translated_local[j] = None

                    # Detect overflow: LLM merged content beyond translate window
                    if m_n >= actual_tr:
                        _overflowed = tr_start + actual_tr
                        if _overflowed < len(text_lines):
                            _merged = tr_start + n
                            overflow_records.append((_merged, _overflowed))

                    # Detect merge-constraint violations (char limit / time gap)
                    if merge_end > n:
                        _violated = False
                        if _merge_chars is not None and len(text) > _merge_chars:
                            _violated = True
                        elif blocks and _merge_gap is not None:
                            # Measure maximum gap BETWEEN consecutive merged
                            # subtitle lines (not total span), to avoid
                            # false-flagging back-to-back subtitles.
                            _max_gap = 0.0
                            for _g_i in range(n, merge_end):
                                _g_next_start = _srt_time_to_seconds(
                                    blocks[tr_start + _g_i + 1]["start"])
                                _g_this_end = _srt_time_to_seconds(
                                    blocks[tr_start + _g_i]["end"])
                                _line_gap = _g_next_start - _g_this_end
                                if _line_gap > _max_gap:
                                    _max_gap = _line_gap
                            if _max_gap > _merge_gap:
                                _violated = True
                        if _violated:
                            merge_violations.append((tr_start + n, tr_start + merge_end))

        # ── Store results ────────────────────────────────────────────
        for j in range(actual_tr):
            global_idx = tr_start + j
            if j in translated_local:
                if translated_local[j] is not None:
                    results[global_idx] = post_process(
                        translated_local[j], tgt_lang, add_punct=add_punct,
                    )
                else:
                    results[global_idx] = None
            else:
                results[global_idx] = None

        # ── Print preview lines ─────────────────────────────────────
        for j in range(actual_tr):
            idx = tr_start + j
            orig = text_lines[idx]
            trans = results[idx]
            if trans is None:
                print(f"    {idx + 1}: {orig[:60]}{'…' if len(orig) > 60 else ''}")
                print(f"       → # merged into adjacent subtitle #")
            elif orig != trans:
                short_orig = orig[:60] + ("…" if len(orig) > 60 else "")
                short_trans = trans[:60] + ("…" if len(trans) > 60 else "")
                print(f"    {idx + 1}: {short_orig}")
                print(f"       → {short_trans}")

        # ── Advance windows ──────────────────────────────────────────
        ctx_start += ctx_step
        tr_start += tr_size
        ctx_step = later_step

    # ── Post-process: fix overflow merges ──────────────────────────
    # Overflow runs first (misaligned sequence numbers are likelier to be
    # real errors), drift second over whatever remains.
    if OVERFLOW_FIX and overflow_records:
        results = _fix_overflow(results, overflow_records, llm_call,
                                text_lines, blocks,
                                tgt_lang, src_lang, add_punct, glossary)

    # ── Post-process: fix merge-constraint violations ──────────────
    # Three-level fallback: time-ratio split first (Level 1, both modes),
    # then accurate-mode 2-line groups (Level 2, flexible only),
    # then single-line strict (Level 3, both modes).  Level-1 split
    # tightness follows the merge_fix_preset config ("strict"/"lenient").
    if merge_violations:
        results = _fix_merge_violations(results, merge_violations, llm_call,
                                        text_lines, blocks,
                                        tgt_lang, src_lang, add_punct, glossary,
                                        merge_chars_limit=_merge_chars,
                                        merge_gap_limit=_merge_gap,
                                        mode=mode,
                                        split_preset=MERGE_FIX_PRESET)

    # ── Post-process: detect & fix content drift ──────────────────
    if DRIFT_FIX:
        drift_indices = _detect_drift_pairs(results, text_lines,
                                             threshold=DETECT_THRESHOLD)
        if drift_indices:
            print(f"\n  [Drift] {len(drift_indices)} line(s) flagged, "
                  f"re-translating individually...")
            results = _fix_drift_lines(results, drift_indices, llm_call,
                                        text_lines, blocks,
                                        tgt_lang, src_lang, add_punct, glossary)
            print(f"  [Drift] Done — {len(drift_indices)} line(s) processed\n")

    # ── Post-process: fix wrong-language / no-script lines ────────
    # Two failure modes slip past the per-window checks because a window
    # passes if ANY line has the target script:
    #   (a) individual lines still in English (no target script);
    #   (b) individual lines in the WRONG East-Asian language
    #       (e.g. simplified Chinese inside a Japanese translation).
    _cjk_miss = [
        i for i, r in enumerate(results)
        if r is not None and i < len(text_lines)
        and not _has_target_script(r, tgt_lang)
        and (results[i] == text_lines[i] or len(r.split()) >= 3)  # LLM-call-failed / original-preserved lines: no length limit
        and any(c.isalpha() for c in r)  # has actual text
    ]
    _wrong_lang_miss = [
        i for i, r in enumerate(results)
        if r is not None and i < len(text_lines)
        and _is_wrong_language(r, tgt_lang)
        and any(c.isalpha() for c in r)
    ]
    if _wrong_lang_miss:
        _cjk_miss = sorted(set(_cjk_miss) | set(_wrong_lang_miss))
    if _cjk_miss:
        print(f"\n  [Lang Fix] {len(_cjk_miss)} line(s) lack the target "
              f"script or are in the wrong language, re-translating "
              f"individually...")
        _cjk_system = _build_system_prompt(
            tgt_lang, src_lang, add_punct, glossary,
            flexible_word_order=False, simplify_wording=False,
            number_mode=NUMBER_MODE,
            model=getattr(llm_call, 'model', ''),
        )
        # Determine character descriptor for the target language
        _lang_lower = tgt_lang.lower()
        if "japanese" in _lang_lower:
            _char_desc = "Japanese characters"
        elif "korean" in _lang_lower:
            _char_desc = "Korean characters"
        else:
            _char_desc = "Chinese characters"
        _cjk_system += (
            "\n\nCRITICAL: Translate ONLY the single line below. "
            "Output format: [1] <translation>. "
            f"The translation MUST contain {_char_desc}."
        )
        for idx in _cjk_miss:
            item = blocks[idx] if blocks else text_lines[idx]
            _user = _build_window_user_prompt(
                [item], 0, 1, show_timecodes=False)
            _resp = llm_call.chat(
                _cjk_system, _user,
                max_tokens=get_min_tokens(
                    getattr(llm_call, 'model', ''), len(_user)),
                temperature=0, cache_prompt=False,
            )
            if _resp:
                _resp = strip_reasoning(_resp)
            _m = re.match(r"\[1(?:\s*-\s*1)?\]\s*(.+)", (_resp or "").strip())
            if _m:
                _new = post_process(_m.group(1).strip(), tgt_lang,
                                    add_punct=add_punct)
                if _new and _has_target_script(_new, tgt_lang) \
                        and not _is_wrong_language(_new, tgt_lang):
                    print(f"    [Lang Fix] Line {idx + 1}: fixed")
                    print(f"      Old: {results[idx][:80]}")
                    print(f"      New: {_new[:80]}")
                    results[idx] = _new
                else:
                    print(f"    [Lang Fix] Line {idx + 1}: new output "
                          f"still lacks the target script, keeping original")
            else:
                print(f"    [Lang Fix] Line {idx + 1}: could not parse "
                      f"response, keeping original")
        print(f"  [Lang Fix] Done — {len(_cjk_miss)} line(s) processed\n")

    return results


def _fix_overflow(results, overflow_records, llm_call, text_lines, blocks,
                  tgt_lang, src_lang, add_punct, glossary):
    """Post-process: fix *real* overflow merges.

    An overflow record exists whenever the LLM declared a merge ``[N-M]``
    whose range ``M`` reaches past the current translate window
    (``M >= actual_tr``).  Most such records are *declaration* false
    positives — the merged text only covered the in-window lines and the
    beyond-window line was left intact.  To tell the two apart we reuse the
    drift detector's *relative* similarity check: if the merged line really
    contains the beyond-window line's content, its translation similarity
    ``trans_sim`` sits well above the source baseline ``src_sim``
    (``trans_sim - src_sim > detect_threshold``).

    Only when a record is confirmed real do we re-translate the entire
    affected block — the merged line, the in-window lines it absorbed, and
    the first overflowed line — each *individually* from its own source via
    :func:`_retranslate_single` (the same primitive drift uses).  The
    contaminated merged line is rebuilt from its own source alone, and the
    absorbed lines are resurrected instead of being silently dropped.
    """
    print(f"\n  [Overflow] Checking {len(overflow_records)} "
          f"declared overflow merge(s)...")
    results = list(results)
    system = _build_retranslate_system(
        tgt_lang, src_lang, add_punct, glossary,
        getattr(llm_call, 'model', ''))
    re_translated = 0

    for merged_idx, overflowed_idx in overflow_records:
        if (merged_idx >= len(results) or overflowed_idx >= len(results)
                or results[merged_idx] is None
                or results[overflowed_idx] is None):
            # One side already absorbed / not translated → nothing to fix.
            continue

        # Discriminator — drift-style relative similarity gap.  A low gap
        # means the two lines are no *more* similar than their sources,
        # i.e. no content leaked across the window boundary: keep both.
        trans_sim = _char_sim(results[merged_idx], results[overflowed_idx])
        src_sim = _char_sim(text_lines[merged_idx], text_lines[overflowed_idx])
        gap = trans_sim - src_sim
        if gap <= DETECT_THRESHOLD:
            print(f"    [Overflow] Lines {merged_idx + 1} & "
                  f"{overflowed_idx + 1}: no content overlap "
                  f"(trans_sim={trans_sim:.3f} src_sim={src_sim:.3f} "
                  f"gap={gap:+.3f}) — keeping original")
            continue

        # Real overlap → re-translate the whole affected block individually.
        print(f"    [Overflow] Lines {merged_idx + 1}–{overflowed_idx + 1}: "
              f"real overlap (gap={gap:+.3f}), re-translating each line...")
        for idx in range(merged_idx, overflowed_idx + 1):
            if idx >= len(text_lines):
                continue
            if _retranslate_single(results, idx, system, llm_call,
                                   text_lines, blocks,
                                   tgt_lang, src_lang, add_punct, glossary,
                                   label="Overflow"):
                re_translated += 1

    if re_translated:
        print(f"  [Overflow] Done — {re_translated} line(s) re-translated\n")
    else:
        print(f"  [Overflow] Done — no real overlap found\n")
    return results


def _split_merged_by_time_ratio(text, start, end, blocks,
                                 search_ratio=0.15, max_deviation=0.25):
    """Split a merged translation based on subtitle time proportions.

    Calculates the time ratio of each subtitle line in the range, then
    finds punctuation near each target split point. Returns a list of
    split text segments on success, or *None* if no suitable split found.

    *search_ratio* — fraction of total text length used as the search
    window around each target cut position (default 0.15 = ±15%).
    *max_deviation* — maximum allowed deviation of best cut from target,
    as a fraction of total text length (default 0.25 = ±25%).
    """
    n_lines = end - start + 1
    if n_lines < 2 or not blocks or end >= len(blocks):
        return None

    # 1. Calculate durations and time ratios for each line
    durations = []
    for i in range(start, end + 1):
        t_s = _srt_time_to_seconds(blocks[i]["start"])
        t_e = _srt_time_to_seconds(blocks[i]["end"])
        durations.append(max(t_e - t_s, 0.1))
    total_dur = sum(durations)

    # 2. Compute target cut positions (cumulative time ratio × text length)
    total_len = len(text)
    if total_len < 4:
        return None  # too short to split meaningfully

    cut_targets = []
    cum = 0.0
    for i in range(n_lines - 1):
        cum += durations[i]
        target = int(total_len * cum / total_dur)
        # Clamp to reasonable range
        target = max(1, min(total_len - 1, target))
        cut_targets.append(target)

    # 3. For each target, search for best punctuation in a window
    STRONG_PUNCT = set("。！？；.!?;")
    WEAK_PUNCT = set("，、,")

    cuts = []
    for target in cut_targets:
        search_range = max(1, int(total_len * search_ratio))
        lo = max(0, target - search_range)
        hi = min(total_len, target + search_range)

        best_pos = None
        best_score = -1.0

        for pos in range(lo, hi):
            ch = text[pos]
            if ch in STRONG_PUNCT:
                dist = abs(pos - target) / search_range
                score = 3.0 - dist * 2.0
                if score > best_score:
                    best_score = score
                    best_pos = pos + 1  # cut after the punctuation
            elif ch in WEAK_PUNCT:
                dist = abs(pos - target) / search_range
                score = 1.0 - dist * 2.0
                if score > best_score:
                    best_score = score
                    best_pos = pos + 1

        if best_pos is None:
            return None

        # 4. Check deviation against total text length
        if abs(best_pos - target) / total_len > max_deviation:
            return None

        # Prevent overlapping or out-of-order cuts
        if cuts and best_pos <= cuts[-1]:
            return None
        # Don't cut at the very end (would give empty last segment)
        if best_pos >= total_len:
            return None

        cuts.append(best_pos)

    # 5. Split text at cut positions and validate
    segments = []
    prev = 0
    for cut in cuts:
        seg = text[prev:cut].strip()
        if not seg:
            return None
        segments.append(seg)
        prev = cut
    last_seg = text[prev:].strip()
    if not last_seg:
        return None
    segments.append(last_seg)

    return segments


def _fix_merge_violations(results, violations, llm_call, text_lines, blocks,
                          tgt_lang, src_lang, add_punct, glossary,
                          merge_chars_limit=None, merge_gap_limit=None,
                          mode=None, split_preset=None):
    """Post-process: resolve merge-constraint violations.

    Three-level fallback approach:

    1. **Level 1 (Time-ratio split)** — Split the existing merged translation
       by punctuation, using each subtitle's duration to determine where to
       cut.  Zero LLM cost; preserves original translation quality.
       Works for both *flexible* and *accurate* modes.  Split tightness is
       set by *split_preset* (or the module-level ``MERGE_FIX_PRESET``):
       "strict" / "lenient" → see ``_MERGE_FIX_PRESETS``.

    2. **Level 2 (Accurate re-translate)** — Group remaining violated lines
       into 2-line windows and re-translate with constraint reminders and
       the accurate-mode system prompt (allows up to 2-line merges).  Merges
       that satisfy the limits are accepted, preserving multi-line context.
       **Skipped when mode == "accurate"** — re-running accurate on the same
       lines would be redundant.

    3. **Level 3 (Single-line)** — Remaining lines re-translated individually
       with a strict no-merge prompt.  Last resort for both modes.
    """
    # Collect all line indices involved in violations
    _idx_set = set()
    for n_idx, m_idx in violations:
        for i in range(n_idx, m_idx + 1):
            if i < len(results):
                _idx_set.add(i)
    if not _idx_set:
        return results

    N = len(_idx_set)
    results = list(results)

    # ── Level 1: Time-ratio split ──────────────────────────────────
    _remaining = set(_idx_set)
    _preset = _MERGE_FIX_PRESETS.get(split_preset or MERGE_FIX_PRESET,
                                     _MERGE_FIX_PRESETS["strict"])
    for n_idx, m_idx in violations:
        if m_idx <= n_idx:
            continue
        if n_idx >= len(results) or not results[n_idx]:
            continue
        if not blocks or m_idx >= len(blocks):
            continue

        segments = _split_merged_by_time_ratio(
            results[n_idx], n_idx, m_idx, blocks,
            search_ratio=_preset["search_ratio"],
            max_deviation=_preset["max_deviation"])
        if not segments:
            continue

        print(f"    [Merge Fix] Lines {n_idx + 1}-{m_idx + 1}: "
              f"split by time ratio")
        for j, seg in enumerate(segments):
            idx = n_idx + j
            seg_pp = post_process(seg, tgt_lang, add_punct=add_punct)
            if seg_pp:
                if results[idx]:
                    print(f"      Old [{idx + 1}]: "
                          f"{results[idx][:80]}")
                print(f"      New [{idx + 1}]: {seg_pp[:80]}")
                results[idx] = seg_pp
                _remaining.discard(idx)

    # ── Level 2: Accurate-mode re-translate (flexible only) ─────────
    _level3_set = set()
    if mode == "flexible" and _remaining:
        _PARSE_RE = re.compile(
            r"\[(\d+)(?:\s*-\s*(\d+))?\]\s*"
            r"(?:\[([\d:,]+\s*-->\s*[\d:,]+)\]\s*)?"
            r"(.+)"
        )

        _level2_system = _build_system_prompt(
            tgt_lang, src_lang, add_punct, glossary,
            flexible_word_order=False, simplify_wording=False,
            number_mode=NUMBER_MODE,
            max_merge_chars=merge_chars_limit,
            max_merge_gap_seconds=merge_gap_limit,
            model=getattr(llm_call, 'model', ''),
        )

        # Group remaining consecutive indices into 2-line windows
        _remaining_sorted = sorted(_remaining)
        _level2_groups = []
        i = 0
        R = len(_remaining_sorted)
        while i < R:
            if (i + 1 < R
                    and _remaining_sorted[i + 1]
                    == _remaining_sorted[i] + 1):
                _level2_groups.append(
                    (_remaining_sorted[i], _remaining_sorted[i + 1]))
                i += 2
            else:
                _level2_groups.append(
                    (_remaining_sorted[i], _remaining_sorted[i]))
                i += 1

        print(f"\n  [Merge] {len(_remaining)} line(s) remaining after "
              f"Level 1, re-translating {len(_level2_groups)} window(s) "
              f"in accurate mode (Level 2)...")

        for gs, ge in _level2_groups:
            _range_str = (f"Lines {gs + 1}-{ge + 1}" if gs != ge
                          else f"Line {gs + 1}")
            print(f"    [Merge Fix] {_range_str}: accurate mode")
            n_lines = ge - gs + 1
            group_items = [blocks[i] if blocks else text_lines[i]
                           for i in range(gs, ge + 1)]
            user = _build_window_user_prompt(
                group_items, 0, n_lines,
                show_timecodes=bool(blocks),
            )
            response = llm_call.chat(
                _level2_system, user,
                max_tokens=get_min_tokens(
                    getattr(llm_call, 'model', ''), len(user)),
                temperature=0.1, cache_prompt=False,
            )
            if response:
                response = strip_reasoning(response)
            if not response or not response.strip():
                _level3_set.update(range(gs, ge + 1))
                continue

            # Parse LLM response
            parsed = {}
            merges = []
            for resp_line in response.split("\n"):
                resp_line = _strip_template_tokens(resp_line.strip())
                if not resp_line:
                    continue
                m = _PARSE_RE.match(resp_line)
                if not m:
                    continue
                n = int(m.group(1)) - 1
                m_n = int(m.group(2)) - 1 if m.group(2) else n
                text_val = m.group(4).strip()
                if not text_val:
                    continue
                global_n = gs + n
                global_m = min(gs + m_n, ge)
                for j in range(global_n, global_m + 1):
                    parsed[j] = None if j > global_n else text_val
                if global_m > global_n:
                    merges.append((global_n, global_m, text_val))

            # Re-check constraints on any merges the LLM produced
            bad_merges = set()
            for mr_start, mr_end, text_val in merges:
                violates = False
                if (merge_chars_limit is not None
                        and len(text_val) > merge_chars_limit):
                    violates = True
                if not violates and blocks and merge_gap_limit is not None:
                    _max_gap = 0.0
                    for _gi in range(mr_start,
                                     min(mr_end, len(blocks) - 1)):
                        _gap = (_srt_time_to_seconds(
                            blocks[_gi + 1]["start"])
                            - _srt_time_to_seconds(
                                blocks[_gi]["end"]))
                        if _gap > _max_gap:
                            _max_gap = _gap
                    if _max_gap > merge_gap_limit:
                        violates = True
                if violates:
                    bad_merges.update(range(mr_start, mr_end + 1))

            # Apply non-violating Level 2 results
            for j in range(gs, ge + 1):
                if j in bad_merges:
                    continue
                if j in parsed and parsed[j] is not None:
                    new_trans = post_process(parsed[j], tgt_lang,
                                             add_punct=add_punct)
                    if new_trans:
                        if results[j]:
                            print(f"      Old [{j + 1}]: "
                                  f"{results[j][:80]}")
                        print(f"      New [{j + 1}]: {new_trans[:80]}")
                        results[j] = new_trans
                    else:
                        bad_merges.add(j)

            # Window-completeness guard: every window line must end up as
            # either freshly produced by Level 2, or intentionally absorbed
            # by an ACCEPTED (non-violating) merge, or routed to Level 3.
            # Without this, lines the LLM omitted stay None (they were
            # absorbed by the original violating merge) and would be
            # silently dropped on rebuild.
            _produced = {j for j in range(gs, ge + 1)
                         if j in parsed and parsed[j] is not None
                         and j not in bad_merges}
            _absorbed_ok = set()
            for mr_start, mr_end, _tv in merges:
                if not bad_merges.intersection(
                        range(mr_start, mr_end + 1)):
                    _absorbed_ok.update(
                        range(mr_start + 1, mr_end + 1))
            for j in range(gs, ge + 1):
                if j not in _produced and j not in _absorbed_ok:
                    _level3_set.add(j)
    elif _remaining:
        # Original was accurate mode — Level 2 is redundant,
        # go straight to Level 3.
        _level3_set = _remaining

    # ── Level 3: Single-line re-translation (both modes) ────────────
    if _level3_set:
        print(f"\n  [Merge] {len(_level3_set)} line(s) still violating, "
              f"falling back to single-line re-translation (Level 3)...")
        _level3_system = _build_system_prompt(
            tgt_lang, src_lang, add_punct, glossary,
            flexible_word_order=False, simplify_wording=False,
            number_mode=NUMBER_MODE,
            model=getattr(llm_call, 'model', ''),
        )
        _level3_system += (
            "\n\nCRITICAL: Translate ONLY the single line provided below. "
            "Do NOT merge it with any other line — output exactly one [1] "
            "line.  Output format: [1] <translation>"
        )
        for idx in sorted(_level3_set):
            item = blocks[idx] if blocks else text_lines[idx]
            user = _build_window_user_prompt(
                [item], 0, 1, show_timecodes=False)
            response = llm_call.chat(
                _level3_system, user,
                max_tokens=get_min_tokens(
                    getattr(llm_call, 'model', ''), len(user)),
                temperature=0.1, cache_prompt=False,
            )
            if response:
                response = strip_reasoning(response)
            if not response or not response.strip():
                continue
            m = re.match(
                r"\[1(?:\s*-\s*1)?\]\s*(.+)", response.strip())
            if not m:
                continue
            new_trans = post_process(
                m.group(1).strip(), tgt_lang, add_punct=add_punct)
            if new_trans:
                print(f"    [Merge Fix] Line {idx + 1}: "
                      f"re-translated individually")
                if results[idx]:
                    print(f"      Old: {results[idx][:80]}")
                print(f"      New: {new_trans[:80]}")
                results[idx] = new_trans

    _fixed = len(_idx_set) - len(_level3_set)
    if _fixed > 0 or _level3_set:
        if _level3_set:
            print(f"  [Merge] Done — {_fixed} line(s) fixed, "
                  f"{len(_level3_set)} line(s) still violating\n")
        else:
            print(f"  [Merge] Done — all {_fixed} line(s) fixed\n")
    return results


# ── Content drift detection & fix ──────────────────────────────────────────

def _char_sim(a, b):
    """Jaccard character-set similarity between two strings.

    Defined as ``len(set(a) & set(b)) / len(set(a) | set(b))``.
    Returns 1.0 when both strings are empty.
    """
    if not a or not b:
        return 0.0
    set_a = set(a.strip())
    set_b = set(b.strip())
    if not set_a and not set_b:
        return 1.0
    inter = len(set_a & set_b)
    union = len(set_a | set_b)
    return inter / union if union else 0.0


def _detect_drift_pairs(results, text_lines, threshold=0.15):
    """Detect adjacent translation pairs where content may have drifted.

    When two adjacent translations share more characters than their source
    counterparts (gap = trans_sim - src_sim > *threshold*), the LLM may
    have copied content from one line into the other.

    Returns a sorted list of 0‑based line indices flagged for re-translation.
    """
    flagged = set()
    for i in range(len(results) - 1):
        if results[i] is None or results[i + 1] is None:
            continue
        trans_sim = _char_sim(results[i], results[i + 1])
        src_sim = _char_sim(text_lines[i], text_lines[i + 1])
        gap = trans_sim - src_sim
        if gap > threshold:
            flagged.add(i)
            flagged.add(i + 1)
            print(f"    [Drift] Lines {i + 1}–{i + 2}: "
                  f"trans_sim={trans_sim:.3f} src_sim={src_sim:.3f} "
                  f"gap={gap:.3f}")
    return sorted(flagged)


def _build_retranslate_system(tgt_lang, src_lang, add_punct, glossary, model):
    """System prompt for the shared single-line re-translation primitive."""
    system = _build_system_prompt(
        tgt_lang, src_lang, add_punct, glossary,
        flexible_word_order=False, simplify_wording=False,
        number_mode=NUMBER_MODE,
        model=model,
    )
    system += (
        "\n\nCRITICAL: Translate ONLY the single line provided below. "
        "Do NOT combine it with any other text. "
        "Output format: [1] <translation>"
    )
    return system


def _retranslate_single(results, idx, system, llm_call, text_lines, blocks,
                        tgt_lang, src_lang, add_punct, glossary, label="Fix"):
    """Re-translate a single line individually from its own source.

    The reliable repair primitive shared by overflow and drift: one line
    sent to the LLM alone (no context, no adjacent lines), parsed from
    ``[1] <translation>`` format.  ``results[idx]`` is replaced only if the
    new translation differs from the current one; returns True in that case.
    """
    if idx >= len(results) or idx >= len(text_lines):
        return False
    item = blocks[idx] if blocks else text_lines[idx]
    user = _build_window_user_prompt([item], 0, 1, show_timecodes=False)

    response = llm_call.chat(
        system, user,
        max_tokens=get_min_tokens(getattr(llm_call, 'model', ''), len(user)),
        temperature=0.1, cache_prompt=False,
    )
    if response:
        response = strip_reasoning(response)
    if not response or not response.strip():
        return False

    # Parse [1] or [1-1] format
    m = re.match(r"\[1(?:\s*-\s*1)?\]\s*(.+)", response.strip())
    if not m:
        return False

    new_trans = post_process(m.group(1).strip(), tgt_lang,
                             add_punct=add_punct)
    if not new_trans or new_trans == results[idx]:
        print(f"    [{label}] Line {idx + 1}: unchanged, keeping original")
        return False

    print(f"    [{label}] Line {idx + 1}: replaced")
    print(f"      Old: {(results[idx] or '')[:80]}")
    print(f"      New: {new_trans[:80]}")
    results[idx] = new_trans
    return True


def _fix_drift_lines(results, drift_indices, llm_call, text_lines, blocks,
                     tgt_lang, src_lang, add_punct, glossary):
    """Re-translate flagged lines individually to eliminate content drift.

    Delegates to :func:`_retranslate_single` — the same shared primitive
    used by overflow repair.  Each flagged line is sent to the LLM as a
    single-line request (no context, no adjacent lines).
    """
    results = list(results)
    system = _build_retranslate_system(
        tgt_lang, src_lang, add_punct, glossary,
        getattr(llm_call, 'model', ''),
    )
    for idx in drift_indices:
        _retranslate_single(results, idx, system, llm_call, text_lines,
                            blocks, tgt_lang, src_lang, add_punct, glossary,
                            label="Drift")
    return results


# ══════════════════════════════════════════════════════════════════════════════
#  File I/O
# ══════════════════════════════════════════════════════════════════════════════

def read_input(filepath):
    """Read an SRT or TXT file.

    Tries UTF-8-SIG first; if that fails (common on Windows with legacy
    system-encoding files), falls back to the OS locale encoding.

    Returns:
        (data, is_srt): for SRT, *data* is a list of block dicts and
        ``is_srt=True``; for TXT, *data* is a list of line strings and
        ``is_srt=False``.
    """
    try:
        with open(filepath, "r", encoding="utf-8-sig") as f:
            content = f.read()
    except UnicodeDecodeError:
        import locale
        _fallback = locale.getpreferredencoding()
        with open(filepath, "r", encoding=_fallback) as f:
            content = f.read()

    if _SRT_TIME_RE.search(content):
        blocks = parse_srt(content)
        print(f"  [Translate] Detected SRT: {len(blocks)} blocks")
        return blocks, True

    lines = [l.strip() for l in content.strip().split("\n") if l.strip()]
    print(f"  [Translate] Detected TXT: {len(lines)} lines")
    return lines, False


def write_output(stem, output_dir, texts, is_srt, blocks=None):
    """Write translated SRT and/or TXT files.

    Args:
        stem: output filename stem (without extension).
        output_dir: output directory.
        texts: translated text list.
        is_srt: whether the input was SRT.
        blocks: original SRT block dicts (only if ``is_srt``).

    Returns:
        ``(srt_path, txt_path)`` — either entry may be ``None``.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    txt_path = output_dir / f"{stem}.txt"

    if is_srt and blocks:
        srt_content = rebuild_srt(blocks, texts)
        srt_path = output_dir / f"{stem}.srt"
        with open(srt_path, "w", encoding="utf-8-sig") as f:
            f.write(srt_content)
        print(f"  [Translate] SRT saved: {srt_path}")
        # TXT gets the same content as SRT (with timestamps)
        with open(txt_path, "w", encoding="utf-8-sig") as f:
            f.write(srt_content)
        print(f"  [Translate] TXT saved: {txt_path}")
        return str(srt_path), str(txt_path)

    # Plain TXT — replace merged (None) entries with empty lines
    with open(txt_path, "w", encoding="utf-8-sig") as f:
        f.write("\n".join(t or "" for t in texts))
    print(f"  [Translate] TXT saved: {txt_path}")
    return str(txt_path), None


# ══════════════════════════════════════════════════════════════════════════════
#  High-level convenience
# ══════════════════════════════════════════════════════════════════════════════


def translate_file(input_path,
                   output_stem=None,
                   output_dir=None,
                   transl_backend="local",
                   transl_model=None,
                   api_key="",
                   base_url="",
                   gpu_layers=None,
                   tgt_lang=None,
                   tgt_lang_code=None,
                   src_lang=None,
                   add_punct=None,
                   glossary=None,
                   flexible_word_order=None,
                   simplify_wording=None,
                   number_mode=None,
                   mode="accurate",
                   max_merge_chars=None,
                   max_merge_gap_seconds=None):
    """Read a subtitle/text file, translate it, and write the output.

    High-level convenience that wraps :func:`read_input`, :func:`translate`,
    and :func:`write_output` into a single call — the caller only needs to
    pass a file path.

    Args:
        input_path: Path to input file (.srt or .txt).
        output_stem: Output filename stem (without extension).
            Auto-generated from input filename if not given.
        output_dir: Output directory. Defaults to ``output/`` under project
            root.
        tgt_lang_code: Language code used in the auto-generated output stem
            (default: ``TARGET_LANG_CODE`` module constant).
        max_merge_chars, max_merge_gap_seconds, …: Passed through to
            :func:`translate`.
        transl_backend, transl_model, …: Passed through to :func:`translate`.

    Returns:
        ``(srt_path, txt_path)`` — either may be ``None`` if the format
        doesn't produce that file type. Both ``None`` on critical failure.
    """
    # ── Resolve language parameters (CLI > config > defaults) ──────────
    tgt_lang, tgt_lang_code, src_lang = _resolve_language_params(
        tgt_lang, tgt_lang_code, src_lang,
    )

    # ── Read input ─────────────────────────────────────────────────────
    texts_or_blocks, is_srt = read_input(input_path)

    if is_srt:
        text_lines = [b["text"] for b in texts_or_blocks]
    else:
        text_lines = texts_or_blocks

    if not text_lines:
        print(f"[ERR] No text found in {input_path}")
        return None, None

    # ── Resolve output path ────────────────────────────────────────────
    lang_code = tgt_lang_code
    p = Path(input_path)
    if output_stem is None:
        stem = p.stem
        # Strip any previous language suffix to avoid double suffixes
        for code in (lang_code, lang_code.lower()):
            if stem.endswith(f"_{code}"):
                stem = stem[:-(len(code) + 1)]
                break
        stem = f"{stem}_{lang_code}"
    else:
        stem = output_stem

    if output_dir is None:
        output_dir = str(BASE_DIR / "output")

    # ── Translate ──────────────────────────────────────────────────────
    result = translate(
        texts_or_blocks,
        transl_backend=transl_backend,
        transl_model=transl_model,
        api_key=api_key,
        base_url=base_url,
        gpu_layers=gpu_layers,
        tgt_lang=tgt_lang,
        src_lang=src_lang,
        add_punct=add_punct,
        glossary=glossary,
        flexible_word_order=flexible_word_order,
        simplify_wording=simplify_wording,
        number_mode=number_mode,
        mode=mode,
        max_merge_chars=max_merge_chars,
        max_merge_gap_seconds=max_merge_gap_seconds,
    )
    if result is None:
        return None, None

    # ── Write output ───────────────────────────────────────────────────
    return write_output(stem, output_dir, result,
                        is_srt=is_srt,
                        blocks=texts_or_blocks if is_srt else None)


# ══════════════════════════════════════════════════════════════════════════════
#  CLI
# ══════════════════════════════════════════════════════════════════════════════

def build_parser():
    parser = argparse.ArgumentParser(
        description="Translate subtitle / text files using an LLM",
    )
    parser.add_argument("-i", "--input", default=None,
                        help="Input file (.srt or .txt)")
    parser.add_argument("-o", "--output", default=None,
                        help="Output file path "
                             "(default: output/<input_stem>_<lang_code>.srt/.txt)")
    parser.add_argument("-tgt_lang", default=None,
                        help=f"Target language name (default: {TARGET_LANG})")
    parser.add_argument("-tgt_lang_code", default=None,
                        help=f"Language code for filenames (default: {TARGET_LANG_CODE})")
    parser.add_argument("-src_lang", default=None,
                        help=f"Source language name (default: {SOURCE_LANG}) "
                             "(only English supported for now)")
    parser.add_argument("-transl_backend", default="local",
                        choices=BACKEND_CHOICES,
                        help=f"Translation backend: {', '.join(BACKEND_CHOICES)} "
                             f"(default: local)")
    parser.add_argument("-mode", default="accurate",
                        choices=["accurate", "flexible"],
                        help="Translation mode: accurate (sliding-window, "
                             "no timecodes) or flexible (larger windows, "
                             "timecode-aware, for online APIs). "
                             "(default: accurate)")
    parser.add_argument("-transl_model", default=None,
                        help="Model name for the selected backend "
                             "(e.g. deepseek-flash, gpt-6.1-terra, "
                             "qwen3.8-max, gemini-3.8-flash, "
                             "claude-opus-5-5; "
                             "default: per-backend default)")
    parser.add_argument("-gpu_layers", "-gpu-layers", type=int, default=None,
                        help="Number of local LLM layers to offload to GPU "
                             "(default: auto-detect based on VRAM; 0 = CPU only)")
    parser.add_argument("-max_merge_chars", type=int, default=None,
                        help="Maximum characters in a merged translation "
                             "output (CJK characters count as 1 each). "
                             "Lines merged by the LLM that exceed this length "
                             "will be re-translated individually. "
                             "(default: no limit)")
    parser.add_argument("-max_merge_gap", type=float, default=None,
                        help="Maximum time gap (seconds) between consecutive "
                             "subtitle lines in a merged group (not the group's "
                             "total span). Merges with a larger inter-line gap "
                             "are rejected and the lines re-translated "
                             "individually. Applies to timecoded input only. "
                             "(default: no limit)")
    return parser


def main():
    parser = build_parser()
    args = parser.parse_args()

    # ── Check input argument ──────────────────────────────────────────
    if not args.input:
        print()
        print(f"  python {Path(__file__).name} -i <input> [options]")
        print()
        print("Examples:")
        print(f"  python {Path(__file__).name} -i output/input.txt")
        print(f"  python {Path(__file__).name} -i output/input.txt "
              "-tgt_lang Japanese -tgt_lang_code JP")
        print(f"  python {Path(__file__).name} -i output/input.srt")
        print(f"  python {Path(__file__).name} -i output/input.txt "
              "-o D:/output/lecture_CN.srt")
        print()
        print("For details: use -h or --help")
        print()
        sys.exit(1)

    # ── Resolve language ──────────────────────────────────────────────
    tgt_lang, tgt_code, src_lang = _resolve_language_params(
        args.tgt_lang, args.tgt_lang_code, args.src_lang,
    )

    print("=" * 55)
    print(f"  Translate: {src_lang} → {tgt_lang} ({tgt_code})")
    print(f"  Mode:      {args.mode}")
    print("=" * 55)

    input_path = Path(args.input)
    if not input_path.exists():
        print(f"[ERR] Input not found: {input_path}")
        sys.exit(1)

    # ── Resolve output path ───────────────────────────────────────────
    if args.output:
        output_path = Path(args.output)
        output_dir = str(output_path.parent.resolve())
        stem = output_path.with_suffix("").name
    else:
        output_dir = None
        stem = None

    print(f"  Input:  {input_path}")
    print()

    # ── Resolve backend ───────────────────────────────────────────────
    backend = args.transl_backend
    model = args.transl_model or ("phi-4" if backend == "local" else None)
    print(f"  Backend: {backend}  Model: {model or 'default'}")

    _api_cfg = load_api_config()
    _api_key = api_key_for_backend(backend, _api_cfg)
    _api_base = _api_cfg.get("api_base_url", "")

    srt_result, txt_result = translate_file(
        str(input_path),
        output_stem=stem,
        output_dir=output_dir,
        transl_backend=backend,
        transl_model=model,
        api_key=_api_key,
        base_url=_api_base,
        gpu_layers=args.gpu_layers,
        tgt_lang=tgt_lang,
        tgt_lang_code=tgt_code,
        src_lang=src_lang,
        add_punct=ADD_PUNCTUATION,
        glossary=GLOSSARY,
        number_mode=NUMBER_MODE,
        mode=args.mode,
        max_merge_chars=args.max_merge_chars,
        max_merge_gap_seconds=args.max_merge_gap,
    )
    if srt_result is None and txt_result is None:
        print("[ERR] Translation failed")
        sys.exit(1)

    print()
    print("=" * 55)
    print("  [OK] Translation complete!")
    print("=" * 55)


if __name__ == "__main__":
    main()
