"""Cache word-level data as JSON for re-split debugging.

The cache stores the ASR + alignment output together with a ``meta`` block so a
run can tell whether the words were produced with the same upstream settings
(e.g. speech-gated gain).  Caches written before the metadata existed are plain
JSON lists; :func:`load_words_cache` still reads them, and
:func:`load_words_cache_meta` reports ``None`` for them (treated as stale by
the caller).
"""

import json


def save_words_cache(all_words, cache_path, meta=None):
    """Persist extracted word data as JSON, optionally with metadata."""
    payload = all_words if meta is None else {"meta": meta, "words": all_words}
    with open(cache_path, 'w', encoding='utf-8') as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)


def load_words_cache(cache_path):
    """Load previously cached word data (legacy list or ``{meta, words}``)."""
    with open(cache_path, 'r', encoding='utf-8') as f:
        data = json.load(f)
    if isinstance(data, dict) and "words" in data:
        return data["words"]
    return data


def load_words_cache_meta(cache_path):
    """Return the cache's ``meta`` dict, or ``None`` for legacy caches."""
    try:
        with open(cache_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
    except (OSError, ValueError):
        return None
    if isinstance(data, dict):
        return data.get("meta")
    return None
