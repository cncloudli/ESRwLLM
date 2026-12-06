# -*- coding: utf-8 -*-
"""Verbalise numeric tokens before Wav2Vec2 alignment, then collapse them back.

Why
---
Wav2Vec2's CTC dictionary has no digit characters.  ``whisperx.align`` keeps
unknown characters as *wildcards* and builds a synthetic emission column from
``max(non-blank score)`` at every frame — i.e. a token that can be emitted
almost anywhere at almost no cost.  When the transcript contains a number
(``256``), the forced-alignment path can therefore consume those characters
"for free" and finish the sentence early; every word after the number is then
compressed into the audio before it.

Observed symptom (Serum 2 video):

    "… I think, up to 256 frames in a wavetable."   0.386–28.190 window
    -> "wavetable." ended at 25.548, 2.4 s before the speech
       ("frames in a wavetable" is spoken 26.3–28.0)

    "We go up to 256."                              62.5–65.15 window
    -> "256." ended at 64.134, cutting the final "six" (~64.2–64.8)

Aligning the same audio with the number spelled out ("two hundred and fifty
six") puts every word back on its real speech (26.31–28.07 and 64.51–64.83),
with no other change to the pipeline.

What this module does
---------------------
* :func:`expand_numbers` rewrites a segment's text for alignment only:
  ``256`` -> ``two hundred and fifty six``.  It returns an owner map from
  expanded word index back to the original token index.
* :func:`collapse_numbers` merges the aligned words of one number back into
  the original token (first start, last end, mean score), so the SRT keeps
  ``256`` and its punctuation.

Expansion is deliberately conservative: only tokens whose numeric core is
surrounded by ordinary punctuation (or a short ``%``/``s``/ordinal suffix) are
rewritten.  Anything else (``MP3``, ``$20``, hyphen ranges) is left untouched.
"""

import re

_UNITS = ("zero one two three four five six seven eight nine ten eleven twelve "
          "thirteen fourteen fifteen sixteen seventeen eighteen nineteen").split()
_TENS = ("", "", "twenty", "thirty", "forty", "fifty", "sixty", "seventy",
         "eighty", "ninety")

# Ordinals that are not formed by appending "th".
_ORDINAL_IRREGULAR = {
    "one": "first", "two": "second", "three": "third", "five": "fifth",
    "eight": "eighth", "nine": "ninth", "twelve": "twelfth",
}

# Numeric token: optional punctuation, integer part (with thousands
# separators), optional decimal fraction, optional suffix, optional
# punctuation.  The surrounding punctuation is only used to *recognise* the
# token — it is not carried into the spoken form, because the collapse step
# restores the original token text anyway.
_NUM_RE = re.compile(
    r"^(?P<pre>[^\w\[]*)"
    r"(?P<num>\d{1,3}(?:,\d{3})+|\d+)"
    r"(?P<dec>\.\d+)?"
    r"(?P<suf>%|st|nd|rd|th|s)?"
    r"(?P<post>[^\w]*)$",
    re.IGNORECASE,
)

# Short alphanumeric forms such as "3D", "4K", "5G".
_MIXED_RE = re.compile(
    r"^(?P<pre>[^\w]*)"
    r"(?P<num>\d{1,2})"
    r"(?P<tail>[A-Za-z]{1,2})"
    r"(?P<post>[^\w]*)$",
)

_ORD_SUFFIX_RE = re.compile(r"(st|nd|rd|th)$", re.IGNORECASE)


def _cardinal(n):
    """Spoken words for a non-negative integer (British "and" style)."""
    if n < 0:
        raise ValueError("negative numbers are not supported")
    if n < 20:
        return [_UNITS[n]]
    if n < 100:
        tens, unit = divmod(n, 10)
        return [_TENS[tens]] if unit == 0 else [_TENS[tens], _UNITS[unit]]
    if n < 1000:
        hundreds, rest = divmod(n, 100)
        words = [_UNITS[hundreds], "hundred"]
        if rest:
            words += ["and"] + _cardinal(rest)
        return words
    for divisor, name in ((10 ** 9, "billion"), (10 ** 6, "million"),
                          (1000, "thousand")):
        if n >= divisor:
            high, rest = divmod(n, divisor)
            words = _cardinal(high) + [name]
            if rest:
                words += _cardinal(rest)
            return words
    return [_UNITS[int(c)] for c in str(n)]


def _year_words(n):
    """Spoken form for 1900–2099 (years and decades), or ``None``."""
    if 2000 <= n < 2010:
        return ["two", "thousand"] + (_cardinal(n - 2000) if n > 2000 else [])
    if 2010 <= n < 2100:
        return ["twenty"] + _cardinal(n - 2000)
    if n == 1900:
        return ["nineteen", "hundred"]
    if 1900 < n < 2000:
        return ["nineteen"] + _cardinal(n - 1900)
    return None


def _to_ordinal(words):
    """Turn a cardinal word list into its ordinal form."""
    if not words:
        return words
    last = words[-1]
    if last in _ORDINAL_IRREGULAR:
        words[-1] = _ORDINAL_IRREGULAR[last]
    elif last.endswith("y"):
        words[-1] = last[:-1] + "ieth"
    else:
        words[-1] = last + "th"
    return words


def _to_plural(words):
    """Turn a cardinal word list into a plural noun form ("eighties")."""
    if not words:
        return words
    last = words[-1]
    if last.endswith("y"):
        words[-1] = last[:-1] + "ies"
    elif last.endswith("x") or last.endswith("s"):
        words[-1] = last + "es"
    else:
        words[-1] = last + "s"
    return words


def _digit_words(digits):
    return [_UNITS[int(c)] for c in digits]


def spoken_number(token):
    """Spoken words for one whitespace-delimited token, or ``None``.

    ``None`` means the token has no numeric core this module can verbalise;
    the caller keeps the original token for alignment.
    """
    if not any(ch.isdigit() for ch in token):
        return None

    m = _NUM_RE.match(token)
    if m:
        digits = m.group("num").replace(",", "")
        if len(digits) > 1 and digits.startswith("0"):
            # "007" is read digit by digit.
            words = _digit_words(digits)
        else:
            try:
                value = int(digits)
            except ValueError:  # pragma: no cover - regex guarantees digits
                return None
            words = _year_words(value) or _cardinal(value)

        if m.group("dec"):
            words = words + ["point"] + _digit_words(m.group("dec")[1:])

        suffix = (m.group("suf") or "").lower()
        if suffix == "%":
            words = words + ["percent"]
        elif suffix in ("st", "nd", "rd", "th"):
            words = _to_ordinal(words)
        elif suffix == "s":
            if m.group("dec"):
                return None       # "1.5s" is not spoken as a plural noun
            words = _to_plural(words)
        return words

    m = _MIXED_RE.match(token)
    if m:
        return _cardinal(int(m.group("num"))) + [m.group("tail").lower()]

    return None


def expand_numbers(text):
    """Verbalise numbers for alignment.

    Returns ``(alignment_text, plan)``.  ``plan`` is ``None`` when the text
    contains no expandable number; otherwise it is a dict with:

    * ``orig``  — non-empty original tokens, in order;
    * ``owner`` — for every token of ``alignment_text``, the index in
      ``orig`` it belongs to.

    Whitespace handling matches ``whisperx.align`` (``text.split(" ")`` with
    empty tokens dropped), so the word counts line up exactly.
    """
    tokens = [t for t in text.split(" ") if t]
    expanded, owner, orig = [], [], []
    changed = False
    for token in tokens:
        words = spoken_number(token)
        if words is None:
            words = [token]
        else:
            changed = True
        index = len(orig)
        orig.append(token)
        for word in words:
            expanded.append(word)
            owner.append(index)
    if not changed:
        return text, None
    return " ".join(expanded), {"orig": orig, "owner": owner}


def collapse_numbers(subsegments, plan):
    """Merge each verbalised number back into its original token.

    ``subsegments`` is ``whisperx.align(...)["segments"]`` (already split at
    sentence boundaries, in order).  Returns a new list of subsegments, or
    ``None`` when the word counts do not line up with ``plan`` — the caller
    should then fall back to aligning the original text.
    """
    owner = plan["owner"]
    orig = plan["orig"]
    cursor = 0
    out = []
    for sub in subsegments:
        words = list(sub.get("words") or [])
        if cursor + len(words) > len(owner):
            return None
        merged = []
        i = 0
        while i < len(words):
            group = owner[cursor + i]
            j = i
            while j + 1 < len(words) and owner[cursor + j + 1] == group:
                j += 1
            if j > i:
                item = dict(words[i])
                item["word"] = orig[group]
                end = words[j].get("end")
                if end is not None:
                    item["end"] = end
                scores = [w.get("score") for w in words[i:j + 1]
                          if w.get("score") is not None]
                if scores:
                    item["score"] = sum(scores) / len(scores)
                merged.append(item)
            else:
                merged.append(words[i])
            i = j + 1
        cursor += len(words)
        new_sub = dict(sub)
        new_sub["words"] = merged
        new_sub["text"] = " ".join(w.get("word", "") for w in merged)
        out.append(new_sub)
    if cursor != len(owner):
        return None
    return out
