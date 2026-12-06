"""
Sentence segmentation via LLM punctuation restoration.

Uses :mod:`tools.llm_call` to add missing punctuation and split ASR output
into well-formed subtitle segments.

Architecture (10 phases):
  1-3. Rule-based: split at native .?!, mark overlength groups, merge into blocks
  4. LLM punctuation infill + character diff -> new .?! breaks
  5. Build segments from native + new breaks (each keeps its global ws/we range)
  6. Comma forced split (clause commas only; every segment with >=2 words)
  7. Conjunction split (rules for but/so/or/and+clause starter; the LLM is
     asked only about ambiguous "and"/"so"/"or" positions)
  8. Split: LLM run-on repunctuation (recursive), then pause split (cut any
     cue that bridges an internal silence longer than PAUSE_SPLIT)
  9. Merge: (A) conjunction-fragment merge (LLM, batched);
     (B) orphan cue merge (cue shorter than MIN_DISPLAY glued to the next)
  10. Emergency split (words / chars / duration: comma -> conjunction ->
      midpoint), then near-duplicate dedup
"""

import os, re, subprocess, time, atexit
import sys
from pathlib import Path

from tools.non_split_bigrams import would_break_phrase
from tools.llm_call import create_llm_call, clean_llm_output, NO_PROXY
from tools.extract import sanitize_word_timings
from tools.format import MIN_CUE_DUR
from tools.seg_rules import (
    _comma_split, _conjunction_split, _find_ambiguous_conjunctions,
    _is_list_comma, _CLAUSE_STARTERS,
)
from tools.seg_diff import _find_new_breaks, _find_new_commas

# ── PyInstaller-aware paths ──────────────────────────────────────────────────
# ``_APP_DIR`` points to where user data (models/, input/, output/) lives.
# ``_BUNDLE_DIR`` points to where bundled internal files (tools/llama/) live.
# In dev mode both are the project root; in packaged mode they diverge.
if getattr(sys, "frozen", False):
    _APP_DIR = str(Path(sys.executable).parent.resolve())
    _internal = Path(sys.executable).parent / "_internal"
    if _internal.is_dir():
        _BUNDLE_DIR = str(_internal)
    elif hasattr(sys, "_MEIPASS"):
        _BUNDLE_DIR = sys._MEIPASS
    else:
        _BUNDLE_DIR = _APP_DIR
else:
    _BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    _APP_DIR = _BASE_DIR
    _BUNDLE_DIR = _BASE_DIR

LLAMA_SERVER = os.path.join(_BUNDLE_DIR, "tools", "llama", "llama-server.exe")


# ══════════════════════════════════════════════════════════════════════════════
#  Fragile trailing words
# ══════════════════════════════════════════════════════════════════════════════

FRAGILE_TRAILING = frozenset({
    # Articles & determiners
    'the', 'a', 'an',
    # Demonstratives
    'this', 'that', 'these', 'those', 'same',
    # Possessives
    'my', 'your', 'his', 'her', 'its', 'our', 'their',
    # Modals
    'will', 'would', 'can', 'could', 'shall', 'should',
    'may', 'might', 'must',
    # To-be verbs
    'is', 'am', 'are', 'was', 'were', 'been', 'being',
    # Perfect/have auxiliaries
    'have', 'has', 'had',
    # Do-support
    'do', 'does', 'did',
    # Prepositions
    'in', 'on', 'at', 'for', 'with', 'by', 'from', 'of', 'about',
    'to', 'into', 'through', 'during', 'without', 'between',
    'under', 'over', 'before', 'after', 'above', 'below',
    'upon', 'onto', 'against', 'among', 'beside',
    'beneath', 'underneath', 'around', 'behind', 'along',
    'across', 'toward', 'towards', 'throughout',
    'inside', 'outside', 'via', 'per', 'near',
    'despite', 'within', 'unlike', 'versus',
    # Subordinating conjunctions
    'if', 'when', 'while', 'because', 'although', 'since',
    'unless', 'though', 'whereas', 'how',
    'as', 'once', 'until',
    # Relative pronouns
    'which', 'who', 'whom', 'whose', 'where',
    # Coordinating conjunctions
    'and', 'but', 'or', 'so', 'nor', 'yet',
    # Bare adverbs (modify the next verb)
    'just', 'almost', 'nearly', 'really', 'barely', 'hardly',
    'merely', 'simply', 'quite', 'virtually', 'essentially',
    'practically', 'roughly', 'approximately',
    'already', 'also', 'still',
    # Fixed constructions
    'going',  # be going to — split at "going" breaks the future-construction
    # Negatives / qualifiers
    'no', 'not', 'even', 'too', 'very', 'rather', 'only',
    # Quantifiers
    'some', 'any', 'many', 'much', 'more', 'most', 'few',
    'several', 'each', 'every', 'both', 'all',
    # Determiners / indefinite adjectives
    'such',
})

# Pre-compiled regex: does text end with a FRAGILE_TRAILING word?
_FRAGILE_RE = re.compile(
    r'\b(' + '|'.join(
        re.escape(w)
        for w in sorted(FRAGILE_TRAILING, key=len, reverse=True)
    ) + r')\s*$',
    re.I,
)


# ══════════════════════════════════════════════════════════════════════════════
#  Group-by-punctuation
# ══════════════════════════════════════════════════════════════════════════════


def _build_groups(words):
    """Split word indices at native .?! boundaries.

    Each group ends with (inclusive) a word whose stripped text
    carries native sentence-ending punctuation (. ? !).
    Groups with no .?! at all are kept as one unit.
    """
    groups = []
    start = 0
    for i, w in enumerate(words):
        if w["text"].rstrip().endswith(('.', '?', '!')):
            groups.append((start, i + 1))
            start = i + 1
    if start < len(words):
        groups.append((start, len(words)))
    return groups


# ══════════════════════════════════════════════════════════════════════════════
#  Block splitting — prevent overlength blocks
# ══════════════════════════════════════════════════════════════════════════════


def _joined_chars(ws):
    """Characters in the joined text of a word slice (single spaces included).

    Every character-limit check uses this one definition so that Phase 2, the
    block splitter, Phases 6/7/8/10 and ``_finalize_segments`` all measure the
    same thing: ``len(" ".join(word texts))``, matching ``seg["text"]``.
    """
    return len(" ".join(w["text"].strip() for w in ws).strip())


def _split_block(block_groups, words, max_block_words, max_block_chars):
    """Recursively split a block at group boundaries if it exceeds limits.

    A block is a list of consecutive long-group ranges ``[(start,end), ...]``.
    Splitting only happens at existing group boundaries — sentences are never
    cut mid-clause.

    Every candidate boundary is scored by ``max(left_words, right_words)``
    and the minimum wins (for equal-sized groups that is the middle; the
    parity of the group count plays no role).
    Single-group blocks that still exceed limits are left as-is (can't split
    without breaking a sentence).

    Returns:
        list of sub-block group lists.
    """
    total_words = sum(ge - gs for gs, ge in block_groups)
    total_chars = _joined_chars(
        [words[j] for gs, ge in block_groups for j in range(gs, ge)]
    )

    if total_words <= max_block_words and total_chars <= max_block_chars:
        return [block_groups]

    # Single group — cannot split further
    if len(block_groups) <= 1:
        return [block_groups]

    # Find the split point that minimises max(left_words, right_words)
    n = len(block_groups)
    best_mid = 1
    best_max = float("inf")
    for mid in range(1, n):
        left_words = sum(ge - gs for gs, ge in block_groups[:mid])
        right_words = sum(ge - gs for gs, ge in block_groups[mid:])
        this_max = left_words if left_words > right_words else right_words
        if this_max < best_max:
            best_max = this_max
            best_mid = mid

    result = []
    for sub in (block_groups[:best_mid], block_groups[best_mid:]):
        result.extend(_split_block(sub, words, max_block_words, max_block_chars))
    return result


# ══════════════════════════════════════════════════════════════════════════════
#  Context resolution for long-group blocks
# ══════════════════════════════════════════════════════════════════════════════


def _find_context(block_groups, sorted_groups, long_group_set,
                  max_context_words=None):
    """Find the immediately adjacent groups before / after *block_groups*.

    If the adjacent group is a **short** group (not in *long_group_set*),
    it is returned whole — a complete sentence works best as context.

    If the adjacent group is a **long** group, it is truncated to
    *max_context_words* from the edge (``…N words before the block`` /
    ``first N words after the block``).  This keeps context focused
    on the boundary rather than overwhelming the LLM with far-away content.

    For unsplit blocks the adjacent groups are short groups (blocks are
    built from consecutive long groups separated by short groups), so this
    behaves identically to the original logic.  For split sub-blocks
    the inner sides fall back to truncated long groups from sibling
    sub-blocks, giving the LLM the information it needs about *what comes
    next* without the full content of the next sub-block.

    Args:
        block_groups: list of ``(start, end)`` for consecutive long groups.
        sorted_groups: sorted list of ALL ``(start, end)`` group ranges.
        long_group_set: set of ``(start, end)`` for overlength groups.
        max_context_words: max words to take from a long-group fallback
            (should match the short-group word limit).

    Returns:
        ``(left_start, left_end) or None``, ``(right_start, right_end) or None``.
    """
    block_start = block_groups[0][0]
    block_end = block_groups[-1][1]

    # Nearest group before the block (any type — short or long).
    left_adj = None
    # Nearest group after the block (any type — short or long).
    right_adj = None

    for gs, ge in sorted_groups:
        if ge <= block_start:
            left_adj = (gs, ge)          # keeps overwriting → closest
        if gs >= block_end and right_adj is None:
            right_adj = (gs, ge)

    left_ctx = None
    if left_adj is not None:
        if (left_adj[0], left_adj[1]) not in long_group_set:
            left_ctx = left_adj           # short group → use whole
        elif max_context_words:
            ctx_start = max(left_adj[1] - max_context_words, left_adj[0])
            left_ctx = (ctx_start, left_adj[1])

    right_ctx = None
    if right_adj is not None:
        if (right_adj[0], right_adj[1]) not in long_group_set:
            right_ctx = right_adj          # short group → use whole
        elif max_context_words:
            ctx_end = min(right_adj[0] + max_context_words, right_adj[1])
            right_ctx = (right_adj[0], ctx_end)

    return left_ctx, right_ctx


# ══════════════════════════════════════════════════════════════════════════════
#  LLM interaction helpers
# ══════════════════════════════════════════════════════════════════════════════


def _llm(llm_call, text, left_context=None, right_context=None, max_retries=2,
         system_override=None):
    """Send text to LLM for punctuation, with optional surrounding context.

    The system prompt tells the LLM to preserve existing punctuation
    and only add missing commas/sentence-ending marks.
    When *left_context* or *right_context* is provided,
    it is embedded in the system prompt as read-only information
    so the LLM can make better break-point decisions without modifying surrounding sentences.

    Pass *system_override* to replace the entire default system prompt
    (used by Phase 8 for targeted run-on sentence re-punctuation).

    Args:
        llm_call: an :class:`tools.llm_call.LLMCall` instance.
        text: the main text to punctuate (within the writable block).
        left_context: preceding sentence (read-only, for context).
        right_context: following sentence (read-only, for context).
        max_retries: number of LLM retries on failure.
        system_override: if provided, use this as the full system prompt
                         instead of the default one.

    Returns:
        Punctuated text string, or None after exhausting retries.
    """
    if system_override:
        system = system_override
    else:
        system = (
            "Fix punctuation in the ASR transcript below. Keep existing "
            "punctuation that is correct, but ADD missing commas and "
            "sentence-ending punctuation (. ? !) wherever natural reading "
            "requires them — especially periods between complete thoughts.\n"
            "\n"
            "⚠ WARNING: When items are listed as \"X and Y and Z\", the "
            "'and's are list-internal connectors. Do NOT add periods at "
            "them. Only split at 'and'/'but'/'or' if both sides are clear "
            "independent clauses with their own subjects and verbs.\n"
            "\n"
            "⚠ CRITICAL: NEVER add a period after a bare adverb like "
            "'just', 'almost', 'nearly', 'really', 'barely', 'hardly', "
            "'merely', 'simply', 'quite', 'virtually', 'essentially', "
            "'practically', 'roughly', 'approximately'. These adverbs "
            "modify the next verb and the sentence is NOT complete. "
            "Example: \"It's less intense and it just\" → DO NOT add a "
            "period after \"just\" because it needs a verb.\n"
            "\n"
        )
        if left_context or right_context:
            system += (
                "For context only — the following sentences surround the "
                "text you need to punctuate. Use them to determine natural "
                "break points, but do NOT modify them.\n"
            )
            if left_context:
                system += f"PRECEDING (read-only context): \"{left_context}\"\n"
            if right_context:
                system += f"FOLLOWING (read-only context): \"{right_context}\"\n"
            system += "\nNow punctuate the MAIN TEXT below.\n"

        system += (
            "Never change wording. Never add explanations or meta-commentary. "
            "Output ONLY the punctuated text."
        )

    max_tokens = max(64, len(text) // 4 + 30)
    retry_delays = [5, 15, 30]
    for attempt in range(max(max_retries + 1, 1)):
        response = llm_call.chat(
            system=system, user=text,
            max_tokens=max_tokens, temperature=0, cache_prompt=True,
        )
        if response and response.strip():
            return clean_llm_output(response)
        if attempt < max_retries:
            delay = retry_delays[attempt] if attempt < len(retry_delays) else retry_delays[-1]
            reason = "LLM call failed" if response is None else "Empty response"
            print(f"    [WARN] {reason}, retrying in {delay}s "
                  f"({attempt + 1}/{max_retries})...", flush=True)
            time.sleep(delay)
    return None


def _classify_conjunctions(llm_call, text, con_positions, seg_words):
    """Ask the LLM which conjunction positions connect two complete clauses.

    Works for ``and``, ``so``, and ``or``.
    Each position is shown with the actual word
    so the LLM can decide based on context
    whether it introduces a new independent clause (YES) or connects list items / modifies an adverb (NO).

    Uses a simple yes/no prompt per batch of positions within one text.
    At temperature=0 the LLM should output a clean comma-separated list of YES/NO tokens.

    Args:
        llm_call: an :class:`tools.llm_call.LLMCall` instance.
        text: the full text of the segment (string).
        con_positions: list of 1-based word indices to classify.
        seg_words: the segment's word-dict list (from which the actual
                   word text is extracted).

    Returns:
        list of bool in the same order as *con_positions*, or None on
        failure.
    """
    if not con_positions:
        return None

    items = "\n".join(
        f"  '{seg_words[p - 1]['text'].rstrip(',.').lower()}' at word position {p}"
        for p in con_positions
    )
    system = (
        "Is each word below connecting two complete clauses (each with "
        "its own subject and verb)? Answer ONLY with a comma-separated "
        'list of YES or NO, e.g. "YES, NO, YES".'
    )
    user = f"Text: \"{text}\"\n{items}"
    max_tokens = max(24, len(con_positions) * 8)
    retry_delays = [5, 15, 30]
    for attempt in range(3):
        response = llm_call.chat(
            system=system, user=user,
            max_tokens=max_tokens, temperature=0, cache_prompt=True,
        )
        if response and response.strip():
            raw = response
            tokens = [t.strip().upper().rstrip(".,!?")
                      for t in raw.replace(",", " ").split()]
            results = [t == "YES" for t in tokens if t in ("YES", "NO")]
            if len(results) == len(con_positions):
                return results
            # Fallback: line-by-line scan
            results = []
            for line in raw.replace(",", "\n").split("\n"):
                uline = line.strip().upper()
                if uline == "YES":
                    results.append(True)
                elif uline == "NO":
                    results.append(False)
            if len(results) == len(con_positions):
                return results
            # Model may repeat responses (e.g. "NO,NO,NO,NO," for one position).
            # Truncate extra results or pad missing ones.
            if len(results) > len(con_positions):
                return results[:len(con_positions)]
            if len(results) > 0:
                results.extend([False] * (len(con_positions) - len(results)))
                return results
        if attempt < len(retry_delays) - 1:
            delay = retry_delays[attempt]
            reason = "LLM call failed" if response is None else "Empty/malformed response"
            print(f"    [WARN] {reason}, retrying in {delay}s "
                  f"({attempt + 1}/3)...", flush=True)
            time.sleep(delay)
    return None


# Phase 9 sends one request per batch.  The local llama-server runs with
# -c 4096, and ~20 pairs cost ~850 prompt tokens; one request for all
# candidates (150+) overflowed the context and silently disabled the phase.
_P9_BATCH_SIZE = 20
_P9_MAX_TOKENS = 96
# Never merge a fragment that starts after a pause: a subtitle must not stay
# on screen across silence (Phase 9 has no other timing guard).
_P9_MAX_MERGE_GAP = 0.8

# Split a cue at any internal silence longer than this (seconds).  Phase 8
# will not cut a short tail off a long segment (min_words), so a 21 s cue with
# 16 s of silence was possible.
PAUSE_SPLIT = 1.5


def _conj_merge_allowed(prev_seg, frag_seg, merged_words, merged_chars,
                        max_words, max_chars, max_gap=_P9_MAX_MERGE_GAP):
    """True when a conjunction fragment can be merged into the previous cue.

    Besides the size limits, the merge must not bridge a pause: gluing a
    fragment spoken several seconds later keeps the previous cue on screen
    through the whole silence.
    """
    if merged_words > max_words or merged_chars > max_chars:
        return False
    prev_end = prev_seg.get("end")
    frag_start = frag_seg.get("start")
    if (prev_end is not None and frag_start is not None
            and frag_start - prev_end > max_gap):
        return False
    return True


def _locate_words(seg, words, tol=0.05):
    """Return ``(ws, we)`` word indices covered by *seg*, or ``(None, None)``.

    Segments carry the first word's start and the last word's end, so an exact
    match is the normal path; the fallbacks tolerate a rounded timestamp.
    """
    start, end = seg.get("start"), seg.get("end")
    if start is None or end is None or not words:
        return None, None

    ws = None
    for i, w in enumerate(words):
        if abs(w["start"] - start) < tol:
            ws = i
            break
    if ws is None:
        for i, w in enumerate(words):
            if w["start"] >= start - tol:
                ws = i
                break
    if ws is None:
        return None, None

    we = None
    for i in range(len(words) - 1, ws - 1, -1):
        if abs(words[i]["end"] - end) < tol:
            we = i + 1
            break
    if we is None:
        we = ws
        while we < len(words) and words[we]["end"] <= end + tol:
            we += 1
    if we <= ws:
        return None, None
    return ws, we


def _pause_split(segments, words, threshold=PAUSE_SPLIT):
    """Split cues that contain a silence longer than *threshold*.

    Returns ``(new_segments, n_split)``.  Segments carry their global word
    index range, so each part keeps the exact words it covers and the text is
    preserved.
    """
    out = []
    n_split = 0
    for seg in segments:
        ws, we = seg.get("ws"), seg.get("we")
        if ws is None or we is None:
            ws, we = _locate_words(seg, words)
        if ws is None:
            out.append(seg)
            continue

        span = words[ws:we]
        cuts = [0]
        for i in range(len(span) - 1):
            if span[i + 1]["start"] - span[i]["end"] > threshold:
                cuts.append(i + 1)
        if len(cuts) == 1:
            out.append(seg)
            continue
        cuts.append(len(span))
        for a, b in zip(cuts, cuts[1:]):
            part = span[a:b]
            text = " ".join(w["text"].strip() for w in part).strip()
            if not text:
                continue
            out.append({"text": text,
                        "ws": ws + a, "we": ws + b,
                        "start": part[0]["start"],
                        "end": part[-1]["end"]})
        n_split += 1
    return out, n_split


def _classify_conj_merge(llm_call, items):
    """Classify whether conjunction-led segments are continuations.

    For each (prev_text, curr_text) pair,
    determine whether the conjunction-led current segment
    is a CONTINUATION of the previous sentence (should merge backward) or a NEW_SENTENCE (should not).

    Sends the pairs in batches of ``_P9_BATCH_SIZE``: a three-hour talk can
    yield 150+ candidates, and one request for all of them overflows the local
    model's 4k context (the whole phase then silently degrades to Phase 10).
    A batch that still fails keeps its fragments separate instead of aborting
    the phase.

    Args:
        llm_call: an :class:`tools.llm_call.LLMCall` instance.
        items: list of (prev_text, curr_text) tuples.

    Returns:
        list of bool in the same order as *items*:
          True  → CONTINUATION (merge backward recommended)
          False → NEW_SENTENCE (keep separate)
    """
    if not items:
        return []

    results = []
    n_batches = (len(items) + _P9_BATCH_SIZE - 1) // _P9_BATCH_SIZE
    for b in range(n_batches):
        batch = items[b * _P9_BATCH_SIZE:(b + 1) * _P9_BATCH_SIZE]
        res = _classify_conj_merge_batch(llm_call, batch)
        if res is None:
            print(f"    [Phase 9 merge] batch {b + 1}/{n_batches} failed — "
                  f"keeping {len(batch)} fragment(s) separate", flush=True)
            res = [False] * len(batch)
        results.extend(res)
    return results


def _classify_conj_merge_batch(llm_call, items):
    """One LLM call for at most ``_P9_BATCH_SIZE`` pairs.

    Returns the per-item bool list, or ``None`` when all retries failed.
    """
    item_lines = [
        f"  Item {i+1}:\n    Previous: \"{p}\"\n    Current: \"{c}\""
        for i, (p, c) in enumerate(items)
    ]
    user_text = "\n".join(item_lines)

    system = (
        "For each conjunction-led segment below, determine whether it "
        "is a CONTINUATION of the previous sentence or a NEW_SENTENCE.\n"
        "\n"
        "A CONTINUATION means the conjunction-led segment is "
        "grammatically and semantically a direct continuation of the "
        "previous segment. The conjunction (and/but/so/or) connects "
        "to the previous thought as a list item or elaboration.\n"
        "\n"
        "A NEW_SENTENCE means the conjunction starts a new independent "
        "thought that could stand alone as a sentence, even though it "
        "begins with a conjunction for rhetorical flow.\n"
        "\n"
        "Answer ONLY with a comma-separated list of CONTINUATION or "
        "NEW_SENTENCE, e.g. \"CONTINUATION, NEW_SENTENCE, CONTINUATION\"."
    )
    max_tokens = _P9_MAX_TOKENS
    retry_delays = [5, 15, 30]
    for attempt in range(3):
        response = llm_call.chat(
            system=system, user=user_text,
            max_tokens=max_tokens, temperature=0, cache_prompt=True,
        )
        if response and response.strip():
            raw = response
            # Split on comma or newline
            tokens = [
                t.strip().upper().rstrip(".,!?")
                for t in raw.replace(",", " ").split()
            ]
            results = [
                t == "CONTINUATION"
                for t in tokens
                if t in ("CONTINUATION", "NEW_SENTENCE")
            ]
            if len(results) == len(items):
                return results
            # Fallback: line-by-line scan
            results = []
            for line in raw.replace(",", "\n").split("\n"):
                uline = line.strip().upper()
                if uline == "CONTINUATION":
                    results.append(True)
                elif uline == "NEW_SENTENCE":
                    results.append(False)
            if len(results) == len(items):
                return results
            # Truncate extra repetitions or pad missing ones
            if len(results) > len(items):
                return results[:len(items)]
            if len(results) > 0:
                results.extend([False] * (len(items) - len(results)))
                return results
        else:
            reason = "LLM call failed" if response is None else "Empty/malformed response"
            print(f"    [Phase 9 merge] {reason}, retrying in "
                  f"{retry_delays[attempt]}s ({attempt + 1}/3)...", flush=True)
        if attempt < len(retry_delays) - 1:
            delay = retry_delays[attempt]
            time.sleep(delay)
    return None


# ══════════════════════════════════════════════════════════════════════════════
#  Main entry point
# ══════════════════════════════════════════════════════════════════════════════


# ── Cue display floor and orphan merge (Phase 9, orphan branch) ───────────
# Minimum on-screen time for a cue.  A shorter cue is extended by the cue
# finalizer when the next cue leaves room; if it does not (the next cue starts
# before ``start + MIN_DISPLAY``), Phase 9 merges it into the next cue below.
MIN_DISPLAY = 0.2


def _merge_orphans(segments, max_words, max_chars):
    """Merge sub-``MIN_DISPLAY`` cues into the next cue when there is no room.

    A short cue is a legitimate standalone subtitle: if the next cue starts
    late enough, the cue finalizer extends it to ``MIN_DISPLAY`` instead.  Only
    a cue that is glued to the next one (no room to extend) is merged, and
    always into the NEXT cue's start -- never backwards across a pause.

    Returns ``(segments, merged_count)``.
    """
    out = []
    n_merged = 0
    i = 0
    while i < len(segments):
        seg = segments[i]
        start, end = seg.get("start"), seg.get("end")
        if (start is not None and end is not None
                and end - start < MIN_DISPLAY
                and i + 1 < len(segments)):
            nxt = segments[i + 1]
            merged = seg.get("text", "") + " " + nxt.get("text", "")
            if (nxt.get("start") is not None
                    and nxt["start"] < start + MIN_DISPLAY
                    and len(merged.split()) <= max_words
                    and len(merged) <= max_chars):
                out.append({
                    "text": merged,
                    "ws": seg.get("ws"),
                    "we": nxt.get("we"),
                    "start": start,
                    "end": nxt.get("end"),
                })
                n_merged += 1
                i += 2
                continue
        out.append(seg)
        i += 1
    return out, n_merged


# Overlapping decode windows can decode the same phrase twice with slightly
# different text (e.g. "this is good place to do it." / "a good place to do
# it."); word-level dedup only catches identical tokens.  Two adjacent cues
# that overlap in time and share most of their words are the same utterance.
_NEAR_DUP_JACCARD = 0.6
_NEAR_DUP_OVERLAP = 0.2


def _cue_tokens(text):
    """Punctuation-insensitive token set of a cue text."""
    return {w.strip(",.;:!?\"'").lower() for w in text.split() if w}


def _dedup_near_duplicate_segments(segments):
    """Drop the earlier of two adjacent, overlapping, near-identical cues.

    Returns ``(segments, dropped)``.  The later copy wins, matching the
    existing overlap-window dedup policy.  The dropped cue's words are
    intentionally removed from the transcript.
    """
    out = []
    dropped = 0
    for seg in segments:
        if out:
            prev = out[-1]
            if (prev.get("end") is not None and seg.get("start") is not None
                    and prev["end"] - seg["start"] >= _NEAR_DUP_OVERLAP):
                ta = _cue_tokens(prev.get("text", ""))
                tb = _cue_tokens(seg.get("text", ""))
                if ta and tb and len(ta & tb) / len(ta | tb) >= _NEAR_DUP_JACCARD:
                    out[-1] = seg
                    dropped += 1
                    continue
        out.append(seg)
    return out, dropped


def _check_partition(segments, n_words):
    """Verify that segments cover the word list exactly once, in order."""
    pos = 0
    for seg in segments:
        ws, we = seg.get("ws"), seg.get("we")
        if ws is None or we is None or ws != pos or we <= ws:
            print(f"  [SEG] partition broken at word {pos} "
                  f"(segment ws={ws}, we={we}); {n_words} words total",
                  flush=True)
            return False
        pos = we
    if pos != n_words:
        print(f"  [SEG] partition ends at word {pos} of {n_words}", flush=True)
        return False
    print(f"  [SEG] partition OK: {len(segments)} segments / {n_words} words",
          flush=True)
    return True


def _finalize_segments(segments, max_words=None, max_chars=None,
                       max_dur=None):
    """Apply every cue-level rule in one place, then report what changed.

    1. ``end <= start`` → clamp to ``MIN_CUE_DUR`` (validity; Premiere aborts
       an SRT import on a negative cue).
    2. duration < ``MIN_DISPLAY`` → extend to ``start + MIN_DISPLAY`` when the
       next cue leaves room; otherwise count it as capped (the orphan merge in
       Phase 9 should absorb it).
    3. overlap with the next cue → end at the next start; when the cue starts
       *after* the next cue (large decode-window seam inversion) move it to
       ``next_start - MIN_DISPLAY`` instead.  The moved start is never earlier
       than the previous cue's end (``prev_end + 0.001``); if it still does not
       fit, the cue falls back to ``start + MIN_CUE_DUR``.  A final
       ``end - start <= 0`` re-check after these adjustments also counts as
       ``invalid``.
    4. count segments that still exceed the word/char/duration limits and print
       ``over_limit``; splitting is Phase 10's job, nothing is split here.
    """
    invalid = extended = capped = overlaps = over = 0
    total = len(segments)
    for i, seg in enumerate(segments):
        start = seg.get("start")
        end = seg.get("end")
        if start is None:
            continue
        if end is None or end <= start:
            end = start + MIN_CUE_DUR
            invalid += 1

        next_start = segments[i + 1].get("start") if i + 1 < total else None

        if end - start < MIN_DISPLAY:
            target = start + MIN_DISPLAY
            if next_start is None or target <= next_start - 1e-3:
                end = target
                extended += 1
            else:
                capped += 1

        if next_start is not None and end > next_start:
            if next_start > start:
                end = next_start
                overlaps += 1
            else:
                # The cue starts after the next cue (large decode-window seam
                # inversion).  Move it just before the next cue so it stays
                # visible without overlapping.
                new_start = next_start - MIN_DISPLAY
                prev_end = segments[i - 1].get("end") if i > 0 else None
                if prev_end is not None and prev_end > new_start:
                    new_start = prev_end + 0.001
                if new_start < next_start:
                    seg["start"] = new_start
                    start = new_start
                    end = next_start
                    overlaps += 1
                else:
                    end = start + MIN_CUE_DUR

        if end - start <= 0:
            end = start + MIN_CUE_DUR
            invalid += 1
        seg["end"] = end

        if max_words is not None:
            text = seg.get("text", "")
            if (len(text.split()) > max_words
                    or len(text) > max_chars
                    or end - start > max_dur):
                over += 1

    print(f"  [CUE] total={total} invalid_fixed={invalid} "
          f"extended={extended} capped={capped} overlaps_fixed={overlaps}"
          + (f" over_limit={over}" if over else ""), flush=True)
    return segments


def segment_words(words, seg_backend="local", seg_model=None,
            api_key="", base_url="", gpu_layers=None,
            max_chars=100, max_dur=9.0, max_words=25,
            min_words=4):
    """Segment words into sentences via LLM punctuation filling.

    Creates an LLM backend internally, starts/stops it, and runs the
    full 10-phase segmentation pipeline.

    Runs the full 10-phase pipeline described in the module docstring (rule
    grouping -> LLM punctuation infill -> comma/conjunction splits -> LLM
    run-on repunctuation -> conjunction-fragment merge -> emergency split).

    Context groups are READ-ONLY — the LLM only adds punctuation within the writable block.
    This prevents rules from leaking across independently-valid segment boundaries.

    Note: Word timestamp fixing is done upstream before this function is
    called; a cheap ``sanitize_word_timings()`` pass here also repairs cached
    words from an older run, so a negative-duration word can never reach the
    output.

    Args:
        words: list of word dicts with keys ``text``, ``start``, ``end``.
        seg_backend: LLM backend name (local, deepseek, openai, …).
        seg_model: model name (None → per-backend default).
        api_key: API key for online backends.
        base_url: base URL override for online backends.
        gpu_layers: GPU offload layers (local backend only; None = auto).
        max_chars: maximum characters per segment.
        max_dur: maximum duration in seconds per segment.
        max_words: maximum words per segment.
        min_words: minimum words per split candidate side.

    Returns:
        list of segment dicts with keys ``text``, ``start``, ``end``.
    """
    llm_call = create_llm_call(
        backend=seg_backend, model=seg_model,
        api_key=api_key, base_url=base_url, gpu_layers=gpu_layers,
    )

    # Lazy-start the LLM backend (started after WhisperX + Wav2Vec2
    # alignment to avoid VRAM contention).
    if not llm_call.start():
        print("[ERR] LLM server failed to start — native breaks only",
              flush=True)

    if not words:
        llm_call.stop()
        return []

    # Cached words can still hold a negative-duration word from an older run;
    # repair them before any phase reads the timings.
    repaired = sanitize_word_timings(words)
    if repaired:
        print(f"  [TIME] repaired {repaired} word timestamp(s) before "
              f"segmentation", flush=True)

    print(f"  LLM punctuation segment: {len(words)} words", flush=True)

    # Map each word dict to its global index.  Every split below works on
    # contiguous sublists of ``words``, so identity recovers the exact index
    # range without re-deriving it from timestamps (which are not monotonic
    # across decode-window seams).
    id2idx = {id(w): i for i, w in enumerate(words)}

    def _span(sub_words, fallback_ws=0):
        """Global ``(ws, we)`` for a contiguous word sublist."""
        if not sub_words:
            return fallback_ws, fallback_ws
        ws = id2idx.get(id(sub_words[0]), fallback_ws)
        last = id2idx.get(id(sub_words[-1]))
        we = (last + 1) if last is not None else ws + len(sub_words)
        return ws, we

    try:

        # ── Phase 1: Native groups at .?! ──────────────────────────────────
        groups = _build_groups(words)
        print(f"    {len(groups)} native groups", flush=True)

        # ── Phase 2: Identify long groups ──────────────────────────────────
        long_group_set = set()
        for gs, ge in groups:
            span = words[gs:ge]
            dur = span[-1]['end'] - span[0]['start'] if span else 0
            if (ge - gs > max_words
                    or _joined_chars(span) > max_chars
                    or dur > max_dur):
                long_group_set.add((gs, ge))

        n_long = len(long_group_set)
        n_short = len(groups) - n_long
        print(f"    {n_short} short, {n_long} long groups", flush=True)

        if not long_group_set:
            # Fast path: all groups short → native breaks suffice
            sorted_breaks = sorted(
                set(i + 1 for i, w in enumerate(words)
                    if w["text"].rstrip().endswith(('.', '?', '!')))
                | {len(words)}
            )
            result = []
            prev = 0
            for b in sorted_breaks:
                if b <= prev:
                    continue
                seg_words = words[prev:b]
                text = " ".join(w["text"].strip() for w in seg_words).strip()
                if text:
                    result.append({"text": text,
                                   "ws": prev, "we": b,
                                   "start": seg_words[0]["start"],
                                   "end": seg_words[-1]["end"]})
                prev = b
            result, n_pause = _pause_split(result, words)
            if n_pause:
                print(f"  Phase 8 pause split -> {n_pause} segment(s)",
                      flush=True)
            result, n_orphan = _merge_orphans(result, max_words, max_chars)
            if n_orphan:
                print(f"  Phase 9 merged {n_orphan} orphan fragment(s)",
                      flush=True)
            _check_partition(result, len(words))
            return _finalize_segments(result, max_words, max_chars, max_dur)

        # ── Phase 3: Build blocks of consecutive long groups,
        #             then split overlength blocks at group boundaries ──
        sorted_groups = sorted(groups, key=lambda x: x[0])
        raw_blocks = []
        i = 0
        while i < len(sorted_groups):
            gs, ge = sorted_groups[i]
            if (gs, ge) in long_group_set:
                block = [(gs, ge)]
                i += 1
                while i < len(sorted_groups):
                    gs2, ge2 = sorted_groups[i]
                    if (gs2, ge2) not in long_group_set:
                        break
                    block.append((gs2, ge2))
                    i += 1
                raw_blocks.append(block)
            else:
                i += 1

        # Split overlength blocks at group boundaries so each sub-block
        # stays within the LLM's comfortable working range.
        max_block_words = max_words * 3
        max_block_chars = max_chars * 3
        blocks = []
        for raw in raw_blocks:
            blocks.extend(
                _split_block(raw, words, max_block_words, max_block_chars)
            )

        # Collect ALL native .?! positions as baseline breaks
        all_breaks = set()
        for iw, w in enumerate(words):
            if w["text"].rstrip().endswith(('.', '?', '!')):
                all_breaks.add(iw + 1)

        # ── Phase 4: Process each block through LLM with context ──────────
        for bi, block_groups in enumerate(blocks):
            block_start = block_groups[0][0]
            block_end = block_groups[-1][1]
            block_words = words[block_start:block_end]
            raw_text = " ".join(w["text"].strip() for w in block_words)

            # Find read-only context (nearest short groups; fall back to
            # truncated long group when none are available).
            left_ctx, right_ctx = _find_context(
                block_groups, sorted_groups, long_group_set,
                max_context_words=max_words)

            left_text = None
            if left_ctx:
                left_text = " ".join(
                    words[j]["text"].strip() for j in range(left_ctx[0], left_ctx[1])
                ).strip()

            right_text = None
            if right_ctx:
                right_text = " ".join(
                    words[j]["text"].strip() for j in range(right_ctx[0], right_ctx[1])
                ).strip()

            print(f"    Block {bi}: words {block_start}–{block_end-1}  "
                  f"({len(raw_text)} chars, {block_end - block_start} words)",
                  flush=True)
            if left_ctx:
                print(f"      left context:  words {left_ctx[0]}–{left_ctx[1]-1}", flush=True)
            if right_ctx:
                print(f"      right context: words {right_ctx[0]}–{right_ctx[1]-1}", flush=True)

            punct_text = _llm(
                llm_call, raw_text, left_context=left_text, right_context=right_text)
            if punct_text is None:
                print(f"      LLM failed → native breaks only", flush=True)
                continue

            new_breaks = _find_new_breaks(
                raw_text, punct_text, block_start, block_words)

            # Programmatic filter: reject breaks where the left side ends
            # with a FRAGILE_TRAILING word (e.g. "going", "the", "and").
            n_accepted = 0
            n_rejected = 0
            for b in new_breaks:
                left_of_break = " ".join(
                    w["text"].strip() for w in words[block_start:b]
                ).strip()
                if _FRAGILE_RE.search(left_of_break):
                    n_rejected += 1
                    continue
                if would_break_phrase(words, b):
                    n_rejected += 1
                    continue
                # Reject LLM-added period before intensifier "so".
                # Conjunction "so" (meaning "therefore") is always followed by a clause subject (pronoun/noun).
                # If the word after "so" is NOT a CLAUSE_STARTER,
                # "so" is an intensifier (adverb: "very / that much") and splitting leaves a fragment.
                if b < len(words):
                    wb = words[b]["text"].strip().lower().rstrip('.,!?;\'"')
                    if wb == 'so' and b + 1 < len(words):
                        nxt = words[b + 1]["text"].strip().lower().rstrip('.,!?;\'"')
                        nxt_root = nxt.split("'")[0] if "'" in nxt else nxt
                        if nxt_root not in _CLAUSE_STARTERS:
                            n_rejected += 1
                            continue
                all_breaks.add(b)
                n_accepted += 1

            if new_breaks:
                msg = f"      +{n_accepted} breaks from LLM"
                if n_rejected:
                    msg += f" (rejected {n_rejected} fragile/bigram/so)"
                print(msg, flush=True)
            else:
                print(f"      no new breaks", flush=True)

            # ── Inject LLM-added commas into word-level data ────────────
            # Phase 6/8/10 all benefit from richer comma information.
            # These commas persist in words[i]["text"] for the rest of the
            # pipeline (Phase 5+).
            new_commas = _find_new_commas(
                raw_text, punct_text, block_start, block_words)
            if new_commas:
                for word_idx in sorted(new_commas):
                    w = words[word_idx]
                    if not w["text"].rstrip().endswith(','):
                        w["text"] = w["text"].rstrip() + ","
                print(f"      +{len(new_commas)} commas injected into words",
                      flush=True)

        # ── Phase 5: Build segments from ALL breaks ───────────────────────
        sorted_breaks = sorted(all_breaks)
        if not sorted_breaks or sorted_breaks[-1] < len(words):
            sorted_breaks.append(len(words))

        # Track word-index ranges alongside segment dicts for force-split
        segments_with_idx = []  # (word_start, word_end, segment_dict)
        prev = 0
        for b in sorted_breaks:
            if b <= prev:
                continue
            seg_words = words[prev:b]
            text = " ".join(w["text"].strip() for w in seg_words).strip()
            if text:
                segments_with_idx.append((
                    prev, b,
                    {
                        "text": text,
                        "ws": prev, "we": b,
                        "start": seg_words[0]["start"],
                        "end": seg_words[-1]["end"],
                    },
                ))
            prev = b

        print(f"    Result: {len(segments_with_idx)} segments", flush=True)

        # Phase 6 & 7: Force-split remaining overlength segments.
        #
        # Phase 6 (comma split) — splits at clause-internal commas (comma followed by pronoun, conjunction, WH-word, etc.).
        # List commas ("a, b and c") are NOT split.
        # Right-to-left single-split recursion.
        #
        # Phase 7 (conjunction split) — for segments that survive Phase 6.
        # Splits at coordinating conjunctions (and/but/or/so) that introduce new clauses.
        # Uses rules for but/so/or/and+CLAUSE_STARTER,
        # and optionally the LLM for ambiguous "and" cases.
        n_split_6 = 0
        n_split_7 = 0
        final = []
        for ws, we, seg in segments_with_idx:
            seg_words = words[ws:we]
            if len(seg_words) < 2:
                final.append(seg)
                continue

            seg_text_preview = ' '.join(w['text'] for w in seg_words[:6])
            print(f"  Segment (ws={ws}, we={we}, words={len(seg_words)}): "
                  f"\"{seg_text_preview}...\"", flush=True)

            # Phase 6: Comma split
            sub = _comma_split(seg_words, min_words=min_words)
            if len(sub) > 1:
                for sub_words in sub:
                    sub_text = ' '.join(w['text'] for w in sub_words).strip()
                    if not sub_text:
                        continue

                    # Phase 7: Conjunction split — sub-segments that are
                    # STILL overlength after Phase 6 also get a Phase 7 pass.
                    sub_dur = sub_words[-1]['end'] - sub_words[0]['start']
                    sub_chars = _joined_chars(sub_words)
                    if (len(sub_words) > max_words or sub_chars > max_chars
                            or sub_dur > max_dur):
                        ambiguous = _find_ambiguous_conjunctions(sub_words, min_words)
                        llm_confirmed_ids = set()
                        if ambiguous:
                            text = ' '.join(w['text'] for w in sub_words)
                            positions_1based = [p + 1 for p in ambiguous]
                            llm_results = _classify_conjunctions(
                                llm_call, text, positions_1based, sub_words)
                            if llm_results:
                                llm_confirmed_ids = {
                                    id(sub_words[ambiguous[i]])
                                    for i, yes in enumerate(llm_results)
                                    if yes
                                }
                            print(f"    Phase 7 LLM result: pos={positions_1based} "
                                  f"results={llm_results} seg=\"{text[:80]}...\"",
                                  flush=True)
                        # Pre-scan: identify list conjunctions using full
                        # right_words BEFORE recursion truncates them.
                        list_conjunctions = set()
                        for iw, w in enumerate(sub_words):
                            wt = w["text"].rstrip(',.').lower()
                            if wt not in ('and', 'or'):
                                continue
                            right_words = [
                                sub_words[j]["text"].strip().lower().rstrip('.,!?;\'"')
                                for j in range(iw + 1, len(sub_words))
                            ]
                            if right_words and _is_list_comma(right_words):
                                list_conjunctions.add(id(w))
                        sub7 = _conjunction_split(sub_words, min_words,
                                                   llm_confirmed_ids,
                                                   list_conjunctions)
                        if len(sub7) > 1:
                            for sub7_words in sub7:
                                sub7_text = ' '.join(
                                    w['text'] for w in sub7_words).strip()
                                if sub7_text:
                                    _s7_ws, _s7_we = _span(sub7_words, ws)
                                    final.append({
                                        'text': sub7_text,
                                        'ws': _s7_ws, 'we': _s7_we,
                                        'start': sub7_words[0]['start'],
                                        'end': sub7_words[-1]['end'],
                                    })
                            n_split_7 += 1
                        else:
                            _s_ws, _s_we = _span(sub_words, ws)
                            final.append({
                                'text': sub_text,
                                'ws': _s_ws, 'we': _s_we,
                                'start': sub_words[0]['start'],
                                'end': sub_words[-1]['end'],
                            })
                    else:
                        _s_ws, _s_we = _span(sub_words, ws)
                        final.append({
                            'text': sub_text,
                            'ws': _s_ws, 'we': _s_we,
                            'start': sub_words[0]['start'],
                            'end': sub_words[-1]['end'],
                        })
                n_split_6 += 1
                continue

            # Phase 7: Conjunction split — segments that Phase 6 could not
            # split at all but are STILL overlength.
            seg_dur = seg_words[-1]['end'] - seg_words[0]['start']
            seg_chars = _joined_chars(seg_words)
            if (len(seg_words) > max_words or seg_chars > max_chars
                    or seg_dur > max_dur):
                ambiguous = _find_ambiguous_conjunctions(seg_words, min_words)
                llm_confirmed_ids = set()
                if ambiguous:
                    text = ' '.join(w['text'] for w in seg_words)
                    positions_1based = [p + 1 for p in ambiguous]
                    llm_results = _classify_conjunctions(llm_call, text, positions_1based, seg_words)
                    if llm_results:
                        llm_confirmed_ids = {
                            id(seg_words[ambiguous[i]])
                            for i, yes in enumerate(llm_results) if yes
                        }

                # Pre-scan: identify list conjunctions using full
                # right_words BEFORE recursion truncates them.
                list_conjunctions = set()
                for iw, w in enumerate(seg_words):
                    wt = w["text"].rstrip(',.').lower()
                    if wt not in ('and', 'or'):
                        continue
                    right_words = [
                        seg_words[j]["text"].strip().lower().rstrip('.,!?;\'"')
                        for j in range(iw + 1, len(seg_words))
                    ]
                    if right_words and _is_list_comma(right_words):
                        list_conjunctions.add(id(w))

                sub = _conjunction_split(seg_words, min_words, llm_confirmed_ids,
                                         list_conjunctions)
                if len(sub) > 1:
                    for sub_words in sub:
                        sub_text = ' '.join(w['text'] for w in sub_words).strip()
                        if sub_text:
                            _s7_ws, _s7_we = _span(sub_words, seg.get("ws", 0))
                            final.append({
                                'text': sub_text,
                                'ws': _s7_ws, 'we': _s7_we,
                                'start': sub_words[0]['start'],
                                'end': sub_words[-1]['end'],
                            })
                    n_split_7 += 1
                else:
                    final.append(seg)
            else:
                final.append(seg)

        if n_split_6:
            print(f"  Comma-split {n_split_6} overlength segments", flush=True)
        if n_split_7:
            print(f"  Conjunction-split {n_split_7} overlength segments", flush=True)


        # ── Phase 8: LLM re-punctuation for remaining overlength segments ──
        # Segments that survived Phase 6 (comma) and Phase 7 (conjunction)
        # but are still overlength are likely run-on sentences
        # where the initial LLM pass didn't add enough periods.
        # Send them to the LLM with a focused "break up run-on sentences" prompt,
        # then apply the same protection chain before splitting.
        #
        # New protection:
        #   Conjunction fragment check
        #   — if a proposed break would leave <=4 words on the left starting with and/but/so/or, reject it.
        #   (This prevents Phase 8 from creating parasitic conjunction fragments that are too short to stand alone.)
        _PHASE8_CONJ_FRAG = frozenset({'and', 'but', 'so', 'or'})
        _PHASE8_PROMPT = (
            "Fix punctuation in the ASR transcript below. This segment "
            "is too long for a subtitle — add periods (. ) to break it "
            "into shorter, readable sentences.\n\n"
            "IMPORTANT: Break up long chains connected by 'and' / 'so' / "
            "'and then'. Whenever you see a complete thought (has a "
            "subject and verb), add a period to separate it.\n\n"
            "IMPORTANT: Add a period BEFORE 'and' / 'but' / 'so' / 'or' "
            "when they start a new clause. Good: \"...we can do that. "
            "And then we move on...\" Not: \"...we can do that and then.\""
            "\n\n"
            "NEVER add a period after: just, almost, nearly, really, "
            "barely, hardly, merely, simply, quite, very, too, rather, "
            "only, still, already, even, also, not, no, some, any.\n\n"
            "Never change wording. Never add explanations. Output ONLY "
            "the punctuated text."
        )

        n_phase8 = 0
        phase8_result = []
        for seg in final:
            seg_word_list = seg["text"].split()
            seg_dur = seg["end"] - seg["start"]
            seg_chars = len(seg["text"])

            if not (len(seg_word_list) > max_words
                    or seg_chars > max_chars
                    or seg_dur > max_dur):
                phase8_result.append(seg)
                continue

            # Word range carried by the segment since Phase 5; no timestamp
            # lookup (word times are not monotonic across window seams).
            ws, we = seg.get("ws"), seg.get("we")
            if ws is None or we is None:
                ws, we = _locate_words(seg, words)
            if ws is None or we is None or ws >= we or we > len(words):
                phase8_result.append(seg)
                continue

            seg_words = words[ws:we]
            raw_text = " ".join(w["text"].strip() for w in seg_words)

            print(f"  Phase 8: {len(seg_words)}w, {seg_chars}c, "
                  f"{seg_dur:.1f}s  [{seg['text'][:80]!r}]", flush=True)

            punct_text = _llm(llm_call, raw_text, max_retries=1,
                              system_override=_PHASE8_PROMPT)
            if punct_text is None:
                print(f"    LLM failed -> keep original", flush=True)
                phase8_result.append(seg)
                continue

            new_breaks = _find_new_breaks(raw_text, punct_text,
                                                ws, seg_words)
            if not new_breaks:
                print(f"    no new breaks from LLM", flush=True)
                phase8_result.append(seg)
                continue

            # ── Phase 8 recursive split ──
            # Instead of applying all accepted breaks at once (which risks creating intermediate fragments like "and the subscribe"),
            # recursively pick the single best break that minimizes left-right word-count imbalance.
            # This follows the same philosophy as _comma_split: each level picks exactly one break and recurses on both halves.
            def _pick_break(ws, we, candidates):
                """Among *candidates* (sorted global word indices within [ws, we)),
                pick the one that minimizes |left-right word count| and passes all guards.
                Returns the break index, or None."""
                best = None
                best_diff = float('inf')
                for b in candidates:
                    if b <= ws or b >= we:
                        continue
                    lc = b - ws
                    rc = we - b
                    if lc < min_words or rc < min_words:
                        continue
                    left_text = " ".join(
                        w["text"].strip() for w in words[ws:b]).strip()
                    # 1. FRAGILE_RE — no break after fragile trailing words
                    if _FRAGILE_RE.search(left_text):
                        continue
                    # 2. Phrase bigram — don't split inside fixed expressions
                    if would_break_phrase(words, b):
                        continue
                    # 3. Conjunction fragment — left side ≤4 words starting
                    #    with and/but/so/or
                    lw = left_text.split()
                    if lw:
                        fl = lw[0].strip().lower().rstrip('.,!?;:\'"')
                        if len(lw) <= 4 and fl in _PHASE8_CONJ_FRAG:
                            continue
                    # 5. Intensifier so check
                    if b < len(words):
                        wb_t = words[b]["text"].strip().lower().rstrip(
                            '.,!?;\'"')
                        if wb_t == 'so' and b + 1 < len(words):
                            nxt = words[b + 1]["text"].strip().lower().rstrip(
                                '.,!?;\'"')
                            nxt_r = nxt.split("'")[0] if "'" in nxt else nxt
                            if nxt_r not in _CLAUSE_STARTERS:
                                continue
                    # Guard 6 — List enumeration guard: don't break at "and"/"or"
                    # when the left side has a comma nearby.
                    # Prevents the LLM from adding a period inside "parameters, buttons, and knobs".
                    #
                    # Phase 7 already avoids splitting here,
                    # but a 20w/130c segment that skips Phase 7 lands in Phase 8 where the LLM may add a period instead.
                    #
                    # NOTE: WhisperX does not reliably put commas on every list item.
                    # In "parameters, buttons, and knobs" the comma may only appear on "parameters," not on "buttons".
                    # So instead of checking only the immediate left word,
                    # we scan up to 3 words left for any comma.
                    if b > ws:
                        wb_t = words[b]["text"].strip().lower().rstrip(
                            '.,!?;\'"')
                        if wb_t in ('and', 'or') and b + 1 < len(words):
                            found_comma_left = any(
                                words[j]["text"].strip().endswith(',')
                                for j in range(max(ws, b - 3), b)
                            )
                            if found_comma_left:
                                right_words = [
                                    words[j]["text"].strip().lower().rstrip(
                                        '.,!?;\'"')
                                    for j in range(b, we)
                                ]
                                if _is_list_comma(right_words):
                                    continue
                    diff = abs(lc - rc)
                    if diff < best_diff:
                        best_diff = diff
                        best = b
                return best

            def _split_recursive(ws, we, all_breaks, depth=0):
                """Recursive single-split.  Pick the single most-balanced break within [ws, we).
                Split there, then recurse on both halves if they are still overlength."""
                if depth > 8:  # safety cap
                    sub = words[ws:we]
                    text = " ".join(
                        w["text"].strip() for w in sub).strip()
                    if text:
                        return [{"text": text, "ws": ws, "we": we,
                                 "start": sub[0]["start"],
                                 "end": sub[-1]["end"]}]
                    return []

                sub = words[ws:we]
                sub_dur = sub[-1]['end'] - sub[0]['start'] if sub else 0
                sub_chars = _joined_chars(sub)
                if not (len(sub) > max_words or sub_chars > max_chars
                        or sub_dur > max_dur):
                    text = " ".join(
                        w["text"].strip() for w in sub).strip()
                    if text:
                        return [{"text": text, "ws": ws, "we": we,
                                 "start": sub[0]["start"],
                                 "end": sub[-1]["end"]}]
                    return []

                b = _pick_break(ws, we, all_breaks)
                if b is None:
                    sub = words[ws:we]
                    text = " ".join(
                        w["text"].strip() for w in sub).strip()
                    if text:
                        return [{"text": text, "ws": ws, "we": we,
                                 "start": sub[0]["start"],
                                 "end": sub[-1]["end"]}]
                    return []

                return (_split_recursive(ws, b, all_breaks, depth + 1)
                        + _split_recursive(b, we, all_breaks, depth + 1))

            sub_segments = _split_recursive(ws, we, sorted(new_breaks))
            if len(sub_segments) <= 1:
                print(f"    no valid break -> keep original", flush=True)
                phase8_result.append(seg)
            else:
                phase8_result.extend(sub_segments)
                n_phase8 += 1
                print(f"    recursive split -> {len(sub_segments)} segments",
                      flush=True)

        if n_phase8:
            print(f"  Phase 8 re-punctuated {n_phase8} overlength segments",
                  flush=True)

        # ── Phase 8 (pause split): no cue may bridge a long silence ───────
        # Phase 8 refuses a break that would leave a fragment shorter than
        # min_words, so a short tail spoken after a long pause stayed glued to
        # the previous sentence (observed: a 21 s cue with 16 s of silence).
        # Splitting happens before Phase 9 so the resulting short fragments
        # are visible to the merge pass.
        phase8_result, n_pause = _pause_split(phase8_result, words)
        if n_pause:
            print(f"  Phase 8 pause split -> {n_pause} segment(s)", flush=True)

        # ── Phase 9: LLM-guided merge of conjunction-led fragments ────────
        # Segments ≤8 words starting with and/but/so/or are likely parasitic fragments that belong to the preceding segment.
        # Ask the LLM to judge whether each such fragment is a CONTINUATION of the previous thought (merge backward)
        # or a NEW_SENTENCE (keep separate).
        # Only merge if the LLM confirms CONTINUATION and the merged result does not exceed size limits.
        # Non-overlength segments also pass through this phase — it is a pure merge pass, not a split pass.
        _CONJ_MERGE_WORDS = frozenset({'and', 'but', 'so', 'or'})
        n_phase9 = 0

        # Collect candidates: (index_in_phase8_result, seg_dict, first_word_lower)
        phase9_candidates = []
        for i, seg in enumerate(phase8_result):
            words_list = seg["text"].split()
            if not words_list:
                continue
            first_lower = words_list[0].strip().lower().rstrip('.,!?;:\'"')
            if not (len(words_list) <= 8
                    and first_lower in _CONJ_MERGE_WORDS
                    and i > 0):
                continue
            # Hard rule: if the previous segment ends with .?! it is an independent sentence
            # — never merge across a period boundary.
            # This prevents Phase 9 from creating segments with internal periods
            # (which would be wrong for both display and subsequent translation passes).
            prev_text = phase8_result[i - 1]["text"].rstrip()
            if prev_text.endswith(('.', '?', '!')):
                continue
            phase9_candidates.append((i, seg, first_lower))

        if phase9_candidates:
            # Build LLM items: (prev_text, curr_text)
            llm_items = [
                (phase8_result[idx_in_p8 - 1]["text"], seg["text"])
                for idx_in_p8, seg, _ in phase9_candidates
            ]
            results = _classify_conj_merge(llm_call, llm_items)

            if results is not None:
                # Determine which indices to skip (merged away)
                skip_indices = set()
                for item_idx, (idx_in_p8, seg, fl) in enumerate(phase9_candidates):
                    if item_idx < len(results) and results[item_idx]:
                        # LLM says CONTINUATION — try merge
                        prev_seg = phase8_result[idx_in_p8 - 1]
                        merged_text = prev_seg["text"] + " " + seg["text"]
                        if _conj_merge_allowed(
                                prev_seg, seg,
                                len(merged_text.split()), len(merged_text),
                                max_words, max_chars):
                            skip_indices.add(idx_in_p8)

                # Build output
                phase9_result = []
                for i, seg in enumerate(phase8_result):
                    if i in skip_indices:
                        # Consumed by merge into previous segment
                        prev_seg = phase9_result[-1]
                        phase9_result[-1] = {
                            "text": prev_seg["text"] + " " + seg["text"],
                            "ws": prev_seg.get("ws"),
                            "we": seg.get("we"),
                            "start": prev_seg["start"],
                            "end": seg["end"],
                        }
                        n_phase9 += 1
                    else:
                        phase9_result.append(dict(seg))

                if n_phase9:
                    print(f"  Phase 9 merged {n_phase9} conjunction-led "
                          f"fragments", flush=True)
            else:
                # LLM failed — pass through unchanged
                phase9_result = [dict(seg) for seg in phase8_result]
        else:
            # No candidates — pass through unchanged
            phase9_result = [dict(seg) for seg in phase8_result]

        # ── Phase 9 (orphan branch): merge sub-MIN_DISPLAY cues ───────────
        # A cue shorter than MIN_DISPLAY is legitimate on its own; it is
        # merged only when the next cue starts so soon that extending it
        # would overlap, and always into the NEXT cue's start.  No LLM
        # judgement is needed -- adjacency alone decides.
        phase9_result, n_orphan = _merge_orphans(
            phase9_result, max_words, max_chars)
        if n_orphan:
            print(f"  Phase 9 merged {n_orphan} orphan fragment(s)",
                  flush=True)

        # ── Phase 10 inner helper ────────────────────────────────────────────
        def _phase10_within_limits(seg_words):
            """Check if a word list is within Phase 10 size limits."""
            n = len(seg_words)
            if not n:
                return True
            chars = _joined_chars(seg_words)
            dur = (seg_words[-1]['end'] - seg_words[0]['start']) \
                if seg_words[-1].get('end') is not None else 0.0
            return n <= max_words and chars <= max_chars and dur <= max_dur

        def _phase10_split(seg_words):
            """Recursive Phase 10 split: comma → conjunction → forced mid-split.

            Three rounds with decreasing semantic signal:
              1. Comma split (most balanced, comma word not counted in sides)
              2. Conjunction / subordinator split (most balanced, word goes right)
              3. Forced mid-split (last resort)

            Each split recurses on both halves until all segments are within limits.
            """
            n = len(seg_words)
            if not n or _phase10_within_limits(seg_words):
                return [seg_words]

            # ── Round 1: Comma split (most balanced) ──
            # Scan all commas, pick the most balanced (closest to equal sides).
            # The comma word itself is NOT counted on either side; side lengths
            # must each be >= min_words.
            best_i = None
            best_diff = float('inf')
            for i in range(n - 1, -1, -1):
                w = seg_words[i]
                if not w["text"].rstrip().endswith(','):
                    continue
                left_cnt = i               # words before the comma word
                right_cnt = n - i - 1      # words after the comma word
                if left_cnt < min_words or right_cnt < min_words:
                    continue
                # List-comma check (same logic as _emergency_comma_split)
                right_words = []
                for j in range(i + 1, n):
                    wt = seg_words[j]["text"].strip()
                    right_words.append(wt.lower().rstrip('.,!?;\'"'))
                    if wt.endswith(','):
                        break
                if _is_list_comma(right_words):
                    continue
                diff = abs(left_cnt - right_cnt)
                if diff < best_diff:
                    best_diff = diff
                    best_i = i

            if best_i is not None:
                split_idx = best_i + 1  # comma word stays with left
                result = []
                result.extend(_phase10_split(seg_words[:split_idx]))
                result.extend(_phase10_split(seg_words[split_idx:]))
                return result

            # ── Round 2: Conjunction / subordinator split (most balanced) ──
            # Scan all qualifying conjunctions and subordinators, pick the
            # most balanced.  Split BEFORE the word (word attaches to right).
            best_i = None
            best_diff = float('inf')

            for i in range(n - 1, -1, -1):
                wt = seg_words[i]["text"].rstrip(',.').lower()

                # ── Coordinating conjunctions: and/but/so/or ──
                if wt in ('and', 'but', 'or', 'so'):
                    left_cnt = i           # words before the conjunction
                    right_cnt = n - i      # conjunction + words after
                    if left_cnt < min_words or right_cnt < min_words:
                        continue
                    can_split = False
                    if wt == 'but':
                        can_split = True
                    elif i + 1 < n:
                        first_right = seg_words[i + 1]["text"].strip().lower().rstrip(',.')
                        root = first_right.split("'")[0] if "'" in first_right else first_right
                        if root in _CLAUSE_STARTERS:
                            can_split = True
                        elif wt == 'and':
                            # Phase 10 fallback: "and" without CLAUSE_STARTER
                            # is still better than a forced mid-split that could
                            # land after a FRAGILE_TRAILING word like "a" / "the".
                            # min_words guard prevents conjunction fragments.
                            can_split = True
                    if can_split:
                        diff = abs(left_cnt - right_cnt)
                        if diff < best_diff:
                            best_diff = diff
                            best_i = i

                # ── Subordinators: because/although/since/unless/while/when/where/if/as ──
                elif wt in ('because', 'although', 'since', 'unless',
                            'while', 'when', 'where', 'if', 'as'):
                    left_cnt = i
                    right_cnt = n - i
                    if left_cnt < min_words or right_cnt < min_words:
                        continue
                    # Subordinators always introduce clauses — no list ambiguity
                    diff = abs(left_cnt - right_cnt)
                    if diff < best_diff:
                        best_diff = diff
                        best_i = i

            if best_i is not None:
                result = []
                result.extend(_phase10_split(seg_words[:best_i]))
                result.extend(_phase10_split(seg_words[best_i:]))
                return result

            # ── Round 3: Forced mid-split ──
            # Find a split point near the middle that doesn't leave a
            # FRAGILE_TRAILING word on the left (e.g. "a", "the", "with").
            # Scan outward from center to find the safest split.
            mid = n // 2
            best_mid = None
            for offset in range(n):
                for sign in (1, -1):
                    candidate = mid + offset * sign
                    if candidate < 1 or candidate >= n:
                        continue
                    left_text = " ".join(
                        w["text"].strip() for w in seg_words[:candidate]
                    ).strip()
                    if _FRAGILE_RE.search(left_text):
                        continue
                    best_mid = candidate
                    break
                if best_mid is not None:
                    break
            if best_mid is None:
                best_mid = n // 2  # fallback: exact middle
            mid = best_mid
            result = []
            if mid > 0:
                result.extend(_phase10_split(seg_words[:mid]))
            if mid < n:
                result.extend(_phase10_split(seg_words[mid:]))
            return result

        # ── Phase 10: Emergency split for extreme overlength ─────────
        # Phase 8/9 may leave segments that are still overlength with no good
        # period break.  Phase 10 is the final fallback: comma split (relaxed,
        # most-balanced), conjunction/subordinator split, then forced mid-split.
        n_phase10 = 0
        phase10_result = []
        for seg in phase9_result:
            seg_word_list = seg["text"].split()
            seg_chars = len(seg["text"])
            seg_dur = (seg["end"] - seg["start"]) if seg.get("end") is not None \
                else 0.0

            if not (len(seg_word_list) > max_words
                    or seg_chars > max_chars
                    or seg_dur > max_dur):
                phase10_result.append(seg)
                continue

            # Word range carried since Phase 5 (no timestamp lookup).
            ws, we = seg.get("ws"), seg.get("we")
            if ws is None or we is None:
                ws, we = _locate_words(seg, words)
            if ws is None or we is None or ws >= we or we > len(words):
                phase10_result.append(seg)
                continue

            seg_words = words[ws:we]
            sub = _phase10_split(seg_words)

            if len(sub) <= 1:
                phase10_result.append(seg)
            else:
                for sub_words in sub:
                    sub_text = " ".join(
                        w["text"].strip() for w in sub_words).strip()
                    if sub_text:
                        _p_ws, _p_we = _span(sub_words, ws)
                        phase10_result.append({
                            "text": sub_text,
                            "ws": _p_ws, "we": _p_we,
                            "start": sub_words[0]["start"],
                            "end": sub_words[-1]["end"],
                        })
                n_phase10 += 1
                print(f"  Phase 10: split -> {len(sub)} segments  "
                      f"[{seg['text'][:60]!r}]", flush=True)

        if n_phase10:
            print(f"  Phase 10 split {n_phase10} still-overlength segments",
                  flush=True)

        _check_partition(phase10_result, len(words))
        phase10_result, n_dup = _dedup_near_duplicate_segments(phase10_result)
        if n_dup:
            print(f"  [DEDUP] dropped {n_dup} near-duplicate cue(s) from "
                  f"overlapping decode windows", flush=True)
        return _finalize_segments(phase10_result, max_words, max_chars, max_dur)

    finally:
        llm_call.stop()
