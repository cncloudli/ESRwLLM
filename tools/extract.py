"""Extract word-level data from WhisperX / stable-whisper results and fix timestamps."""

import re
import unicodedata


def _norm(w):
    return unicodedata.normalize("NFKC", w).lower().strip()


def _dedup_key(text):
    """Punctuation-stripped token used to compare two words for duplication.

    ``_norm`` keeps punctuation, so ``'spread.'`` vs ``'spread'`` — the same
    spoken word, one copy with trailing punctuation — never matched and the
    duplicate survived.  Stripping punctuation aligns the comparison with
    retry's ``_retry_tokens`` (the model for "these are the same word"); the
    apostrophe is preserved so ``it's``/``its`` still differ.
    """
    return "".join(_WORD_RE.findall(unicodedata.normalize("NFKC", text).lower()))


# ── Island lead-in recovery (retry-and-keep) ─────────────────────────────────
# The VAD merge can emit *two* overlapping windows for a music-masked island:
# the main window (starts at the clipped VAD onset) and an extended twin
# (starts ``_RETRY_LEAD`` earlier, so the masked leading words enter the
# decode).  Both are decoded by whisper; this resolves each pair to the better
# decode.  The extended one wins only when it is a token-superset of the main
# one with extra leading words — a dead-band lead-in that *drops* words is
# discarded, so the mechanism never regresses.
_WORD_RE = re.compile(r"[A-Za-z0-9]+(?:'[A-Za-z0-9]+)?")
_RETRY_NORM = [
    (r"\bgoing to\b", "gonna"), (r"\bwant to\b", "wanna"),
    (r"\bhave to\b", "hafta"), (r"\bstory time\b", "storytime"),
    (r"\bzero\b", "0"), (r"\bone\b", "1"), (r"\btwo\b", "2"),
    (r"\bthree\b", "3"), (r"\bfour\b", "4"), (r"\bfive\b", "5"),
    (r"\bsix\b", "6"), (r"\bseven\b", "7"), (r"\beight\b", "8"),
    (r"\bnine\b", "9"),
]


def _retry_tokens(text):
    """Lowercased word tokens (punctuation stripped) with spoken-word
    normalization, so "going to"↔"gonna" align."""
    t = f" {text.lower()} "
    for pat, rep in _RETRY_NORM:
        t = re.sub(pat, rep, t)
    return _WORD_RE.findall(t)


def _is_subsequence(sub, seq):
    i = 0
    for x in seq:
        if i < len(sub) and x == sub[i]:
            i += 1
    return i == len(sub)


def _retry_prefer_ext(ext, main, max_extra_words, min_lp_gain):
    """True when the extended decode recovered leading words without dropping any.

    Requirements (all normalized-token based):
      * the extended decode has strictly more tokens than the main one,
      * every main token still appears in order (nothing dropped),
      * the recovered block (main's first token position) is short — the
        recovered audio is a 1-2 s phrase, not a hallucinated music lyric run,
      * the extended decode's confidence is not markedly worse than main's.
    """
    et = _retry_tokens(ext["text"])
    mt = _retry_tokens(main["text"])
    if not mt or len(et) <= len(mt):
        return False
    if not _is_subsequence(mt, et):
        return False
    first = et.index(mt[0])
    if first > max_extra_words:
        return False
    elp = ext.get("avg_logprob")
    mlp = main.get("avg_logprob")
    if elp is not None and mlp is not None and elp < mlp + min_lp_gain:
        return False
    return True


def resolve_retry_segments(segments, retries, max_extra_words=10, min_lp_gain=-0.3):
    """Resolve main/extended window pairs to the better decode.

    ``retries`` is the list of ``(main_start, main_end, ext_start, ext_end)``
    pairs from ``vad_patch.get_retry_windows``.  whisperx reports each decoded
    segment's start/end exactly as the window bounds, so segments are matched
    to the pair by their (rounded) span.  Returns a new list in the same
    chronological order, with the losing window of each pair removed.
    """
    if not retries or not segments:
        return segments
    by_span = {(s["start"], s["end"]): s for s in segments}
    drop = set()
    for ms, me, xs, xe in retries:
        main = by_span.get((ms, me))
        ext = by_span.get((xs, xe))
        if main is None or ext is None:
            continue
        if _retry_prefer_ext(ext, main, max_extra_words, min_lp_gain):
            drop.add((ms, me))   # extended won → keep it, drop main
        else:
            drop.add((xs, xe))   # main won (or retry pointless) → drop extended
    if not drop:
        return segments
    return [s for s in segments if (s["start"], s["end"]) not in drop]


def dedup_overlap_words(words, overlaps, tol=0.35):
    """Drop words whisper decoded twice inside an overlap region.

    A cap-forced chunk cut drops the chunk's *tail* words; the next window
    overlaps back into that tail so whisper re-decodes it at its (reliable)
    window start.  The overlapping audio is therefore transcribed twice.
    This removes the duplicate — keeping the **later** copy, which came from
    the overlapping window's start — and only inside the recorded overlap
    regions ± ``tol``.  Genuine repeats elsewhere (including disfluencies
    inside a single window) are untouched.

    Returns the surviving word list (a new list when duplicates were dropped).
    """
    if not overlaps or not words:
        return words
    drop = set()
    for os_, oe in overlaps:
        lo, hi = os_ - tol, oe + tol
        idxs = [
            i for i, w in enumerate(words)
            if (w.get("start") is not None and lo <= w["start"] <= hi)
            or (w.get("end") is not None and lo <= w["end"] <= hi)
        ]
        if not idxs:
            continue
        # Region holds only a handful of words (window tail + window head are
        # adjacent in the list), so pairwise scanning is cheap.
        for k, i in enumerate(idxs):
            if i in drop:
                continue
            a = words[i]
            ta = _dedup_key(a["text"])
            if not ta:
                continue
            for j in idxs[k + 1:]:
                if j in drop:
                    continue
                b = words[j]
                if not (a["start"] is not None and b["start"] is not None):
                    continue
                if abs(a["start"] - b["start"]) > tol:
                    continue
                if b["text"] and _dedup_key(b["text"]) == ta:
                    drop.add(i)  # earlier copy (window-1 tail) → later copy wins
                    break

        # Window-start hallucination fill.  The overlap re-decode can begin
        # mid-word; whisper then pads the window START with a short invented
        # phrase ("and you") whose words duplicate nothing real.  Split the
        # region's words into win1-tail (block1) / win2-head (block2) at the
        # decode-window boundary: win2 overlaps *back* into win1, so its first
        # word starts EARLIER than win1's last word — a backward jump in the
        # otherwise-monotonic stream (seg_idx is the whisper TEXT-segment
        # index, not the window index — a window can hold several segments, so
        # it can't mark the boundary).  Block2's leading unmatched words, up to
        # its first word that DOES match a block1 word (the anchor), are that
        # fill — drop them.  Guarded: only when a block2 word matches (win1's
        # tail survived the cap cut), so a region where win1 dropped its tail —
        # win2's words are real recoveries — is untouched.
        split = None
        for k in range(len(idxs) - 1):
            sa = words[idxs[k]].get("start")
            sb = words[idxs[k + 1]].get("start")
            if sa is not None and sb is not None and sb < sa:
                split = k + 1
                break
        if split is not None:
            b1, b2 = idxs[:split], idxs[split:]
            anchor = None
            for i in b2:
                a = words[i]
                ta = _dedup_key(a["text"])
                if not ta:
                    continue
                if any(
                    words[j].get("start") is not None
                    and abs(words[j]["start"] - a["start"]) <= tol
                    and words[j].get("text")
                    and _dedup_key(words[j]["text"]) == ta
                    for j in b1
                ):
                    anchor = i
                    break
            if anchor is not None:
                for i in b2:
                    if i == anchor:
                        break
                    drop.add(i)
    if drop:
        return [w for i, w in enumerate(words) if i not in drop]
    return words


def dedup_seam_words(words, seam_times=None, tol=0.5):
    """Drop a word duplicated at a decode-window seam.

    ``seg_idx`` is the whisper TEXT-segment index (a window can hold several
    segments, split at sentence boundaries), so it can't tell a window seam
    from an intra-window sentence break on its own.  The only back-to-back
    window seams the merge creates are the retry twins' trailing edge: the kept
    retry window (island lead-in recovery) ends exactly where the next window
    starts, so the last word of the kept window is truncated at that edge and
    the next window decodes the same word fully at its reliable window START.
    ``seam_times`` is the set of those trailing-edge times (the ``end`` of each
    retry pair).  Only a ``seg_idx`` change whose boundary lies within ``tol``
    of one of them is checked; intra-window sentence breaks (e.g. a real
    "it." | "It" across a sentence boundary) are left untouched.

    At a matched seam the earlier (edge-truncated) copy is dropped when the two
    words agree on punctuation-stripped text within ``tol`` seconds — the later
    full copy wins.
    """
    if len(words) < 2 or not seam_times:
        return words
    drop = set()
    for i in range(len(words) - 1):
        a, b = words[i], words[i + 1]
        if a.get("seg_idx") == b.get("seg_idx"):
            continue  # same text segment — not a seam
        if a.get("start") is None or b.get("start") is None:
            continue
        # Known merge-window seam?  The boundary time is the truncated word's
        # end (== the seam) and the next window's first word's start.
        bt = a.get("end")
        if not any(abs((bt if bt is not None else 0) - st) <= tol
                   or abs(b["start"] - st) <= tol
                   for st in seam_times):
            continue
        if abs(a["start"] - b["start"]) > tol:
            continue
        ta = _dedup_key(a["text"])
        if ta and ta == _dedup_key(b["text"]):
            drop.add(i)  # earlier (edge-truncated) copy → later copy wins
    if drop:
        return [w for i, w in enumerate(words) if i not in drop]
    return words


def extract_words_from_result(result):
    """Pull word dicts (``start``, ``end``, ``text``, ``seg_idx``) from a result.

    Handles both WhisperX dict-style output and stable-whisper
    attribute-style output (backwards compatible).
    """
    segments = (
        result
        if isinstance(result, list)
        else (
            result.get('segments', [])
            if isinstance(result, dict)
            else getattr(result, 'segments', [])
        )
    )
    all_words = []
    for seg_idx, seg in enumerate(segments):
        if isinstance(seg, dict):
            if seg.get('no_speech_prob', 0) > 0.60:
                continue
            words = seg.get('words', [])
        else:
            if getattr(seg, 'no_speech_prob', 0) > 0.60:
                continue
            words = getattr(seg, 'words', [])

        for w in words:
            if isinstance(w, dict):
                ws = w.get('start', None)
                we = w.get('end', None)
                wt = (w.get('word', '') or w.get('text', '')).strip()
            else:
                ws = getattr(w, 'start', None)
                we = getattr(w, 'end', None)
                wt = (getattr(w, 'word', '') or getattr(w, 'text', '')).strip()
            if ws is not None and wt:
                all_words.append({
                    'start': ws, 'end': we, 'text': wt,
                    'seg_idx': seg_idx,  # VAD-derived segment boundary
                })
    return all_words


def dedup_recovery_words(words, recovery_idx, tol=0.6):
    """Drop recovered words that duplicate a primary word nearby.

    ``recovery_idx`` is the set of ``seg_idx`` values belonging to VAD-gap
    recovery windows (their spans come from ``vad_patch.get_recovery_windows``).
    A recovered word is dropped when a word from the primary decode shares its
    punctuation-stripped key and starts within ``tol`` seconds.  Primary words
    are never dropped, and recovered words are not compared with each other, so
    a genuine repeat inside a recovery window survives.
    """
    if not recovery_idx or not words:
        return words
    primary_starts = {}
    for w in words:
        if w.get("seg_idx") in recovery_idx:
            continue
        key = _dedup_key(w.get("text", ""))
        if key:
            primary_starts.setdefault(key, []).append(w.get("start"))
    if not primary_starts:
        return words

    kept = []
    for w in words:
        if w.get("seg_idx") in recovery_idx:
            starts = primary_starts.get(_dedup_key(w.get("text", "")))
            if starts and w.get("start") is not None:
                if any(s is not None and abs(s - w["start"]) <= tol for s in starts):
                    continue
        kept.append(w)
    return kept


# A word needs at least this much screen time; also the floor applied when a
# decode-window seam leaves a word with no room (`end <= start`).
MIN_WORD_DUR = 0.04
# Start-time inversions below this are seam jitter between two overlapping
# decode windows and can be repaired by moving the word back.  Larger ones mean
# the alignment itself is stretched, so the word is only made valid.
SEAM_INVERSION_MAX = 0.5


def sanitize_word_timings(words):
    """Enforce valid, non-negative and non-overlapping word timings in place.

    Two failure modes are repaired:

    * **End overlap** — a word ends after the next one starts (two decode
      windows cover the same audio).  Its end is pulled back to the next
      start, but never before its own start.
    * **Start inversion** — a word *starts* after the next one (a recovery or
      retry window overlapping the primary window puts its word slightly
      later).  Small inversions are seam jitter: the word is moved back so it
      finishes where the next one starts.  Large inversions come from a
      stretched alignment: the word keeps its start and gets the minimum
      duration, and the case is logged.

    Finally no word may keep ``end <= start``: such a word gets
    ``end = start + MIN_WORD_DUR``.  Naturally short words (20 ms function
    words) are left untouched so the real timing is preserved.

    Returns the number of repairs applied; ``0`` means the input was already
    clean, so this is safe (and cheap) to run on cached words.
    """
    n = len(words)
    if n == 0:
        return 0
    if n == 1:
        w = words[0]
        if (w.get("start") is not None and w.get("end") is not None
                and w["end"] <= w["start"]):
            w["end"] = w["start"] + MIN_WORD_DUR
            return 1
        return 0

    repairs = 0
    inversions = 0
    for i in range(n - 1):
        a, b = words[i], words[i + 1]
        if (a.get("start") is None or a.get("end") is None
                or b.get("start") is None):
            continue

        # Start inversion first: it can exist even when a.end == b.start
        # (the old clamp produced exactly that for `Wow.` at 1476.758 vs
        # `Why` at 1476.738).
        if a["start"] > b["start"]:
            inversion = a["start"] - b["start"]
            if inversion <= SEAM_INVERSION_MAX:
                prev_end = 0.0
                if i > 0 and words[i - 1].get("end") is not None:
                    prev_end = words[i - 1]["end"]
                new_start = max(prev_end, b["start"] - MIN_WORD_DUR)
                if new_start < b["start"]:
                    a["start"] = new_start
                    a["end"] = b["start"]
                else:
                    a["end"] = a["start"] + MIN_WORD_DUR
            else:
                a["end"] = a["start"] + MIN_WORD_DUR
                inversions += 1
            repairs += 1
            continue

        if a["end"] > b["start"]:
            # Plain overlap: shorten a; never move its end before its start.
            a["end"] = b["start"]
            repairs += 1

    # Only repair words that are actually invalid; naturally short function
    # words (e.g. "a" at 20 ms) are left untouched.
    for w in words:
        if w.get("start") is None or w.get("end") is None:
            continue
        if w["end"] <= w["start"] + 1e-9:
            w["end"] = w["start"] + MIN_WORD_DUR
            repairs += 1

    if inversions:
        print(f"[TIME] {inversions} large seam inversion(s) kept as "
              f"{int(MIN_WORD_DUR * 1000)}ms words (timing unreliable)")
    return repairs


def fix_word_timestamps(words):
    """Fix ASR word timestamps inflated by trailing silence after a word.

    Wav2Vec2 forced alignment sometimes includes silence/pauses 
    at the end of a word's duration (especially before a long pause or breath).  
    This detects outlier word durations relative to the local speaking rate 
    and clips the trailing silence, leaving the inter-word gap intact.

    Only words far above the local median are modified 
    — typical word-to-word variation is preserved.

    Operates in-place on the list of dicts, returns the list for chaining.
    """
    n = len(words)
    if n < 3:
        sanitize_word_timings(words)
        return words

    # Global median as fallback
    durs = sorted([w["end"] - w["start"] for w in words if w["end"] > w["start"]])
    global_median = durs[len(durs) // 2] if durs else 0.180

    # Pass 1: clip end times on outliers
    for i in range(n):
        # A number is one token but several spoken words ("two hundred and
        # fifty six"), so its legitimate duration is far above the word
        # median.  Clipping it would end the caption before the number is
        # spoken — the exact failure the number verbalisation fix removes.
        if any(ch.isdigit() for ch in words[i]["text"]):
            continue
        dur = words[i]["end"] - words[i]["start"]

        # Local median (10-word window on each side, exclude self)
        lo = max(0, i - 10)
        hi = min(n, i + 11)
        local = sorted([
            words[j]["end"] - words[j]["start"]
            for j in range(lo, hi)
            if j != i and words[j]["end"] > words[j]["start"]
        ])
        local_median = local[len(local) // 2] if local else global_median

        # Threshold: 5x local median, floor 1.0s
        threshold = max(local_median * 5, 1.0)
        if dur <= threshold:
            continue

        # Cap to 3x local median, floor 0.5s
        cap_dur = max(local_median * 3, 0.5)
        new_end = words[i]["start"] + cap_dur

        # Don't overflow into the next word
        if i + 1 < n:
            new_end = min(new_end, words[i + 1]["start"])

        if new_end < words[i]["end"]:
            words[i]["end"] = new_end

    # Pass 2: repair overlaps / seam inversions and guarantee valid durations.
    sanitize_word_timings(words)

    return words
