# -*- coding: utf-8 -*-
"""Post-export audit of an SRT file.

Every field failure in this project was visible in a cheap metric, so the
pipeline runs this after each export and prints an ``[AUDIT]`` summary line
(plus one ``[AUDIT] WARN`` line per warning; on error it prints ``skipped``).

Metrics
-------
invalid            end <= start (Premiere aborts the import)
overlaps           cue ends after the next cue starts
short40 / short100 cues shorter than 40 / 100 ms
over9s             cues longer than 9 s
internal_silence   cues containing a word gap > 2 s (requires words)
token_coverage     cue tokens are a subsequence of the word-cache tokens, in
                   order (dropped near-duplicate cues are allowed; extra or
                   duplicated cue tokens still fail)
fragments          <=8-word cues starting with and/but/so/or, previous cue
                   not ending with .?!
near_duplicates    adjacent cues with time overlap >= 0.2 s and word
                   Jaccard >= 0.6 (same utterance decoded twice)
back_to_back       adjacent cues with gap <= 0.15 s where one cue's token
                   sequence (>= 3 tokens) is a contiguous run of the other's
                   (duplicated text that does not overlap in time)

Usage
-----
    python -m tools.audit output/video.srt
    python -m tools.audit output/video.srt --words cache/video_words.json
"""

import argparse
import bisect
import json
import re
import sys
import unicodedata
from pathlib import Path

_TIME_RE = re.compile(
    r"(\d{2}):(\d{2}):(\d{2})[,.](\d{3})\s*-->\s*"
    r"(\d{2}):(\d{2}):(\d{2})[,.](\d{3})"
)
_TOKEN_RE = re.compile(r"[a-z0-9]+(?:'[a-z0-9]+)?")


def _seconds(h, m, s, ms):
    return int(h) * 3600 + int(m) * 60 + int(s) + int(ms) / 1000.0


def parse_srt(path):
    """Parse an SRT into ``[(index, start, end, text)]``."""
    text = Path(path).read_text(encoding="utf-8-sig")
    blocks = [b for b in text.strip().split("\n\n") if b.strip()]
    cues = []
    for block in blocks:
        lines = block.split("\n")
        if len(lines) < 3:
            continue
        m = _TIME_RE.match(lines[1].strip())
        if not m:
            continue
        g = m.groups()
        cues.append((int(lines[0]), _seconds(*g[:4]), _seconds(*g[4:]),
                     " ".join(lines[2:]).strip()))
    return cues


def _tokens(text):
    return _TOKEN_RE.findall(unicodedata.normalize("NFKC", text).lower())


def _token_set(text):
    return {w.strip(",.;:!?\"'").lower() for w in text.split() if w}


def load_words(path):
    """Load word dicts from a words cache (``{meta, words}`` or legacy list)."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    return data.get("words", []) if isinstance(data, dict) else data


def _is_subsequence(sub, seq):
    """True when *sub* appears in *seq* in order (drops allowed)."""
    it = iter(seq)
    for item in sub:
        for other in it:
            if other == item:
                break
        else:
            return False
    return True


def _is_contained(short, long):
    """True when *short* appears as a contiguous run inside *long*."""
    n = len(short)
    if n == 0 or n > len(long):
        return False
    return any(long[i:i + n] == short for i in range(len(long) - n + 1))


def audit_srt(path, words=None):
    """Return the audit metrics for *path*; *words* may be a list or cache path."""
    cues = parse_srt(path)
    if isinstance(words, (str, Path)):
        words = load_words(words)

    invalid = [c for c in cues if c[2] <= c[1]]
    overlaps = [(a, b) for a, b in zip(cues, cues[1:]) if a[2] > b[1] + 0.001]
    short40 = [c for c in cues if c[2] - c[1] < 0.04]
    short100 = [c for c in cues if c[2] - c[1] < 0.1]
    over9s = [c for c in cues if c[2] - c[1] > 9.0]

    conjunction = {"and", "but", "so", "or"}
    fragments = 0
    for i, c in enumerate(cues):
        words_list = c[3].split()
        if (i > 0 and 0 < len(words_list) <= 8
                and words_list[0].lower().rstrip(".,!?;:'\"") in conjunction
                and not cues[i - 1][3].rstrip().endswith((".", "?", "!"))):
            fragments += 1

    near_dupes = 0
    for a, b in zip(cues, cues[1:]):
        if a[2] - b[1] < 0.2:
            continue
        ta, tb = _token_set(a[3]), _token_set(b[3])
        if ta and tb and len(ta & tb) / len(ta | tb) >= 0.6:
            near_dupes += 1

    back_to_back = 0
    for a, b in zip(cues, cues[1:]):
        if b[1] - a[2] > 0.15:
            continue
        ta = [w.strip(",.;:!?\"'").lower() for w in a[3].split()]
        tb = [w.strip(",.;:!?\"'").lower() for w in b[3].split()]
        if len(ta) < 3 or len(tb) < 3:
            continue
        if _is_contained(ta, tb) or _is_contained(tb, ta):
            back_to_back += 1

    internal_silence = None
    token_coverage = None
    if words:
        starts = [w["start"] for w in words if w.get("start") is not None]
        internal_silence = 0
        for _n, s, e, _t in cues:
            i0 = bisect.bisect_left(starts, s - 0.01)
            prev_end = None
            for w in words[i0:]:
                if w.get("start") is None:
                    continue
                if w["start"] > e + 0.01:
                    break
                if prev_end is not None and w["start"] - prev_end > 2.0:
                    internal_silence += 1
                    break
                prev_end = w.get("end", w["start"])
        word_tokens = [t for w in words for t in _tokens(w.get("text", ""))]
        cue_tokens = [t for c in cues for t in _tokens(c[3])]
        # Dropped duplicate cues are intentional, so the cue stream only has
        # to be a subsequence of the word stream; extra or duplicated cue
        # tokens (the "the first slice" bug) still fail.
        token_coverage = (_is_subsequence(cue_tokens, word_tokens),
                          len(word_tokens), len(cue_tokens))

    return {
        "path": str(path),
        "cues": len(cues),
        "invalid": len(invalid),
        "overlaps": len(overlaps),
        "short40": len(short40),
        "short100": len(short100),
        "over9s": len(over9s),
        "internal_silence_2s": internal_silence,
        "fragments": fragments,
        "near_duplicates": near_dupes,
        "back_to_back": back_to_back,
        "max_duration": max((c[2] - c[1] for c in cues), default=0.0),
        "token_coverage": token_coverage,
        "first_start": cues[0][1] if cues else None,
        "last_end": cues[-1][2] if cues else None,
    }


def format_report(report):
    """One-line human summary, plus warnings for hard failures."""
    cov = report.get("token_coverage")
    cov_txt = ""
    if cov is not None:
        ok, nw, nc = cov
        cov_txt = f" tokens={'OK' if ok else 'DIFF'}({nc}/{nw})"
    sil = report.get("internal_silence_2s")
    sil_txt = f" silence>2s={sil}" if sil is not None else ""
    line = (f"[AUDIT] cues={report['cues']} invalid={report['invalid']} "
            f"overlaps={report['overlaps']} <40ms={report['short40']} "
            f"<100ms={report['short100']} >9s={report['over9s']}"
            f"{sil_txt} frag={report['fragments']} "
            f"dupes={report['near_duplicates']} "
            f"b2b={report['back_to_back']} "
            f"max={report['max_duration']:.2f}s{cov_txt}")
    warnings = []
    if report["invalid"]:
        warnings.append("invalid cue(s) — Premiere will refuse the import")
    if report["overlaps"]:
        warnings.append("overlapping cues")
    if report["over9s"]:
        warnings.append("cues longer than 9s")
    if sil:
        warnings.append("cue(s) bridging >2s of silence")
    if cov is not None and not cov[0]:
        warnings.append("cue text does not match the word cache")
    return line, warnings


def main(argv=None):
    parser = argparse.ArgumentParser(description="Audit an exported SRT")
    parser.add_argument("srt", help="Path to the SRT file")
    parser.add_argument("--words", default=None,
                        help="Optional words cache JSON for coverage checks")
    args = parser.parse_args(argv)
    report = audit_srt(args.srt, args.words)
    line, warnings = format_report(report)
    print(line)
    for w in warnings:
        print(f"[AUDIT] WARN: {w}")
    print(json.dumps(report, ensure_ascii=False, indent=1))
    return 0 if not warnings else 1


if __name__ == "__main__":
    # UTF-8 stdout with errors="replace" — the JSON report embeds the file path.
    from tools.config import configure_stdio
    configure_stdio()
    sys.exit(main())
