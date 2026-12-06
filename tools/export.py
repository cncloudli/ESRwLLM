"""Export subtitle data to SRT and TXT formats."""

import os
from tools.format import format_srt_time, MIN_CUE_DUR


def _segments_of(result):
    """Return the segment list from a dict-like or object-like result."""
    return (
        result.get('segments', [])
        if isinstance(result, dict)
        else getattr(result, 'segments', [])
    )


def _cue_times(start, end):
    """Return ``(start, end)`` with ``end > start``.

    A negative or zero-length cue makes Premiere abort the import and drop
    every later caption, so an invalid cue is clamped to ``MIN_CUE_DUR``
    instead of being written verbatim.  Returns ``None`` when the cue has no
    usable start time.
    """
    if start is None:
        return None
    if end is None or end <= start:
        return start, start + MIN_CUE_DUR
    return start, end


def _write_cues(segments, f, label):
    """Write SRT blocks, repairing invalid timecodes; return the fix count."""
    written = 0
    fixed = 0
    for seg in segments:
        if isinstance(seg, dict):
            text = seg.get('text', '').strip()
            start = seg.get('start')
            end = seg.get('end')
        else:
            text = getattr(seg, 'text', '').strip()
            start = getattr(seg, 'start', None)
            end = getattr(seg, 'end', None)
        if not text:
            continue
        times = _cue_times(start, end)
        if times is None:
            continue
        cue_start, cue_end = times
        if (cue_start, cue_end) != (start, end):
            fixed += 1
        written += 1
        f.write(f"{written}\n{format_srt_time(cue_start)} --> "
                f"{format_srt_time(cue_end)}\n{text}\n\n")
    if fixed:
        print(f"[{label}] {fixed} cue(s) had end <= start; clamped to "
              f"+{int(MIN_CUE_DUR * 1000)}ms")
    return fixed


def export_srt(result, output_path: str):
    """Write segments to a SRT file (with index + timestamps)."""
    with open(output_path, "w", encoding="utf-8-sig") as f:
        _write_cues(_segments_of(result), f, "SRT")


def export_txt(result, output_path: str, pure_text: bool = True):
    """Write segments to a TXT file.

    *pure_text=True*  → one segment per line (plain text, no timestamps).
    *pure_text=False* → full SRT format (index + timestamp + text).
    """
    segments = _segments_of(result)
    with open(output_path, "w", encoding="utf-8-sig") as f:
        if pure_text:
            for seg in segments:
                text = (
                    seg.get('text', '').strip()
                    if isinstance(seg, dict)
                    else getattr(seg, 'text', '').strip()
                )
                if text:
                    f.write(f"{text}\n")
        else:
            _write_cues(segments, f, "TXT")


# def export_word_level(words, output_stem, output_dir):
#     """Export word-level SRT + TXT for debugging.
#
#     Writes ``{output_dir}/{output_stem}_wl.srt`` and ``_wl.txt``
#     with one entry per word (its own timestamp + its text).
#
#     This is a **debug-only** facility — remove from production pipeline.
#     """
#     srt_path = os.path.join(output_dir, f"{output_stem}_wl.srt")
#     txt_path = os.path.join(output_dir, f"{output_stem}_wl.txt")
#
#     with open(srt_path, "w", encoding="utf-8") as f_srt, \
#             open(txt_path, "w", encoding="utf-8") as f_txt:
#         for idx, w in enumerate(words, start=1):
#             text = w["text"].strip()
#             start = w.get("start", 0)
#             end = w.get("end", start)
#             f_srt.write(f"{idx}\n{format_srt_time(start)} --> "
#                         f"{format_srt_time(end)}\n{text}\n\n")
#             f_txt.write(f"{idx:>6d}  {format_srt_time(start)} --> "
#                         f"{format_srt_time(end)}  {text}\n")
#
#     print(f"[DBG] Word-level SRT: {srt_path} ({len(words)} words)")
#     print(f"[DBG] Word-level TXT: {txt_path}")
