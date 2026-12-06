"""Time-formatting utilities for SRT output."""

# Minimum on-screen duration of one subtitle cue, in seconds.  Used only as a
# last-resort repair when a cue arrives with ``end <= start`` (which makes
# Premiere reject the rest of an SRT import).  40 ms is one frame at 25 fps
# and slightly more than one at 30 fps, so it survives millisecond rounding.
MIN_CUE_DUR = 0.04


def format_srt_time(seconds: float) -> str:
    """Convert seconds (float) to SRT timestamp format HH:MM:SS,mmm."""
    total_ms = max(0, int(round(float(seconds) * 1000)))
    hours, rem = divmod(total_ms, 3_600_000)
    minutes, rem = divmod(rem, 60_000)
    secs, ms = divmod(rem, 1_000)
    return f"{hours:02d}:{minutes:02d}:{secs:02d},{ms:03d}"
