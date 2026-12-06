# -*- coding: utf-8 -*-
"""Tests for the unified cue policy (Stage 1)."""

import io
import sys
import unittest
from contextlib import redirect_stdout
from pathlib import Path

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from tools.format import MIN_CUE_DUR
from tools.segment import MIN_DISPLAY, _finalize_segments


def _seg(text, start, end):
    return {"text": text, "start": start, "end": end}


class CuePolicyTest(unittest.TestCase):
    def test_short_cue_is_extended(self):
        segs = [_seg("Yeah.", 10.0, 10.02),
                _seg("next sentence", 12.0, 13.0)]
        out = _finalize_segments(segs)
        self.assertAlmostEqual(out[0]["end"], 10.0 + MIN_DISPLAY, places=6)

    def test_short_cue_capped_by_next(self):
        segs = [_seg("Yeah.", 10.0, 10.02),
                _seg("next", 10.1, 11.0)]
        out = _finalize_segments(segs)
        self.assertAlmostEqual(out[0]["end"], 10.02, places=6)

    def test_invalid_cue_without_next_gets_display_floor(self):
        segs = [_seg("Wow.", 5.0, 4.9)]
        out = _finalize_segments(segs)
        self.assertAlmostEqual(out[0]["end"], 5.0 + MIN_DISPLAY, places=6)
        self.assertGreater(out[0]["end"], out[0]["start"])

    def test_overlap_is_clamped_to_next_start(self):
        segs = [_seg("long one", 0.0, 1.0), _seg("next", 0.8, 1.5)]
        out = _finalize_segments(segs)
        self.assertAlmostEqual(out[0]["end"], 0.8, places=6)

    def test_min_cue_dur_still_applies_when_next_starts_immediately(self):
        # Pathological: an invalid cue starts exactly where the next one does.
        # It is moved just before the next cue, so the cue stays valid and no
        # longer overlaps.
        segs = [_seg("Wow.", 5.0, 4.9), _seg("next", 5.0, 5.5)]
        out = _finalize_segments(segs)
        self.assertGreater(out[0]["end"], out[0]["start"])
        self.assertLessEqual(out[0]["end"], 5.0 + 1e-6)
        self.assertAlmostEqual(out[0]["end"] - out[0]["start"], MIN_DISPLAY,
                               places=6)

    def test_over_limit_is_reported(self):
        long_text = " ".join(["word"] * 30)
        segs = [_seg(long_text, 0.0, 20.0)]
        with redirect_stdout(io.StringIO()) as buf:
            _finalize_segments(segs, max_words=25, max_chars=100, max_dur=9.0)
        self.assertIn("over_limit=1", buf.getvalue())

    def test_valid_cue_unchanged(self):
        segs = [_seg("ok", 0.0, 1.0)]
        out = _finalize_segments(segs)
        self.assertAlmostEqual(out[0]["end"], 1.0)


if __name__ == "__main__":
    unittest.main()
