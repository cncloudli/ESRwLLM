# -*- coding: utf-8 -*-
"""Tests for the word/segment timestamp repairs.

Covers the failure that produced ``391 00:24:36,758 --> 00:24:36,738 Wow.``:
a decode-window seam put a word after the next one, ``fix_word_timestamps``
clamped its end to the next start, and the resulting negative duration made
Premiere drop every later caption.
"""

import io
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from tools.extract import (MIN_WORD_DUR, fix_word_timestamps,
                           sanitize_word_timings)
from tools.format import MIN_CUE_DUR
from tools.export import export_srt
from tools.segment import MIN_DISPLAY, _finalize_segments


def _w(text, start, end):
    return {"text": text, "start": start, "end": end}


class SanitizeWordTimingsTest(unittest.TestCase):
    def test_small_seam_inversion_moves_word_back(self):
        # "Wow." starts 20 ms after the next word: it must be moved back to
        # finish where the next word starts, not given a negative duration.
        words = [_w("Wow.", 1476.758, 1476.900),
                 _w("Why", 1476.738, 1476.860)]
        repairs = sanitize_word_timings(words)
        self.assertEqual(repairs, 1)
        self.assertAlmostEqual(words[0]["end"], 1476.738, places=6)
        self.assertAlmostEqual(words[0]["start"], 1476.738 - MIN_WORD_DUR,
                               places=6)
        self.assertGreater(words[0]["end"], words[0]["start"])

    def test_large_inversion_keeps_valid_duration(self):
        # A 1.66 s inversion means the alignment is stretched; keep the word's
        # own start and make it valid instead of moving it a second earlier.
        words = [_w("C3.", 1841.678, 1841.900),
                 _w("the", 1840.018, 1840.158)]
        sanitize_word_timings(words)
        self.assertAlmostEqual(words[0]["end"],
                               1841.678 + MIN_WORD_DUR, places=6)
        self.assertGreater(words[0]["end"], words[0]["start"])

    def test_plain_overlap_is_clipped(self):
        words = [_w("a", 1.5, 2.0), _w("b", 1.9, 2.4)]
        sanitize_word_timings(words)
        self.assertAlmostEqual(words[0]["end"], 1.9, places=6)
        self.assertGreater(words[0]["end"], words[0]["start"])

    def test_zero_length_word_gets_minimum(self):
        words = [_w("a", 3.0, 3.0), _w("b", 3.5, 3.8)]
        sanitize_word_timings(words)
        self.assertAlmostEqual(words[0]["end"], 3.0 + MIN_WORD_DUR, places=6)

    def test_single_word(self):
        words = [_w("Wow.", 10.0, 10.0)]
        self.assertEqual(sanitize_word_timings(words), 1)
        self.assertAlmostEqual(words[0]["end"], 10.0 + MIN_WORD_DUR, places=6)

    def test_idempotent(self):
        words = [_w("Wow.", 1476.758, 1476.900),
                 _w("Why", 1476.738, 1476.860),
                 _w("am", 1476.901, 1476.962)]
        sanitize_word_timings(words)
        self.assertEqual(sanitize_word_timings(words), 0)

    def test_fix_word_timestamps_never_negative(self):
        words = [_w("a", 1.0, 1.2), _w("Wow.", 2.0, 2.1), _w("Why", 1.98, 2.5)]
        fix_word_timestamps(words)
        for w in words:
            self.assertGreaterEqual(w["end"], w["start"] + MIN_WORD_DUR - 1e-9,
                                    w)


class CueGuardTest(unittest.TestCase):
    def test_finalize_segments_clamps_invalid_cue(self):
        segments = [{"text": "Wow.", "start": 1476.758, "end": 1476.738}]
        out = _finalize_segments(segments)
        # Invalid cue is made valid, then raised to the display floor because
        # there is no following cue to cap it.
        self.assertAlmostEqual(out[0]["end"], 1476.758 + MIN_DISPLAY, places=6)

    def test_finalize_segments_leaves_valid_cues(self):
        segments = [{"text": "ok", "start": 1.0, "end": 2.0}]
        self.assertAlmostEqual(_finalize_segments(segments)[0]["end"], 2.0)

    def test_export_srt_repairs_negative_cue(self):
        result = {"segments": [
            {"text": "before", "start": 1.0, "end": 2.0},
            {"text": "Wow.", "start": 1476.758, "end": 1476.738},
            {"text": "after", "start": 1477.0, "end": 1478.0},
        ]}
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "out.srt"
            buf = io.StringIO()
            with redirect_stdout(buf):
                export_srt(result, str(path))
            text = path.read_text(encoding="utf-8-sig")
        self.assertIn("00:24:36,758 --> 00:24:36,798", text)
        self.assertNotIn("00:24:36,738", text)
        self.assertIn("1 cue(s) had end <= start", buf.getvalue())
        self.assertEqual(text.count("-->"), 3)


if __name__ == "__main__":
    unittest.main()
