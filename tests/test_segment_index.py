# -*- coding: utf-8 -*-
"""Tests for the segment index model, pause split, orphan merge and dedup."""

import io
import sys
import unittest
from contextlib import redirect_stdout
from pathlib import Path

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

import tools.segment as segment
from tools.segment import MIN_DISPLAY


def _w(text, start, end):
    return {"text": text, "start": start, "end": end}


class PartitionTest(unittest.TestCase):
    def test_contiguous_segments_pass(self):
        segs = [{"ws": 0, "we": 3, "text": "a b c"},
                {"ws": 3, "we": 5, "text": "d e"}]
        with redirect_stdout(io.StringIO()) as buf:
            self.assertTrue(segment._check_partition(segs, 5))
        self.assertIn("partition OK", buf.getvalue())

    def test_gap_fails(self):
        segs = [{"ws": 0, "we": 2, "text": "a b"},
                {"ws": 3, "we": 5, "text": "d e"}]
        with redirect_stdout(io.StringIO()) as buf:
            self.assertFalse(segment._check_partition(segs, 5))
        self.assertIn("partition broken", buf.getvalue())

    def test_missing_indices_fails(self):
        segs = [{"text": "a b", "start": 0, "end": 1}]
        with redirect_stdout(io.StringIO()):
            self.assertFalse(segment._check_partition(segs, 2))


class PauseSplitIndexTest(unittest.TestCase):
    def test_pause_split_preserves_indices(self):
        words = [_w("a", 0.0, 0.4), _w("b", 2.0, 2.4), _w("c", 2.5, 2.9)]
        seg = {"text": "a b c", "ws": 0, "we": 3,
               "start": 0.0, "end": 2.9}
        out, n = segment._pause_split([seg], words)
        self.assertEqual(n, 1)
        self.assertEqual([(s["ws"], s["we"]) for s in out], [(0, 1), (1, 3)])
        self.assertEqual([s["text"] for s in out], ["a", "b c"])


class OrphanMergeTest(unittest.TestCase):
    """Sub-MIN_DISPLAY cues merge into the next cue only when it is too close."""

    def _segments(self):
        return [
            {"text": "prev", "ws": 0, "we": 1, "start": 0.0, "end": 1.0},
            {"text": "Okay.", "ws": 1, "we": 2, "start": 1.0, "end": 1.05},
            {"text": "So you can see.", "ws": 2, "we": 6,
             "start": 1.05, "end": 3.0},
        ]

    def test_adjacent_short_cue_merges_next(self):
        out, n = segment._merge_orphans(self._segments(), 25, 100)
        self.assertEqual(n, 1)
        self.assertEqual([s["text"] for s in out],
                         ["prev", "Okay. So you can see."])
        self.assertEqual((out[1]["ws"], out[1]["we"]), (1, 6))
        self.assertAlmostEqual(out[1]["start"], 1.0)
        self.assertAlmostEqual(out[1]["end"], 3.0)

    def test_not_adjacent_stays_standalone(self):
        segs = self._segments()
        segs[2]["start"] = 1.5          # 0.45 s after the fragment
        out, n = segment._merge_orphans(segs, 25, 100)
        self.assertEqual(n, 0)
        self.assertEqual(len(out), 3)

    def test_cue_at_display_floor_stays_standalone(self):
        segs = self._segments()
        segs[1]["end"] = 1.3            # 0.3 s: readable on its own
        segs[2]["start"] = 1.3
        out, n = segment._merge_orphans(segs, 25, 100)
        self.assertEqual(n, 0)
        self.assertEqual(len(out), 3)

    def test_gap_at_display_floor_is_not_adjacent(self):
        segs = self._segments()
        segs[2]["start"] = segs[1]["start"] + MIN_DISPLAY   # exactly 0.2 s
        out, n = segment._merge_orphans(segs, 25, 100)
        self.assertEqual(n, 0)

    def test_gap_below_display_floor_merges(self):
        segs = self._segments()
        segs[2]["start"] = segs[1]["start"] + 0.15
        out, n = segment._merge_orphans(segs, 25, 100)
        self.assertEqual(n, 1)

    def test_size_guard_blocks_merge(self):
        out, n = segment._merge_orphans(self._segments(), 4, 100)
        self.assertEqual(n, 0)
        self.assertEqual(len(out), 3)

    def test_no_next_cue_stays(self):
        segs = [{"text": "Okay.", "ws": 0, "we": 1,
                 "start": 0.0, "end": 0.05}]
        out, n = segment._merge_orphans(segs, 25, 100)
        self.assertEqual(n, 0)
        self.assertEqual(len(out), 1)


class NearDuplicateTest(unittest.TestCase):
    def test_drops_earlier_overlapping_duplicate(self):
        segs = [
            {"text": "this is good place to do it.", "ws": 0, "we": 7,
             "start": 3882.664, "end": 3884.125},
            {"text": "a good place to do it.", "ws": 7, "we": 13,
             "start": 3883.086, "end": 3884.908},
        ]
        out, n = segment._dedup_near_duplicate_segments(segs)
        self.assertEqual(n, 1)
        self.assertEqual([s["text"] for s in out], ["a good place to do it."])

    def test_keeps_real_repetition_without_overlap(self):
        segs = [
            {"text": "Okay.", "ws": 0, "we": 1, "start": 10.0, "end": 10.3},
            {"text": "Okay.", "ws": 1, "we": 2, "start": 10.4, "end": 10.7},
        ]
        out, n = segment._dedup_near_duplicate_segments(segs)
        self.assertEqual(n, 0)
        self.assertEqual(len(out), 2)


if __name__ == "__main__":
    unittest.main()
