# -*- coding: utf-8 -*-
"""Tests for the word-pipeline fingerprint and cross-segment dedup."""

import sys
import unittest
from pathlib import Path

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from scripts.transcribe import (
    _ast_digest,
    _dedup_cross_segment_words,
    word_pipeline_fingerprint,
)


def _seg(texts, start, end):
    return {
        "words": [{"word": t, "start": start, "end": end} for t in texts],
        "start": start,
        "end": end,
    }


def _texts(seg):
    return [w["word"] for w in seg["words"]]


class FingerprintTest(unittest.TestCase):
    def test_comment_does_not_change_ast(self):
        a = "def f(x):\n    # one\n    return x + 1\n"
        b = "def f(x):\n    # two\n    return x + 1\n"
        self.assertEqual(_ast_digest(a), _ast_digest(b))

    def test_docstring_does_not_change_ast(self):
        a = "def f(x):\n    return x + 1\n"
        b = 'def f(x):\n    """docs"""\n    return x + 1\n'
        self.assertEqual(_ast_digest(a), _ast_digest(b))

    def test_logic_change_changes_ast(self):
        a = "def f(x):\n    return x + 1\n"
        b = "def f(x):\n    return x + 2\n"
        self.assertNotEqual(_ast_digest(a), _ast_digest(b))

    def test_params_change_fingerprint(self):
        base = {"min_gap": 2.0, "conf_hard": None}
        other = {"min_gap": 1.5, "conf_hard": None}
        self.assertEqual(word_pipeline_fingerprint(base),
                         word_pipeline_fingerprint(base))
        self.assertNotEqual(word_pipeline_fingerprint(base),
                            word_pipeline_fingerprint(other))

    def test_fingerprint_is_stable_across_calls(self):
        params = {"enhance": True, "recover": True}
        self.assertEqual(word_pipeline_fingerprint(params),
                         word_pipeline_fingerprint(params))


class CrossSegmentDedupTest(unittest.TestCase):
    def test_middle_run_is_removed(self):
        # C3: the earlier segment repeats "the first slice" from the next one.
        a = _seg(["play", "the", "first", "slice", "in", "C3."], 0.0, 2.0)
        b = _seg(["the", "first", "slice", "out", "of", "all"], 2.04, 4.0)
        n = _dedup_cross_segment_words([a, b])
        self.assertEqual(n, 3)
        self.assertEqual(_texts(a), ["play", "in", "C3."])
        self.assertEqual(_texts(b), ["the", "first", "slice", "out", "of", "all"])

    def test_two_word_overlap_is_kept(self):
        a = _seg(["we", "can", "do", "it"], 0.0, 1.0)
        b = _seg(["do", "it", "now"], 1.0, 2.0)
        self.assertEqual(_dedup_cross_segment_words([a, b]), 0)
        self.assertEqual(_texts(a), ["we", "can", "do", "it"])

    def test_pause_keeps_a_real_repetition(self):
        a = _seg(["no", "no", "no"], 0.0, 1.0)
        b = _seg(["no", "no", "no"], 3.0, 4.0)     # 2 s apart
        self.assertEqual(_dedup_cross_segment_words([a, b]), 0)

    def test_short_segments_are_ignored(self):
        a = _seg(["Okay."], 0.0, 0.3)
        b = _seg(["Okay.", "so", "then"], 0.3, 1.0)
        self.assertEqual(_dedup_cross_segment_words([a, b]), 0)

    def test_later_copy_always_survives(self):
        a = _seg(["x", "is", "basically", "the", "same"], 0.0, 1.0)
        b = _seg(["is", "basically", "the", "same"], 1.0, 2.0)
        _dedup_cross_segment_words([a, b])
        self.assertEqual(_texts(b), ["is", "basically", "the", "same"])


if __name__ == "__main__":
    unittest.main()
