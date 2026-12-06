# -*- coding: utf-8 -*-
"""Tests for Phase 9 conjunction-fragment merge batching.

The field failure: ``_classify_conj_merge`` sent all ~164 candidate pairs in
one request (≈6,800 tokens) against the local model's 4k context, every retry
failed, and Phase 9 silently degraded to Phase 10.
"""

import sys
import unittest
from pathlib import Path
from unittest import mock

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

import tools.segment as segment


class FakeLLM:
    """Minimal stand-in for LLMCall.chat, recording every request."""

    def __init__(self, reply=None, fail_marker=None):
        self.calls = []
        self.reply = reply
        self.fail_marker = fail_marker

    def chat(self, system, user, max_tokens=None, temperature=0,
             cache_prompt=True):
        self.calls.append({"user": user, "max_tokens": max_tokens})
        if self.fail_marker and self.fail_marker in user:
            return None
        if self.reply is not None:
            return self.reply
        n = user.count("Item ")
        return ", ".join(["CONTINUATION"] * n)


class Phase9BatchingTest(unittest.TestCase):
    def test_batches_all_items_and_preserves_order(self):
        items = [(f"prev {i}", f"and current {i}") for i in range(45)]
        llm = FakeLLM(reply=None)

        with mock.patch.object(segment.time, "sleep", lambda _s: None):
            results = segment._classify_conj_merge(llm, items)

        self.assertEqual(len(results), 45)
        self.assertTrue(all(results))
        # 45 items / 20 per batch = 3 calls
        self.assertEqual(len(llm.calls), 3)
        self.assertEqual([c["max_tokens"] for c in llm.calls],
                         [segment._P9_MAX_TOKENS] * 3)
        # No request may contain more than the batch size.
        for call in llm.calls:
            self.assertLessEqual(call["user"].count("Item "),
                                 segment._P9_BATCH_SIZE)

    def test_failed_batch_keeps_its_fragments_separate(self):
        items = [(f"prev {i}", f"and current {i}") for i in range(45)]
        llm = FakeLLM(reply=None, fail_marker="and current 25")

        with mock.patch.object(segment.time, "sleep", lambda _s: None):
            results = segment._classify_conj_merge(llm, items)

        self.assertEqual(len(results), 45)
        self.assertTrue(all(results[:20]))
        self.assertFalse(any(results[20:40]))
        self.assertTrue(all(results[40:]))

    def test_new_sentence_labels_are_false(self):
        items = [("a", "and b"), ("c", "so d")]
        llm = FakeLLM(reply="CONTINUATION, NEW_SENTENCE")
        self.assertEqual(segment._classify_conj_merge(llm, items),
                         [True, False])

    def test_newline_format_is_accepted(self):
        items = [("a", "and b"), ("c", "but d"), ("e", "so f")]
        llm = FakeLLM(reply="CONTINUATION\nNEW_SENTENCE\nCONTINUATION")
        self.assertEqual(segment._classify_conj_merge(llm, items),
                         [True, False, True])

    def test_empty_items_makes_no_call(self):
        llm = FakeLLM()
        self.assertEqual(segment._classify_conj_merge(llm, []), [])
        self.assertEqual(llm.calls, [])

    def test_batch_size_is_small_enough_for_local_context(self):
        # 20 pairs × ~40 tokens/pair + system prompt stays well under 4096.
        self.assertLessEqual(segment._P9_BATCH_SIZE, 32)
        self.assertLessEqual(segment._P9_MAX_TOKENS, 128)


class PauseSplitTest(unittest.TestCase):
    @staticmethod
    def _w(text, start, end):
        return {"text": text, "start": start, "end": end}

    def test_splits_at_long_silence(self):
        words = [self._w("keep", 0.0, 0.4),
                 self._w("this", 0.45, 0.7),
                 self._w("Again.", 3.0, 3.4)]
        seg = {"text": "keep this Again.", "start": 0.0, "end": 3.4}
        out, n = segment._pause_split([seg], words)
        self.assertEqual(n, 1)
        self.assertEqual([s["text"] for s in out], ["keep this", "Again."])
        self.assertAlmostEqual(out[0]["end"], 0.7)
        self.assertAlmostEqual(out[1]["start"], 3.0)

    def test_no_split_when_gap_is_short(self):
        words = [self._w("a", 0.0, 0.4), self._w("b", 0.6, 0.9)]
        seg = {"text": "a b", "start": 0.0, "end": 0.9}
        out, n = segment._pause_split([seg], words)
        self.assertEqual(n, 0)
        self.assertEqual(out, [seg])

    def test_multiple_pauses(self):
        words = [self._w("a", 0.0, 0.4),
                 self._w("b", 2.5, 2.9),
                 self._w("c", 5.0, 5.4)]
        seg = {"text": "a b c", "start": 0.0, "end": 5.4}
        out, n = segment._pause_split([seg], words)
        self.assertEqual(n, 1)
        self.assertEqual([s["text"] for s in out], ["a", "b", "c"])

    def test_text_is_preserved(self):
        words = [self._w("one", 0.0, 0.3), self._w("two", 2.0, 2.3)]
        seg = {"text": "one two", "start": 0.0, "end": 2.3}
        out, _ = segment._pause_split([seg], words)
        self.assertEqual(" ".join(s["text"] for s in out), "one two")

    def test_overlapping_segments_do_not_duplicate_words(self):
        # Large seam inversion: segment A ends later than segment B starts, and
        # B's last word ends within the 50 ms match tolerance of A's end.
        # Locating by timestamp grabbed B's words and duplicated
        # "the first slice" at the end of A.
        words = [
            {"text": "in", "start": 1841.518, "end": 1841.658},
            {"text": "C3.", "start": 1841.678, "end": 1841.718},
            {"text": "the", "start": 1840.018, "end": 1840.158},
            {"text": "first", "start": 1840.258, "end": 1840.619},
            {"text": "slice", "start": 1840.939, "end": 1841.680},
        ]
        segs = [
            {"text": "in C3.", "start": 1841.518, "end": 1841.718},
            {"text": "the first slice", "start": 1840.018, "end": 1841.680},
        ]
        out, _ = segment._pause_split(segs, words)
        self.assertEqual([s["text"] for s in out], ["in C3.", "the first slice"])
        self.assertEqual(sum(len(s["text"].split()) for s in out),
                         sum(len(s["text"].split()) for s in segs))


class ConjMergeGuardTest(unittest.TestCase):
    def test_merge_allowed_for_adjacent_fragment(self):
        prev = {"text": "a", "start": 0.0, "end": 1.0}
        frag = {"text": "and b", "start": 1.1, "end": 1.8}
        self.assertTrue(segment._conj_merge_allowed(prev, frag, 5, 20, 25, 100))

    def test_merge_blocked_across_a_pause(self):
        prev = {"text": "a", "start": 0.0, "end": 1.0}
        frag = {"text": "and b", "start": 3.0, "end": 3.8}
        self.assertFalse(segment._conj_merge_allowed(prev, frag, 5, 20, 25, 100))

    def test_merge_blocked_by_size(self):
        prev = {"text": "a", "start": 0.0, "end": 1.0}
        frag = {"text": "and b", "start": 1.1, "end": 1.8}
        self.assertFalse(segment._conj_merge_allowed(prev, frag, 26, 20, 25, 100))
        self.assertFalse(segment._conj_merge_allowed(prev, frag, 5, 101, 25, 100))


if __name__ == "__main__":
    unittest.main()
