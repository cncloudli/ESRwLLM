# -*- coding: utf-8 -*-
"""Unit tests for the number verbalisation used before forced alignment."""

import sys
import unittest
from pathlib import Path

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from tools.extract import fix_word_timestamps
from tools.number_align import (collapse_numbers, expand_numbers,
                                spoken_number)


class SpokenNumberTest(unittest.TestCase):
    def test_integer(self):
        self.assertEqual(spoken_number("256"),
                         ["two", "hundred", "and", "fifty", "six"])

    def test_integer_with_punctuation(self):
        self.assertEqual(spoken_number("256."),
                         ["two", "hundred", "and", "fifty", "six"])

    def test_small_integer(self):
        self.assertEqual(spoken_number("12"), ["twelve"])

    def test_thousands_separator(self):
        self.assertEqual(spoken_number("1,000"), ["one", "thousand"])

    def test_thousands_with_remainder(self):
        self.assertEqual(spoken_number("1256"),
                         ["one", "thousand", "two", "hundred", "and",
                          "fifty", "six"])

    def test_ordinal(self):
        self.assertEqual(spoken_number("21st"), ["twenty", "first"])
        self.assertEqual(spoken_number("1st"), ["first"])

    def test_percent(self):
        self.assertEqual(spoken_number("50%"), ["fifty", "percent"])

    def test_decimal(self):
        self.assertEqual(spoken_number("3.5"), ["three", "point", "five"])
        self.assertEqual(spoken_number("3.05"),
                         ["three", "point", "zero", "five"])

    def test_leading_zeros_are_digits(self):
        self.assertEqual(spoken_number("007"),
                         ["zero", "zero", "seven"])

    def test_decade(self):
        self.assertEqual(spoken_number("1990s"), ["nineteen", "nineties"])
        self.assertEqual(spoken_number("80s"), ["eighties"])

    def test_year(self):
        self.assertEqual(spoken_number("1985"),
                         ["nineteen", "eighty", "five"])

    def test_short_alphanumeric(self):
        self.assertEqual(spoken_number("3D"), ["three", "d"])

    def test_non_numeric_untouched(self):
        for token in ("hello", "MP3", "20-30", "Serum"):
            self.assertIsNone(spoken_number(token), token)

    def test_currency_symbol_is_dropped_for_alignment(self):
        # The collapse step restores "$20"; only the alignment text loses the
        # symbol (a wildcard digit would be worse than a slightly short
        # phrase).
        self.assertEqual(spoken_number("$20"), ["twenty"])


class ExpandCollapseTest(unittest.TestCase):
    def test_expand_no_numbers(self):
        text = "we can choose a oscillator."
        expanded, plan = expand_numbers(text)
        self.assertEqual(expanded, text)
        self.assertIsNone(plan)

    def test_expand_owner_map(self):
        expanded, plan = expand_numbers("up to 256 frames.")
        self.assertEqual(expanded, "up to two hundred and fifty six frames.")
        self.assertEqual(plan["orig"], ["up", "to", "256", "frames."])
        self.assertEqual(plan["owner"], [0, 1, 2, 2, 2, 2, 2, 3])

    def test_collapse_restores_original_token(self):
        expanded, plan = expand_numbers("up to 256 frames.")
        words = [
            {"word": "up", "start": 1.0, "end": 1.2, "score": 0.9},
            {"word": "to", "start": 1.2, "end": 1.4, "score": 0.9},
            {"word": "two", "start": 1.4, "end": 1.6, "score": 0.8},
            {"word": "hundred", "start": 1.6, "end": 1.9, "score": 0.8},
            {"word": "and", "start": 1.9, "end": 2.0, "score": 0.8},
            {"word": "fifty", "start": 2.0, "end": 2.3, "score": 0.8},
            {"word": "six", "start": 2.3, "end": 2.6, "score": 0.8},
            {"word": "frames.", "start": 2.8, "end": 3.2, "score": 0.9},
        ]
        subs = [{"start": 1.0, "end": 3.2, "text": expanded, "words": words}]
        out = collapse_numbers(subs, plan)
        self.assertIsNotNone(out)
        merged = out[0]["words"]
        self.assertEqual([w["word"] for w in merged],
                         ["up", "to", "256", "frames."])
        self.assertEqual(merged[2]["start"], 1.4)
        self.assertEqual(merged[2]["end"], 2.6)

    def test_collapse_mismatch_returns_none(self):
        _, plan = expand_numbers("up to 256 frames.")
        subs = [{"start": 0, "end": 1, "text": "x",
                 "words": [{"word": "up", "start": 0, "end": 0.1}]}]
        self.assertIsNone(collapse_numbers(subs, plan))


class TimestampFixTest(unittest.TestCase):
    def test_number_word_not_clipped(self):
        # "256." is one token spanning five spoken words; fix_word_timestamps
        # must leave it alone instead of clipping it to the local word rate.
        words = [
            {"text": "up", "start": 0.0, "end": 0.2},
            {"text": "to", "start": 0.2, "end": 0.4},
            {"text": "256.", "start": 0.4, "end": 1.8},
            {"text": "frames", "start": 2.0, "end": 2.2},
            {"text": "in", "start": 2.2, "end": 2.3},
            {"text": "a", "start": 2.3, "end": 2.4},
            {"text": "wavetable.", "start": 2.4, "end": 2.9},
        ]
        fix_word_timestamps(words)
        self.assertEqual(words[2]["end"], 1.8)


if __name__ == "__main__":
    unittest.main()
