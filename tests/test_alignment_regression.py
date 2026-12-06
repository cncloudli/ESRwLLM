# -*- coding: utf-8 -*-
"""End-to-end regression for the number-verbalisation alignment fix.

These tests need the source video and the pre-downloaded models, so they are
skipped unless ``ESRW_TEST_VIDEO`` points at the video:

    set ESRW_TEST_VIDEO=C:\\path\\to\\video.mp4
    python -m unittest discover -s tests -t . -v

They pin the two field failures (SRT cues 8 and 20 of the Serum 2 video):

* cue 8  "… up to 256 frames in a wavetable." must not end at 25.55 s while
  the speech continues to 28.0 s;
* cue 20 "We go up to 256." must not end at 64.13 s before the final "six".

Each case is checked twice — with the fix (numbers verbalised) and without it
(the control), so the test fails if the alignment file silently changes back
to the old behaviour.
"""

import os
import sys
import unittest
from pathlib import Path

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

VIDEO = os.environ.get("ESRW_TEST_VIDEO", "")
SKIP_REASON = ("ESRW_TEST_VIDEO is not set or the file does not exist; "
               "alignment regression needs the source video")

# The five sentences Whisper decoded for the 0.386–28.190 s window that
# contains cue 8.
CUE8_TEXT = (
    "Okay, so starting at the top, we can choose a oscillator. We have three "
    "oscillators, a noise oscillator, and then filters and subs here. And the "
    "first oscillator type is our wavetable. So if you don't know what a "
    "wavetable is, you can kind of just think of it as like a series of "
    "waveforms that you can cycle through. Each waveform is referred to as a "
    "frame and you can have, I think, up to 256 frames in a wavetable."
)
CUE8_WINDOW = (0.386, 28.190)

CUE20_TEXT = "We go up to 256."
CUE20_WINDOW = (62.4, 65.15)


@unittest.skipUnless(VIDEO and Path(VIDEO).exists(), SKIP_REASON)
class AlignmentRegressionTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import importlib.util
        import whisperx
        from whisperx.audio import load_audio

        # Import the real pipeline module (it sets the torch-hub and NLTK
        # paths at import time) and drive its alignment helper, so this test
        # covers the production code path, not a copy of it.
        spec = importlib.util.spec_from_file_location(
            "esrw_transcribe", _PROJECT_ROOT / "scripts" / "transcribe.py")
        cls.pipeline = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(cls.pipeline)

        cls.audio = load_audio(VIDEO)
        cls.whisperx = whisperx
        cls.model, cls.metadata = whisperx.load_align_model(
            language_code="en", device="cpu")

    def _align(self, text, start, end, verbalise):
        """Align one segment, optionally with the number fix applied."""
        segment = {"text": text, "start": start, "end": end}
        if verbalise:
            return self.pipeline._align_with_numbers(
                [segment], self.model, self.metadata, self.audio, "cpu")
        result = self.whisperx.align(
            [segment], self.model, self.metadata, self.audio, "cpu",
            return_char_alignments=False, print_progress=False)
        return result["segments"]

    @staticmethod
    def _words(segments):
        return [w for seg in segments for w in seg.get("words", [])]

    def test_cue8_fix_extends_tail_to_real_speech(self):
        segments = self._align(CUE8_TEXT, *CUE8_WINDOW, True)
        words = self._words(segments)
        self.assertTrue(words)
        self.assertGreaterEqual(
            words[-1]["end"], 27.5,
            f"last word ends at {words[-1]['end']:.3f}, speech continues to 28.0")
        wavetable = [w for w in words if w["word"].lower().startswith("wavetable")]
        self.assertTrue(wavetable)
        self.assertGreaterEqual(
            wavetable[-1]["start"], 26.8,
            f"'wavetable' starts at {wavetable[-1]['start']:.3f}, "
            f"real speech is at ~27.2")

    def test_cue8_control_without_fix_compresses(self):
        words = self._words(self._align(CUE8_TEXT, *CUE8_WINDOW, False))
        self.assertLessEqual(
            words[-1]["end"], 26.0,
            "control expectation changed: the raw alignment no longer "
            "compresses, so this regression test needs review")

    def test_cue20_fix_keeps_final_six(self):
        words = self._words(self._align(CUE20_TEXT, *CUE20_WINDOW, True))
        self.assertEqual(words[-1]["word"], "256.")
        self.assertGreaterEqual(
            words[-1]["end"], 64.4,
            f"'256.' ends at {words[-1]['end']:.3f}, the final 'six' is at ~64.7")

    def test_cue20_control_without_fix_compresses(self):
        words = self._words(self._align(CUE20_TEXT, *CUE20_WINDOW, False))
        self.assertLessEqual(
            words[-1]["end"], 64.0,
            "control expectation changed: the raw alignment no longer "
            "compresses, so this regression test needs review")


if __name__ == "__main__":
    unittest.main()
