"""MOSS-Audio (hearing the tone) runs only when a Breeze voice will use it."""
import unittest
from unittest.mock import patch

from dubber import pipeline
from dubber.config import Settings


class ToneSkip(unittest.TestCase):
    def settings(self, engine):
        s = Settings()
        s.tone_from_audio = True
        s.voices = {"S1": {"engine": engine, "voice": "clone"}}
        return s

    def test_skipped_for_higgs_used_for_breeze(self):
        with patch("pathlib.Path.exists", return_value=True):
            self.assertFalse(pipeline.tone_ready(self.settings("higgs")))
            self.assertTrue(pipeline.tone_ready(self.settings("breeze")))

    def test_no_tone_stage_listed_for_higgs(self):
        with patch("pathlib.Path.exists", return_value=True):
            keys = [k for k, _label in pipeline.prepare_stages(self.settings("higgs"))]
        self.assertNotIn("tone", keys)


if __name__ == "__main__":
    unittest.main()
