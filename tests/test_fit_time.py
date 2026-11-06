"""Fitting a dubbed line to the speaker's own time, in any direction (job x_com_20261102-114559, English -> Arabic)."""
import unittest
from unittest.mock import MagicMock, patch

from dubber import pipeline


class FakeJob:
    def __init__(self, units, direction="en-ar"):
        self.units = units
        self.data = {"duration": 100, "direction": direction, "translation_model": "m"}

    def path(self, *parts):
        return MagicMock()

    def save(self):
        pass


class SpeakerTime(unittest.TestCase):
    def test_a_long_pause_inside_a_line_is_not_the_speakers_time(self):
        u = {"start": 381.35, "end": 410.13, "segs": [[381.4, 382.3, "but"], [384.3, 384.7, "endow"],
                                                       [385.1, 387.6, "us with this life"], [409.4, 410.1, "They had"]]}
        self.assertAlmostEqual(pipeline.speech_time(u), 4.5 + 0.8 + 0.4 + 0.8, places=2)

    def test_without_word_timings_the_whole_line_counts(self):
        self.assertEqual(pipeline.speech_time({"start": 2, "end": 5}), 3)

    def test_room_is_the_speakers_time_plus_a_little_even_before_a_silence(self):
        units = [{"id": 1, "start": 16.24, "end": 18.65, "segs": [[16.24, 18.65, "x"]]},
                 {"id": 2, "start": 21.33, "end": 22.9, "segs": [[21.33, 22.9, "y"]]},
                 {"id": 3, "start": 23.0, "end": 30, "segs": [[23.0, 30, "z"]]}]
        job = FakeJob(units)
        room, spoken = pipeline.line_room(job, units[0])
        self.assertAlmostEqual(spoken, 2.41, places=2)
        self.assertAlmostEqual(room, 2.41 + 0.7, places=2)                 # not the 4.97 s up to line 2
        self.assertAlmostEqual(pipeline.line_room(job, units[1])[0], 23.0 - 21.33 - .1)  # reserve only the actual source gap
        self.assertAlmostEqual(pipeline.line_room(job, units[2])[0], 7 * 1.2, places=2)

    def test_arabic_lines_have_words(self):
        self.assertEqual(len(pipeline.language_words("وقبل أن تغرب الشمس كانوا شهداء.")), 6)
        self.assertEqual(pipeline.words("وقبل أن تغرب الشمس"), [])          # why the fitting saw every Arabic line as 1 word


class RewriteLanguage(unittest.TestCase):
    def rewrite(self, direction, task):
        units = [{"id": 1, "start": 0, "end": 5, "ar": "but endow us with this life", "en": "ولكن هب لنا هذه الحياة"}]
        job = FakeJob(units, direction)
        llm = MagicMock()
        llm.chat.return_value = '[{"id": 1, "en": "ولكن هب لنا هذه الحياة الدنيا"}]'
        with patch.object(pipeline, "ChatLLM") as chat, patch.object(pipeline, "gpu_for_llm"), \
                patch.object(pipeline, "is_local", return_value=False):
            chat.for_settings.return_value = llm
            pipeline._rewrite(job, MagicMock(free_vram_between_stages=False), {1: 8}, task, "about {} words",
                              "Writing fuller", "fuller", lambda *a, **k: None, [], None)
        return llm.chat.call_args.args[1], units[0]["en"]

    def test_english_to_arabic_asks_for_arabic(self):
        for task in (pipeline.LENGTHEN, pipeline.SHORTEN):
            system, text = self.rewrite("en-ar", task)
            self.assertIn("Write every line in Arabic, never in English", system)
            self.assertNotIn("the English follows the Arabic", system)
            self.assertNotIn("English dubbing lines", system)
        self.assertEqual(text, "ولكن هب لنا هذه الحياة الدنيا")

    def test_arabic_to_english_keeps_its_own_prompt(self):
        system, _ = self.rewrite("ar-en", pipeline.LENGTHEN)
        self.assertTrue(system.startswith(pipeline.LENGTHEN))


if __name__ == "__main__":
    unittest.main()
