"""Honorifics every Muslim knows (تعالى, صلى الله عليه وسلم …) play in the speaker's Arabic when keep_honorifics is on."""
import unittest

import numpy as np

from dubber import checks, pipeline
from dubber.config import Settings


class HonorificPromptTests(unittest.TestCase):
    def test_the_replaced_sentence_is_in_the_dhikr_task(self):
        self.assertIn(pipeline.HONORIFICS_TRANSLATED, pipeline.DHIKR_TASK)

    def test_kept_honorifics_are_marked_like_dhikr(self):
        task = pipeline.dhikr_task(Settings(keep_honorifics=True))
        self.assertNotIn("are not dhikr: translate them", task)
        self.assertIn("{{قال تعالى|He, the Exalted, said}}", task)          # the verb said in the same breath goes in
        self.assertIn("{{الله سبحانه وتعالى|Allah, glorified and exalted,}}", task)
        self.assertIn("only exception", task)

    def test_off_keeps_translating_them(self):
        self.assertEqual(pipeline.dhikr_task(Settings(keep_honorifics=False)), pipeline.DHIKR_TASK)

    def test_french_and_other_languages_follow_the_setting(self):
        self.assertIn("{{قال تعالى|", pipeline._dhikr_task_fr(pipeline.dhikr_task(Settings(keep_honorifics=True))))
        self.assertIn("Short honorifics", pipeline.target_translation_prompt("es", True, keep_honorifics=True))
        self.assertNotIn("Short honorifics", pipeline.target_translation_prompt("es", True, keep_honorifics=False))

    def test_a_marked_honorific_splits_into_english_then_original_arabic(self):
        parts = checks.dhikr_parts("So He said, {{تعالى|the Exalted}}:")
        self.assertEqual([p[0] for p in parts], ["en", "ar", "en"])
        self.assertEqual(parts[1][1], "تعالى")
        self.assertEqual(checks.spoken("So He said, {{تعالى|the Exalted}}:"), "So He said, the Exalted:")


class ShortLeadInTests(unittest.TestCase):
    def test_a_short_lead_in_before_kept_arabic_plays_in_the_original(self):
        import tempfile
        with tempfile.TemporaryDirectory() as directory:
            job = pipeline.Job(directory)
            job.data = {"direction": "ar-en", "pieces": [], "units": [
                {"id": 1, "start": 0.0, "end": 4.0, "speaker": "S1", "ar": "كلام", "en": "A full sentence of narration here."},
                {"id": 2, "start": 4.0, "end": 4.6, "speaker": "S1", "ar": "لماذا قال", "en": "Why He said:"},
                {"id": 3, "start": 4.6, "end": 6.0, "speaker": "S1", "ar": "ينزل الغيث", "en": "He sends down the rain",
                 "keep_original": True}]}
            self.assertTrue(pipeline.absorb_short_leadins(job, log=lambda *_: None, s=Settings(max_speedup=1.5)))
            self.assertEqual([u["id"] for u in job.units], [1, 2])
            kept = job.units[1]
            self.assertTrue(kept["keep_original"])
            self.assertEqual((kept["start"], kept["ar"]), (4.0, "لماذا قال ينزل الغيث"))   # its Arabic plays ...
            self.assertEqual(kept["en"], "He sends down the rain")
            self.assertTrue(job.units[0]["en"].endswith("narration here. Why He said:"))   # ... its meaning is said

    def test_narration_with_time_of_its_own_stays_english(self):
        fast = Settings(max_speedup=1.5)
        self.assertFalse(pipeline._too_short_to_voice("Why He said:", 1.2, fast))
        # longer English carries meaning: shortened later, never swapped for Arabic
        self.assertFalse(pipeline._too_short_to_voice("and then the Prophet said to them", 0.5, fast))
        self.assertTrue(pipeline._too_short_to_voice("So His saying,", 0.3, fast))

    def test_the_rule_follows_the_speed_up_setting(self):
        # "Why He said:" takes ~0.94 s at a natural pace: in 0.7 s it fits at 1.5x, not at 1.25x
        self.assertFalse(pipeline._too_short_to_voice("Why He said:", 0.7, Settings(max_speedup=1.5)))
        self.assertTrue(pipeline._too_short_to_voice("Why He said:", 0.7, Settings(max_speedup=1.25)))


class SoundOnlyLineTests(unittest.TestCase):
    def test_a_lone_letter_or_drawn_out_sound_has_no_words(self):
        for text in ("ا", "آآآ", "♫", "[S1] ا", "مم"):
            self.assertTrue(pipeline._no_words(text), text)
        for text in ("لا", "السَّلَامُ عَلَيْكُمْ", "قال"):
            self.assertFalse(pipeline._no_words(text), text)


class NestedPieceTests(unittest.TestCase):
    def test_a_verse_inside_a_kept_line_is_not_played_twice(self):
        import tempfile
        from unittest.mock import patch
        with tempfile.TemporaryDirectory() as directory:
            job = pipeline.Job(directory)
            job.data = {"recitations": [{"start": 2.0, "end": 3.0, "text": "أن لا إله إلا أنت"}], "units": [
                {"id": 1, "start": 0.0, "end": 4.4, "keep_original": True, "tts": {"wav": "a.wav", "original": True}}]}
            with patch.object(pipeline, "original_slice", return_value=np.zeros(10, dtype=np.float32)):
                self.assertEqual([u["id"] for u in pipeline.track_units(job)], [1])


class QuotedQuranTests(unittest.TestCase):
    VERSE = [__import__("dubber.quran", fromlist=["keys"]).keys("وَلَٰكِن يُنَزِّلُ بِقَدَرٍ مَّا يَشَاءُ إِنَّهُ بِعِبَادِهِ خَبِيرٌ بَصِيرٌ")]

    def test_quoted_verse_words_are_found_and_ordinary_words_are_not(self):
        runs = pipeline.quoted_quran("طَيِّبٌ، لِمَاذَا قَالَ: خَبِيرٌ بَصِيرٌ؟ خَبِيرٌ مَعْنَاهُ الْعَالِمُ", self.VERSE)
        self.assertEqual([" ".join(r) for r in runs], ["خَبِيرٌ بَصِيرٌ؟", "خَبِيرٌ"])
        self.assertEqual(pipeline.quoted_quran("وَهَذَا مَا يَشَاءُ النَّاسُ", self.VERSE), [])   # «ما يشاء»: common words

    def test_a_translation_that_replaced_them_is_flagged_and_one_that_kept_them_is_not(self):
        import tempfile
        from unittest.mock import patch
        with tempfile.TemporaryDirectory() as directory:
            job = pipeline.Job(directory)
            line = {"start": 0, "end": 5, "ar": "لِمَاذَا قَالَ: خَبِيرٌ بَصِيرٌ؟"}
            job.data = {"direction": "ar-en", "units": [
                dict(line, id=1, en="Why did He say: All-Aware, All-Seeing?"),
                dict(line, id=2, en="Why did He say: «خَبِيرٌ بَصِيرٌ»?")]}
            with patch.object(pipeline, "video_verses", return_value=self.VERSE):
                self.assertEqual(pipeline.flag_quoted_quran(job), 1)
            self.assertTrue(job.units[0]["warnings"][0].startswith("Quran words «خَبِيرٌ بَصِيرٌ؟»"))
            self.assertFalse(job.units[1].get("warnings"))

    def test_the_translator_is_told_to_keep_quoted_quran_words(self):
        from dubber.arabic_terms import ARABIC_TERMS_TASK
        self.assertIn("Words of the Quran that the speaker quotes", ARABIC_TERMS_TASK)


if __name__ == "__main__":
    unittest.main()
