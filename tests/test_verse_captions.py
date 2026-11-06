"""Quran in the speaker's own voice is captioned with its verse in Saheeh International (Tanzil en.sahih): code finds
the verses the words fit, the translation model picks the verse and the recited part, and only a continuous piece of
that verse's own Saheeh text is ever shown (dubber/verses.py)."""
import types
import unittest
from unittest.mock import patch

from dubber import quran, verses
from dubber.render import cues_for, verse_cues, word_starts


class LocateTests(unittest.TestCase):
    def test_a_shared_opening_is_placed_by_the_words_after_it(self):
        self.assertEqual(quran.locate("مَا لَكُمْ لَا تَرْجُونَ لِلَّهِ وَقَارًا"), (71, 13, 13))     # was labelled 37:25
        self.assertEqual(quran.locate("ما لكم لا تناصرون"), (37, 25, 25))

    def test_a_recitation_across_two_verses_gives_the_range(self):
        self.assertEqual(quran.locate("قل هو الله احد الله الصمد"), (112, 1, 2))

    def test_a_phrase_in_several_verses_lists_them_all(self):
        refs = [quran.reference(c) for c in quran.candidates("وَاللَّهُ خَبِيرٌ بِمَا تَعْمَلُونَ")]
        self.assertIn("63:11", refs)
        self.assertGreater(len(refs), 1)


class CaptionFromTests(unittest.TestCase):
    def test_a_piece_of_the_verse_is_marked_where_it_is_cut(self):
        f = (63, 11, 11)
        self.assertEqual(verses.caption_from(f, "But never will Allah delay a soul when its time has come."),
                         "But never will Allah delay a soul when its time has come… (Quran 63:11)")
        self.assertEqual(verses.caption_from(f, "And Allah is Acquainted with what you do."),
                         "…And Allah is Acquainted with what you do. (Quran 63:11)")

    def test_wording_that_is_not_saheeh_is_refused(self):
        self.assertIsNone(verses.caption_from((63, 11, 11), "Allah will never delay anyone"))


def settings(**kw):
    return types.SimpleNamespace(**{"caption_scale": 1.0, "subtitle_chunk_chars": 60, "verse_captions": True,
                                    "llm_model": "test-model", **kw})


class AttachTests(unittest.TestCase):
    def job(self):
        return types.SimpleNamespace(data={}, save=lambda: None)

    def test_missing_verified_translation_never_substitutes_english(self):
        units = [{"ar": "قل هو الله احد", "recitation": True, "en": "Translated meaning", "verse_en": "Old English"}]
        with patch("dubber.verses.ask") as asked:
            verses.attach(self.job(), settings(), units, language="unknown")
        asked.assert_not_called()
        self.assertNotIn("verse_en", units[0])
        self.assertEqual(units[0]["en"], "Translated meaning")

    def test_the_model_picks_the_verse_and_part_and_the_answer_is_cached(self):
        units = [{"start": 0, "ar": "ولن يؤخر الله نفساً", "recitation": True},
                 {"start": 5, "ar": "فكيف بمن هم دون ذلك", "tts": {}},
                 {"start": 9, "ar": "وَاللَّهُ خَبِيرٌ بِمَا تَعْمَلُونَ", "tts": {"original": True}},
                 {"start": 12, "ar": "لماذا قال خبير بما تعملون", "tts": {}}]
        answers = {"ولن يؤخر": ("63:11", "But never will Allah delay a soul when its time has come."),
                   "خَبِيرٌ": ("63:11", "And Allah is Acquainted with what you do.")}

        def model(job, s, arabic, cands, context, log=print, language="en"):
            verse, english = next(v for k, v in answers.items() if k in arabic)
            return next(c for c in cands if quran.reference(c) == verse), english

        job = self.job()
        with patch("dubber.verses.ask", side_effect=model) as asked:
            verses.attach(job, settings(), units)
            verses.attach(job, settings(), units)            # a re-render asks nothing
        self.assertEqual(asked.call_count, 2)
        self.assertEqual(units[0]["verse_en"], "But never will Allah delay a soul when its time has come… (Quran 63:11)")
        self.assertEqual(units[2]["verse_en"], "…And Allah is Acquainted with what you do. (Quran 63:11)")
        self.assertNotIn("verse_en", units[1])

    def test_an_unusable_answer_gives_the_whole_verse_when_only_one_fits_and_nothing_when_several_do(self):
        units = [{"start": 0, "ar": "ما لكم لا ترجون لله وقارا", "recitation": True},
                 {"start": 9, "ar": "وَاللَّهُ خَبِيرٌ بِمَا تَعْمَلُونَ", "tts": {"original": True}}]
        with patch("dubber.verses.ask", return_value=None):
            verses.attach(self.job(), settings(), units)
        self.assertTrue(units[0]["verse_en"].endswith("(Quran 71:13)"))
        self.assertNotIn("verse_en", units[1])

    def test_a_french_dub_gets_hamidullah_and_an_arabic_dub_the_quran_text(self):
        for language, start, label in [("fr", "Allah cependant", "(Coran 71:13)"), ("ar", "مَا لَكُمْ", "(القرآن 71:13)")]:
            units = [{"start": 0, "ar": "ما لكم لا ترجون لله وقارا", "recitation": True}]
            with patch("dubber.verses.ask", return_value=None):
                verses.attach(self.job(), settings(), units, language=language)
            self.assertTrue(units[0]["verse_en"].endswith(label), units[0]["verse_en"])
        units = [{"start": 0, "ar": "ولن يؤخر الله نفساً", "recitation": True}]
        piece = "Allah cependant n'accorde jamais de délai à une âme dont le terme est arrivé."
        with patch("dubber.verses.ask", return_value=((63, 11, 11), piece)):
            verses.attach(self.job(), settings(), units, language="fr")
        self.assertEqual(units[0]["verse_en"], piece[:-1] + "… (Coran 63:11)")

    def test_short_dhikr_kept_in_arabic_is_not_a_verse(self):
        units = [{"start": 0, "ar": "الحمد لله", "tts": {"original": True}}]
        with patch("dubber.verses.ask") as asked:
            verses.attach(self.job(), settings(), units)
        asked.assert_not_called()


class VerseCaptionTests(unittest.TestCase):
    def test_a_verse_caption_replaces_the_line_and_gets_no_word_highlight(self):
        units = [{"place": 0.1, "end": 2.6, "dub_end": 2.6, "recitation": True, "en": "", "ar": "x",
                  "verse_en": "What is [the matter] with you (Quran 71:13)"},
                 {"place": 3.0, "end": 5.0, "dub_end": 5.0, "en": "Who am I speaking to?", "ar": "بكلم مين"}]
        cues = cues_for(units, settings(), 6.0, 0.0)
        verse = [c for c in cues if c[0] < 3.0]
        self.assertTrue(verse and " ".join(c[2] for c in verse).endswith("(Quran 71:13)"))
        starts = word_starts(cues, [(3.1, 3.3, "Who"), (3.3, 3.4, "am"), (3.4, 3.5, "I"), (3.5, 3.9, "speaking"), (3.9, 4.1, "to?")])
        self.assertFalse(set(range(len(verse))) & set(starts))
        self.assertIn(len(cues) - 1, starts)

    def test_a_recitation_without_a_verse_caption_has_no_subtitle(self):
        units = [{"place": 0.1, "end": 2.6, "recitation": True, "en": "", "ar": "x"}]
        self.assertEqual(cues_for(units, settings(), 3.0, 0.0), [])

    def test_every_piece_of_a_long_verse_caption_counts_as_verse(self):
        cues = [(0.0, 1.0, "First part of the verse", ""), (1.0, 2.0, "and its end (Quran 2:255)", ""),
                (2.5, 3.0, "Next line", "")]
        self.assertEqual(verse_cues(cues), {0, 1})


if __name__ == "__main__":
    unittest.main()
