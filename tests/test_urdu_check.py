"""Urdu speech check: letters in order, so a small Whisper running words together still passes a good take."""
import unittest

from dubber import pipeline

LINE = "پھر آپ حاضر اور خشوع والے دل کے ساتھ نماز میں داخل ہوں گے۔"


class UrduCheck(unittest.TestCase):
    def test_good_takes_with_words_run_together_pass(self):
        # heard texts of real Urdu takes (job 20261021-205627, line 6) that the word match refused
        for heard in ("پر عب حاضر ارخشو و اوالدل کسات نماز مداخل ہونگی",
                      "پر آب حادر آل خشو و وولدل کس اعتنا ماز مداخل ہمگی"):
            self.assertGreaterEqual(pipeline.letters_said(LINE, heard), pipeline.URDU_LETTERS_MIN)

    def test_other_speech_fails(self):
        heard = "قال رسول الله صلى الله عليه وسلم إذا قمت إلى الصلاة فكبر"
        self.assertLess(pipeline.letters_said(LINE, heard), pipeline.URDU_LETTERS_MIN)
        self.assertEqual(pipeline.letters_said(LINE, ""), 0.0)

    def test_short_line_is_not_judged(self):
        self.assertEqual(pipeline.letters_said("جی ہاں", "نہیں"), 1.0)


if __name__ == "__main__":
    unittest.main()
