"""Captions highlight the word being spoken: word times from Whisper on the dub track, matched to the caption's own
words; a missed word gets a time between its neighbours."""
import unittest

from dubber.deendub_style import HIGHLIGHT, caption_image
from dubber.render import word_starts


class WordStartsTests(unittest.TestCase):
    def test_heard_words_give_the_times_and_missed_words_fall_between(self):
        cues = [(10.0, 14.0, "Allah hears and sees everything.", "")]
        heard = [(10.2, 10.6, "Allah"), (10.7, 11.0, "hears"), (11.0, 11.2, "and"), (12.5, 13.5, "everything.")]
        starts = word_starts(cues, heard)[0]
        self.assertEqual(starts[:3], [10.2, 10.7, 11.0])
        self.assertTrue(11.0 < starts[3] < 12.5)          # "sees" was not heard: between "and" and "everything"
        self.assertEqual(starts[4], 12.5)

    def test_words_spelled_differently_or_heard_elsewhere_do_not_break_the_order(self):
        cues = [(0.0, 3.0, "Subhanallah, how great.", ""), (3.0, 6.0, "Next line here.", "")]
        heard = [(0.1, 0.9, "Subhan"), (0.9, 1.4, "Allah,"), (1.5, 1.8, "how"), (1.9, 2.4, "great."),
                 (3.2, 3.5, "Next"), (3.6, 3.8, "line"), (3.9, 4.3, "here.")]
        out = word_starts(cues, heard)
        self.assertEqual(out[0][1:], [1.5, 1.9])
        self.assertTrue(0.0 <= out[0][0] < 1.5)
        self.assertEqual(out[1], [3.2, 3.6, 3.9])
        for times in out.values():
            self.assertEqual(times, sorted(times))

    def test_nothing_heard_spreads_the_words_over_the_caption(self):
        starts = word_starts([(5.0, 7.0, "one two three", "")], [])[0]
        self.assertEqual(starts[0], 5.0)
        self.assertTrue(5.0 < starts[1] < starts[2] < 7.0)


class HighlightDrawingTests(unittest.TestCase):
    def test_only_the_highlighted_image_has_orange_text(self):
        def orange(img):
            return sum(1 for p in img.getdata() if abs(p[0] - HIGHLIGHT[0]) < 20 and abs(p[1] - HIGHLIGHT[1]) < 30
                       and p[2] < 80 and p[3] > 200)
        plain = caption_image("Allah hears and sees", 720, 1280)
        lit = caption_image("Allah hears and sees", 720, 1280, highlight=1)
        self.assertEqual(orange(plain[0]), 0)
        self.assertGreater(orange(lit[0]), 50)
        self.assertEqual((plain[1], plain[2], plain[0].size), (lit[1], lit[2], lit[0].size))   # same place, same box



class UrduHighlightTests(unittest.TestCase):
    def test_each_word_mask_sits_on_its_word_right_to_left(self):
        """libass moved a word coloured apart to the far end of a right-to-left line (job youtube_com_20261020-171631);
        with the style's Encoding -1 every word mask lies inside the whole caption, first word rightmost."""
        import pathlib, tempfile, types
        import numpy as np
        from dubber.deendub_style import shaped_masks
        with tempfile.TemporaryDirectory() as d:
            job = types.SimpleNamespace(path=lambda *p: pathlib.Path(d).joinpath(*p))
            text = "اور ایسا مقررہ وقت اچانک آتا ہے"
            (whole,), (words,) = shaped_masks(job, [text], 608, 52, "Noto Naskh Arabic", 520, words=True)
            w = np.array(whole) > 40
            lefts = []
            for m in words:
                m = np.array(m) > 40
                self.assertGreater((m & w).sum() / m.sum(), 0.9)
                lefts.append(np.nonzero(m)[1].min())
            self.assertEqual(lefts, sorted(lefts, reverse=True))


if __name__ == "__main__":
    unittest.main()
