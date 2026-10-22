"""Run-on check: a take that keeps talking after its line is cut just after the line's last words."""
import io
import unittest

import numpy as np
import soundfile as sf

from dubber import pipeline


def take(seconds_of_voice, sr=24000):
    t = np.arange(int(seconds_of_voice * sr)) / sr
    y = (0.3 * np.sin(2 * np.pi * 180 * t)).astype(np.float32)
    buf = io.BytesIO()
    sf.write(buf, y, sr, format="WAV", subtype="FLOAT")
    return buf.getvalue()


LINE = "and the seas and rivers flow for you, because Allah loves you."
WORDS = [(18.7, 19.2, "seas"), (20.9, 21.5, "because"), (21.5, 21.9, "Allah"), (21.9, 22.2, "loves"), (22.2, 22.4, "you.")]


class RunOn(unittest.TestCase):
    def test_babble_after_the_line_is_cut(self):
        cut = pipeline.run_on_cut(take(27.0), LINE, WORDS)        # 4.6 s of voice after "you"
        self.assertAlmostEqual(cut, 22.4 + pipeline.RUN_ON_KEEP_S, places=2)
        y, sr = sf.read(io.BytesIO(pipeline._cut_wav(take(27.0), cut)))
        self.assertAlmostEqual(len(y) / sr, cut, places=1)

    def test_a_take_that_stops_with_its_line_is_kept(self):
        self.assertIsNone(pipeline.run_on_cut(take(23.0), LINE, WORDS))     # 0.6 s after: a natural ending

    def test_an_echo_after_a_pause_is_cut(self):
        line = "My dear one, do you not understand why you are in this world?"
        words = [(4.9, 5.4, "in"), (5.44, 5.62, "this"), (5.62, 5.94, "world?"), (8.7, 9.22, "Yimaz"), (9.22, 9.74, "Yimaz"),
                 (9.74, 10.6, "Yimaz"), (10.6, 10.76, "Yimaz")]
        self.assertAlmostEqual(pipeline.run_on_cut(take(11.0), line, words), 5.94 + pipeline.RUN_ON_KEEP_S, places=2)

    def test_a_misheard_last_word_is_not_an_echo(self):
        line = "And Allah is All-Knowing, All-Wise."
        words = [(1.0, 1.3, "Allah"), (1.3, 1.5, "is"), (1.5, 1.9, "all"), (1.9, 2.3, "knowing"), (2.3, 2.7, "always.")]
        self.assertIsNone(pipeline.run_on_cut(take(2.9), line, words))

    def test_no_judgement_without_the_last_words(self):
        self.assertIsNone(pipeline.run_on_cut(take(27.0), LINE, [(1.0, 1.5, "something"), (2.0, 2.4, "else")]))


if __name__ == "__main__":
    unittest.main()
