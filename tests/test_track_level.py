"""One wrongly levelled piece must never silence the dub track (job youtube_com_20261105-223406, run 16)."""
import tempfile
import unittest

import numpy as np
import soundfile as sf

from dubber import pipeline

SR = pipeline.SR


def speech(seconds, level=0.3, seed=0):
    rng = np.random.default_rng(seed)
    return (rng.standard_normal(int(SR * seconds)) * level).astype(np.float32)


class TrackLevelTests(unittest.TestCase):
    def test_a_short_word_in_a_mostly_silent_cut_is_not_blown_up(self):
        word = speech(0.5, 0.05)
        clip = np.concatenate([np.zeros(int(SR * 0.6), np.float32) + 1e-5, word, np.zeros(int(SR * 0.65), np.float32) + 1e-5])
        out = pipeline._to_level(clip)
        self.assertLess(float(np.abs(out).max()) / float(np.abs(clip).max()), 10 ** (pipeline.LEVEL_MAX_GAIN_DB / 20) + 1e-3)

    def test_speech_is_still_brought_to_the_common_level(self):
        quiet = speech(2.0, 0.02)
        louder = pipeline._to_level(quiet)
        self.assertGreater(np.sqrt(np.mean(louder ** 2)), np.sqrt(np.mean(quiet ** 2)) * 2)

    def test_one_spike_turns_down_only_its_own_stretch(self):
        with tempfile.TemporaryDirectory() as directory:
            job = pipeline.Job(directory)
            job.path("work", "x").parent.mkdir(parents=True, exist_ok=True)
            track = speech(20.0, 0.1)
            track[int(SR * 10)] = 45.0                      # one wrongly levelled piece
            pipeline._write_track(job, track)
            out, _ = sf.read(job.path("work", "dub_track.wav"), dtype="float32")
            self.assertLessEqual(float(np.abs(out).max()), pipeline.TRACK_PEAK + 1e-4)
            self.assertAlmostEqual(float(np.sqrt(np.mean(out[:int(SR * 8)] ** 2))),
                                   float(np.sqrt(np.mean(track[:int(SR * 8)] ** 2))), places=4)   # the rest untouched


if __name__ == "__main__":
    unittest.main()
