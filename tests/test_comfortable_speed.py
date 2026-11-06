"""A line that would need a big speed-up is reworded, not rushed: max_speedup is only the last resort."""
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from dubber import pipeline
from dubber.config import Settings


def job_with_take(directory, seconds):
    job = pipeline.Job(directory)
    job.data = {"source": "source.mp4", "direction": "ar-en", "duration": 12., "translation_model": "claude-sonnet-5-5",
                "recitations": [{"start": 5., "end": 12.}],      # kept Arabic right after: a hard edge
                "units": [{"id": 1, "start": 0., "end": 5., "speaker": "S1", "ar": "العربية",
                           "en": " ".join(["word"] * 16) + ".", "tts": {"id": 1, "wav": "tts/1.wav", "seconds": seconds}}]}
    return job


class ComfortableSpeedTests(unittest.TestCase):
    def fit(self, seconds, settings):
        with tempfile.TemporaryDirectory() as directory:
            job = job_with_take(directory, seconds)
            asked = {}
            def rewrite(job, s, long_, short_, *args):
                asked.update(long_)
            with patch.object(pipeline, "FIT_ROUNDS", 1), \
                    patch.object(pipeline, "_read_line_audio", side_effect=lambda j, u, s: np.zeros(round(u["tts"]["seconds"] * pipeline.SR))), \
                    patch.object(pipeline, "line_room", return_value=(5., 5.)), \
                    patch.object(pipeline, "_timing_rooms", return_value={1: 5.}), \
                    patch.object(pipeline, "_timing_rewrites", side_effect=rewrite), \
                    patch.object(pipeline, "synthesize"), patch.object(pipeline, "_closer_takes"):
                pipeline.fit_lengths(job, settings, log=lambda *_: None)
            return asked

    def test_a_line_needing_1_3x_is_reworded_even_though_max_speedup_allows_it(self):
        asked = self.fit(6.5, Settings(max_speedup=1.5, comfortable_speed=1.1, keep_dhikr=False))
        self.assertIn(1, asked)
        self.assertLess(asked[1], 16)

    def test_a_line_within_the_comfortable_speed_keeps_its_words(self):
        self.assertEqual(self.fit(5.4, Settings(max_speedup=1.5, comfortable_speed=1.1, keep_dhikr=False)), {})

    def test_fit_speed_never_exceeds_the_last_resort(self):
        self.assertEqual(pipeline.fit_speed(Settings(max_speedup=1.0, comfortable_speed=1.1)), 1.0)
        self.assertEqual(pipeline.fit_speed(Settings(max_speedup=1.5, comfortable_speed=1.1)), 1.1)


class JoinedSpeechTimeTests(unittest.TestCase):
    def test_a_joined_line_counts_the_half_that_had_no_speech_spans(self):
        a = {"start": 855.96, "end": 866.52, "ar": "...", "segs": [[863.95, 866.52, "..."]]}
        b = {"start": 866.76, "end": 873.78, "ar": "..."}
        joined = dict(a, end=b["end"], segs=pipeline.joined_segs(a, b))
        self.assertGreater(pipeline.speech_time(joined), 9.0)


if __name__ == "__main__":
    unittest.main()
