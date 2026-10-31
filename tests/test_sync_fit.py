"""Keeping the video and the voice at 1x: word budgets for refitting a line, and English pauses following the speaker's."""
import types
import unittest
from unittest import mock

import numpy as np

from dubber import pipeline

SR = pipeline.SR


def _speech(seconds):
    t = np.arange(int(seconds * SR)) / SR
    return (0.3 * np.sin(2 * np.pi * 220 * t)).astype(np.float32)


def _silence(seconds):
    return np.zeros(int(seconds * SR), dtype=np.float32)


def _job_with_original(pattern):
    """A stand-in job whose original voice is `pattern`: [(seconds, voiced)], as dB per 20 ms frame."""
    frames = np.concatenate([np.full(int(round(s / 0.02)), -10.0 if voiced else -80.0) for s, voiced in pattern])
    job = types.SimpleNamespace()
    job.__dict__["_fdb"] = (frames, -40.0)
    return job


class FitBudget(unittest.TestCase):
    def test_from_the_lines_own_speaking_rate(self):
        self.assertEqual(pipeline._fit_budget([(35, 9.0)], 12.8), 50)

    def test_between_a_short_and_a_long_version(self):
        self.assertEqual(pipeline._fit_budget([(35, 9.0), (48, 14.9)], 12.8), 41)

    def test_nothing_left_to_ask_for(self):
        self.assertIsNone(pipeline._fit_budget([(40, 10.0), (41, 14.0)], 12.0))


class FollowPauses(unittest.TestCase):
    def test_english_starts_again_when_the_speaker_does(self):
        # speaker: 2 s speech, 1 s pause, 2 s speech; English: 1.5 s, a 0.2 s breath, 1.5 s
        job = _job_with_original([(2.0, True), (1.0, False), (2.0, True)])
        u = {"start": 0.0, "end": 5.0}
        wav = np.concatenate([_speech(1.5), _silence(0.2), _speech(1.5)])
        out = pipeline.follow_pauses(job, u, wav, room=6.0)
        voiced = np.flatnonzero(np.abs(out) > 0.01) / SR
        resume = voiced[voiced > 1.6][0]
        self.assertAlmostEqual(resume, 3.0, delta=0.06)

    def test_never_past_its_room(self):
        job = _job_with_original([(2.0, True), (3.0, False), (2.0, True)])
        wav = np.concatenate([_speech(1.5), _silence(0.2), _speech(1.5)])
        out = pipeline.follow_pauses(job, {"start": 0.0, "end": 7.0}, wav, room=3.5)
        self.assertLessEqual(len(out) / SR, 3.5 + 0.01)

    def test_a_long_wait_is_spread_as_short_breaths(self):
        # the English finishes its first phrase early: no single English pause grows far past the speaker's own
        job = _job_with_original([(3.0, True), (0.5, False), (2.0, True)])
        wav = np.concatenate([_speech(0.8), _silence(0.2), _speech(0.8), _silence(0.2), _speech(1.5)])
        out = pipeline.follow_pauses(job, {"start": 0.0, "end": 5.5}, wav, room=6.0)
        quiet = np.abs(out) < 0.01
        runs, k = [], 0
        while k < len(quiet):
            j = k
            while j < len(quiet) and quiet[j] == quiet[k]:
                j += 1
            if quiet[k]:
                runs.append((j - k) / SR)
            k = j
        self.assertLessEqual(max(runs), 0.5 + pipeline.FOLLOW_PAUSE_PAD_S + 0.01)

    def test_nothing_to_follow(self):
        job = _job_with_original([(4.0, True)])
        wav = np.concatenate([_speech(1.5), _silence(0.2), _speech(1.5)])
        out = pipeline.follow_pauses(job, {"start": 0.0, "end": 4.0}, wav, room=5.0)
        self.assertEqual(len(out), len(wav))


class HiggsTakeLength(unittest.TestCase):
    def _run(self, durations):
        import io
        import soundfile as sf

        def wav_of(seconds):
            buf = io.BytesIO()
            sf.write(buf, _speech(seconds), SR, format="WAV")
            return buf.getvalue()

        replies = [types.SimpleNamespace(status_code=200, content=wav_of(d), text="") for d in durations]
        with mock.patch("requests.post", side_effect=replies) as post:
            out = pipeline._higgs("http://x", " ".join(["word"] * 24), "ref.wav", "", 11)
        return sf.info(io.BytesIO(out)).duration, post.call_count

    def test_a_take_that_stopped_early_is_voiced_again(self):
        secs, calls = self._run([2.9, 7.0])
        self.assertAlmostEqual(secs, 7.0, delta=0.01)
        self.assertEqual(calls, 2)

    def test_keeps_the_closest_when_every_take_misses(self):
        secs, calls = self._run([2.0, 3.5, 2.5, 1.0])
        self.assertAlmostEqual(secs, 3.5, delta=0.01)
        self.assertEqual(calls, 4)


if __name__ == "__main__":
    unittest.main()
