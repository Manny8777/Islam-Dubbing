"""Match the room (dubber/room.py): the original's echo is measured and given to the dub; a dry original leaves the dub
as it is. Synthetic audio only: noise "sentences" with pauses, convolved with a known decay."""
from pathlib import Path
import tempfile
import unittest

import numpy as np
import soundfile as sf

from dubber import room

SR = 24000


def sentences(seed, n=8, talk=1.2, pause=1.4):
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n):
        out += [rng.standard_normal(int(talk * SR)) * 0.1, np.zeros(int(pause * SR))]
    return np.concatenate(out).astype(np.float32)


def hall(x, rt60, wet_db):
    n = int(SR * rt60 * 1.3)
    ir = np.random.default_rng(9).standard_normal(n) * np.exp(-6.91 * np.arange(n) / SR / rt60)
    ir /= np.sqrt(np.sum(ir ** 2))
    return (x + room.convolve(x, ir.astype(np.float32)) * np.float32(10 ** (wet_db / 20))).astype(np.float32)


class FakeJob:
    def __init__(self, folder):
        self.dir = Path(folder)
        self.source = self.dir / "source.wav"
        (self.dir / "work").mkdir()

    def path(self, *parts):
        return self.dir.joinpath(*parts)


class RoomTest(unittest.TestCase):
    def run_room(self, original):
        with tempfile.TemporaryDirectory() as folder:
            job = FakeJob(folder)
            sf.write(str(job.source), original, SR)
            dub = job.path("work", "dub_track.wav")
            sf.write(str(dub), sentences(2), SR)
            out = room.apply(job, dub, log=lambda *_: None)
            measured = room.measure(job, SR)
            result = sf.read(str(out), dtype="float32")[0] if out != dub else None
            return out != dub, measured, result

    def test_echo_is_measured_and_matched(self):
        changed, measured, mixed = self.run_room(hall(sentences(1), 1.5, -12))
        self.assertTrue(changed)
        self.assertAlmostEqual(measured["rt60"], 1.5, delta=0.5)
        e = room._frame_db(mixed, SR)
        ends = room._sentence_ends(room._frame_db(sentences(2), SR))
        got = room._tail(e, ends)
        self.assertLess(np.max(np.abs(got - np.array(measured["tail"]))), 4)     # within 4 dB at +300/+500/+700 ms

    def test_dry_original_leaves_the_dub(self):
        changed, measured, _ = self.run_room(sentences(1))
        self.assertFalse(changed)
        self.assertIn("dry", measured)


if __name__ == "__main__":
    unittest.main()
