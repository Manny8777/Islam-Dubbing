"""Nemotron speaker detection: frames -> piece labels, turns inside a piece, and the fallback when the engine is down."""
from pathlib import Path
import unittest
from unittest.mock import patch

from dubber import pipeline
from dubber.config import Settings


class Job:
    dir = Path(".")

    def path(self, *parts):
        return Path(*parts)


def frames(*spans, total=10.0, hop=0.04):
    """Activity of 2 voices: spans = [(start, end, voice)]."""
    n = int(total / hop)
    probs = [[0.0, 0.0] for _ in range(n)]
    for a, b, v in spans:
        for k in range(int(a / hop), int(b / hop)):
            probs[k][v] = 0.95
    return {"hop": hop, "voices": [0, 1], "probs": probs, "segments": [], "processing_seconds": 0.1}


class DiarizeTests(unittest.TestCase):
    def run_with(self, result, pieces):
        with patch.object(pipeline.SpeechWorker, "diarize", return_value=result):
            return pipeline.diarized_speakers(Job(), pieces, Settings(), log=lambda *_: None)

    def test_most_talk_is_s1_and_a_quick_reply_inside_a_piece_is_a_turn(self):
        pieces = [{"start": 0.0, "end": 3.0, "text": "q"}, {"start": 3.2, "end": 9.5, "text": "a"}]
        # voice 0 asks (0-2.5) and gets "no" from voice 1 (2.5-3.0); voice 1 then talks 3.2-9.5
        labels, turns, fine = self.run_with(frames((0, 2.5, 0), (2.5, 3.0, 1), (3.2, 9.5, 1)), pieces)
        self.assertEqual(labels, ["S2", "S1"])
        self.assertEqual([sp for _, sp in turns[0]], ["S1"])
        self.assertAlmostEqual(turns[0][0][0], 2.5, delta=0.1)
        self.assertEqual(fine["names"], ["S1", "S2"])

    def test_a_voice_heard_for_a_moment_is_dropped(self):
        pieces = [{"start": 0.0, "end": 9.0, "text": "talk"}]
        labels, turns, fine = self.run_with(frames((0, 9.0, 0), (4.0, 4.3, 1)), pieces)
        self.assertEqual(labels, ["S1"])
        self.assertIsNone(fine)

    def test_engine_down_falls_back(self):
        with patch.object(pipeline.SpeechWorker, "diarize", side_effect=ConnectionError("down")):
            self.assertIsNone(pipeline.diarized_speakers(Job(), [], Settings(), log=lambda *_: None))


if __name__ == "__main__":
    unittest.main()
