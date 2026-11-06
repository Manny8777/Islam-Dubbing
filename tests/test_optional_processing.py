"""Unchecked speaker detection skips both the parallel and serial model paths."""
import copy
from contextlib import ExitStack
import tempfile
import unittest
from unittest.mock import Mock, patch

import numpy as np
import soundfile as sf

from dubber import pipeline
from dubber.config import Settings


class OptionalSpeakerDetection(unittest.TestCase):
    def transcribe(self, enabled, model, direction="ar-en", parallel=True, captions=False, comparison=False):
        with tempfile.TemporaryDirectory() as directory, ExitStack() as stack:
            job = pipeline.Job(directory)
            job.data = {"source": "source.wav", "direction": direction, "units": []}
            sf.write(job.source, np.zeros(32000), 16000)
            transcript = {"segments": [{"start": 0., "end": 1., "text": "Test speech."}],
                          "word_times": False, "language": "ar"}
            settings = Settings(guess_speakers=enabled, speaker_detector="nemotron", whisper_model=model,
                                clean_audio=False, asr_second_pass=comparison, keep_dhikr=False,
                                free_vram_between_stages=False, smart_blocks=False)
            worker = Mock()
            worker.health.return_value = {"parallel_analysis": parallel}
            worker.analyze.return_value = {"asr": copy.deepcopy(transcript), "words": None,
                                           "diarization": {"voices": 1}, "wall_seconds": .1}
            stack.enter_context(patch.object(pipeline, "SpeechWorker", return_value=worker))
            stack.enter_context(patch.object(pipeline, "free_local_llm"))
            stack.enter_context(patch.object(pipeline, "warm_voices"))
            stack.enter_context(patch.object(pipeline, "asr", return_value=copy.deepcopy(transcript)))
            stack.enter_context(patch.object(pipeline, "transcript_captions",
                                             return_value=("creator", job.path("captions.srt")) if captions else (None, None)))
            stack.enter_context(patch.object(pipeline, "captions_transcript", return_value=copy.deepcopy(transcript)))
            words = stack.enter_context(patch.object(pipeline, "word_times", return_value=[]))
            diarize = stack.enter_context(patch.object(pipeline, "diarized_speakers", return_value=(["S1"], [], None)))
            fingerprints = stack.enter_context(patch.object(pipeline, "voice_speakers"))
            text_speakers = stack.enter_context(patch.object(pipeline, "guess_speakers"))
            stages = []
            pipeline.transcribe(job, settings, log=lambda *_: None, on_stage=lambda key, *args: stages.append(key))
            if not enabled:
                worker.analyze.assert_not_called()
                worker.diarize.assert_not_called()
                diarize.assert_not_called()
                self.assertEqual(words.call_count, int(comparison))
                fingerprints.assert_not_called()
                text_speakers.assert_not_called()
                self.assertNotIn("speakers", stages)
                self.assertTrue(all(p["speaker"] == "S1" for p in job.data["pieces"]))
            else:
                diarize.assert_called_once()
                self.assertIn("speakers", stages)
                self.assertEqual(worker.analyze.call_count, int(parallel))

    def test_speaker_detection_off_skips_all_detection_paths(self):
        for model, direction, captions in (("cohere:test", "ar-en", False), ("large-v3", "ar-en", False),
                                           ("large-v3", "en-ar", False), ("cohere:test", "ar-en", True)):
            with self.subTest(model=model, direction=direction, captions=captions):
                self.transcribe(False, model, direction=direction, captions=captions)

    def test_speaker_detection_on_preserves_parallel_and_serial_paths(self):
        for parallel in (False, True):
            with self.subTest(parallel=parallel):
                self.transcribe(True, "cohere:test", parallel=parallel)

    def test_second_pass_collects_whisper_for_sonnet_without_enabling_nemotron(self):
        self.transcribe(False, "cohere:test", comparison=True)


if __name__ == "__main__":
    unittest.main()
