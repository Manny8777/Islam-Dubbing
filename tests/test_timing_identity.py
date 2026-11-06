"""Regression for renumbered fitting history, isolated rewrites and parallel optional Boson takes."""
import copy
import io
import json
from pathlib import Path
import tempfile
import threading
import unittest
from unittest.mock import Mock, patch

import numpy as np
import soundfile as sf

from dubber import boson, pipeline
from dubber.config import Settings


def wav(seconds):
    stream = io.BytesIO()
    sf.write(stream, np.zeros(round(seconds * pipeline.SR)), pipeline.SR, format="WAV")
    return stream.getvalue()


def make_job(directory, count=2):
    job = pipeline.Job(directory)
    job.data = {"source": "source.mp4", "direction": "ar-en", "duration": count * 8.,
                "translation_model": "claude-sonnet-5-5", "units": [
        {"id": i, "start": (i-1)*8., "end": i*8.-1., "speaker": "S1", "ar": f"العربية {i}",
         "en": f"Original meaning {i}.", "tts": {"id": i, "wav": f"tts/original-{i}.wav", "seconds": 8.}}
        for i in range(1, count+1)]}
    return job


class TimingIdentityTests(unittest.TestCase):
    def test_saved_meaning_and_take_follow_source_span_even_if_ids_change(self):
        with tempfile.TemporaryDirectory() as directory:
            job = make_job(directory)
            original = copy.deepcopy(job.units)
            def rewrite(job, *args):
                for unit in job.units: unit["en"] = f"New wording {unit['id']}."
            def synth(job, settings, log, stage, prepare_lines=True):
                self.assertFalse(prepare_lines)
                for unit in job.units:
                    unit["id"] = 3 - unit["id"]
                    unit["tts"] = {"id": unit["id"], "wav": "tts/worse.wav", "seconds": 12.}
            settings = Settings(max_speedup=1., keep_dhikr=False)
            with patch.object(pipeline, "FIT_ROUNDS", 1), \
                    patch.object(pipeline, "_read_line_audio", side_effect=lambda j,u,s: np.zeros(round(u['tts']['seconds']*pipeline.SR))), \
                    patch.object(pipeline, "line_room", return_value=(5.,5.)), \
                    patch.object(pipeline, "_timing_rewrites", side_effect=rewrite), \
                    patch.object(pipeline, "synthesize", side_effect=synth), patch.object(pipeline, "_closer_takes"):
                pipeline.fit_lengths(job, settings, log=lambda *_:None)
            for unit, before in zip(job.units, original):
                self.assertEqual(unit["ar"], before["ar"])
                self.assertEqual(unit["en"], before["en"])
                self.assertEqual(unit["tts"]["wav"], before["tts"]["wav"])
                self.assertEqual(unit["tts"]["id"], unit["id"])

    def test_rewrite_synthesis_never_rejoins_or_resplits_lines(self):
        with tempfile.TemporaryDirectory() as directory:
            job = make_job(directory)
            job.data["units"] = []; job.data["recitations"] = [{"start": 0., "end": 1.}]
            with patch.object(pipeline, "split_dhikr") as split, patch.object(pipeline, "join_split_sentences") as join, \
                    patch.object(pipeline, "Voicer"):
                pipeline.synthesize(job, Settings(), log=lambda *_:None, prepare_lines=False)
            split.assert_not_called(); join.assert_not_called()

    def test_shorter_and_fuller_requests_overlap_without_changing_each_others_context(self):
        with tempfile.TemporaryDirectory() as directory:
            job = make_job(directory)
            barrier = threading.Barrier(2)
            initial = copy.deepcopy(job.units)
            raw_paths = []
            def ask(view, settings, selected, log, **kwargs):
                self.assertEqual(view.units, initial)
                barrier.wait(timeout=3)
                self.assertEqual(job.units, initial)
                for unit in view.units:
                    if unit["id"] in selected:
                        unit["en_before_shorten"] = unit["en"]
                        unit["en"] = f"Changed {unit['id']}."
                path = view.path("work", "rewrite_reply.txt")
                path.write_text("isolated reply")
                raw_paths.append(path)
                log("Completed isolated wording request")
            with patch.object(pipeline, "shorten", side_effect=ask), patch.object(pipeline, "lengthen", side_effect=ask):
                pipeline._timing_rewrites(job, Settings(llm_model="claude-sonnet-5-5"), {1:3}, {2:9}, [], lambda *_:None)
            self.assertEqual([u["en"] for u in job.units], ["Changed 1.","Changed 2."])
            self.assertEqual(len(set(raw_paths)), 2)
            self.assertEqual([u["ar"] for u in job.units], [u["ar"] for u in initial])

    def test_optional_takes_overlap_and_stop_per_line_without_ever_keeping_a_worse_take(self):
        with tempfile.TemporaryDirectory() as directory:
            job = make_job(directory, 3)
            settings = Settings(boson_api_key="offline-test", keep_dhikr=False, check_takes=False)
            settings.voices = {"S1": {"engine":"boson", "voice":"clone", "follow_line":True}}
            for unit in job.units:
                unit["en"] = f"Line {unit['id']}."
                job.path(*unit["tts"]["wav"].split('/')).write_bytes(wav(3.))
            ref = job.path("work", "reference.wav"); ref.write_bytes(wav(2.))
            def refs(vo, unit, voice, plain=False):
                vo.ref_text = "reference"
                return ref, None
            barrier = threading.Barrier(3)
            counts = {}; guard = threading.Lock()
            def post(*args, **kwargs):
                uid = int(kwargs["json"]["input"].split()[1].rstrip('.'))
                with guard:
                    counts[uid] = counts.get(uid,0)+1
                    attempt = counts[uid]
                if attempt == 1: barrier.wait(timeout=3)
                duration = {1:[2.],2:[2.5,2.],3:[5.,6.,7.]}[uid][attempt-1]
                return Mock(status_code=200, content=wav(duration), headers={})
            def miss(unit):
                delta = abs(sf.info(job.dir/unit["tts"]["wav"]).duration-2.)
                return 0. if delta < .05 else delta
            with patch.object(pipeline.Voicer, "refs", refs), patch.object(boson.requests, "post", side_effect=post):
                pipeline._closer_boson_takes(job, settings, job.units, miss, lambda *_:None, lambda *_:None)
            self.assertEqual(counts, {1:1,2:2,3:3})
            self.assertTrue(job.units[0]["tts"]["wav"].endswith('_r23.wav'))
            self.assertTrue(job.units[1]["tts"]["wav"].endswith('_r37.wav'))
            self.assertEqual(job.units[2]["tts"]["wav"], 'tts/original-3.wav')
            with patch.object(pipeline.Voicer, "refs", refs), patch.object(boson.requests, "post") as network:
                pipeline._closer_boson_takes(job, settings, job.units, miss, lambda *_:None, lambda *_:None)
                network.assert_not_called()


if __name__ == '__main__': unittest.main()
