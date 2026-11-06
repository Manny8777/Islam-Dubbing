"""Hosted adapter contract, real concurrency bounds and resume without paid requests."""
import ast
from dataclasses import asdict
import io
import json
from pathlib import Path
import tempfile
import threading
import unittest
from unittest.mock import Mock, patch

import numpy as np
import soundfile as sf

from dubber import boson, engines, languages, pipeline, runs
from dubber.config import Settings, normalize_voices
from dubber import checks, config


def audio():
    buf = io.BytesIO()
    sf.write(buf, np.zeros(2400), 24000, format="WAV")
    return buf.getvalue()


def response(status=200, error_type=""):
    return Mock(status_code=status, content=audio(), headers={},
                json=Mock(return_value={"error": {"type": error_type}}))


class BosonTests(unittest.TestCase):
    def test_settings_keep_the_key_server_side_and_update_model_availability(self):
        source = ast.parse((Path(__file__).parents[1]/"server.py").read_text(encoding="utf-8"))
        selected = [node for node in source.body if isinstance(node, ast.FunctionDef)
                    and node.name in ("get_settings", "put_settings", "run_options")]
        for node in selected: node.decorator_list = []
        with tempfile.TemporaryDirectory() as directory, patch.dict("os.environ", {"BOSON_API_KEY": ""}):
            namespace = {"Settings": Settings, "asdict": asdict, "checks": checks, "pipeline": pipeline,
                         "Body": lambda *args, **kwargs: None, "json": json, "engines": engines, "runs": runs,
                         "ChatLLM": Mock(), "SpeechWorker": Mock(), "render": Mock(nasheed_beds=lambda: []),
                         "KOKORO_VOICES": [], "VOICE_ENGINES": config.VOICE_ENGINES,
                         "LAST_PANEL": Path(directory)/"panel.json"}
            namespace["ChatLLM"].for_settings.return_value.models.return_value = []
            namespace["SpeechWorker"].return_value.health.return_value = {}
            exec(compile(ast.Module(body=selected, type_ignores=[]), "server.py", "exec"), namespace)
            with patch.object(config, "SETTINGS_FILE", Path(directory)/"settings.json"):
                self.assertNotIn("boson", namespace["run_options"]()["tts_engines"])
                result = namespace["put_settings"]({"boson_api_key": "TEST_BOSON_KEY"})
                self.assertTrue(result["boson_configured"])
                self.assertEqual(result["boson_api_key"], "")
                self.assertIn("boson", namespace["run_options"]()["tts_engines"])
                namespace["put_settings"]({"boson_api_key": "", "boson_configured": True})
                self.assertEqual(Settings.load().boson_api_key, "TEST_BOSON_KEY")
                result = namespace["put_settings"]({"boson_clear_key": True, "boson_api_key": ""})
                self.assertFalse(result["boson_configured"])
                self.assertNotIn("boson", namespace["run_options"]()["tts_engines"])

    def test_key_enables_cloud_without_starting_or_unloading_local_engines(self):
        settings = Settings(boson_api_key="private-key")
        with patch.object(engines, "unload_sidecars") as unload:
            self.assertTrue(engines.sidecar_installed("boson", settings))
            self.assertEqual(engines.ensure_sidecar("boson", settings), boson.URL)
            engines.make_room_for("boson", settings.speech_url)
            unload.assert_not_called()
        self.assertEqual(normalize_voices({"S1": {"engine": "boson", "voice": "clone"}})["S1"]["engine"], "boson")
        for code in languages.LANGUAGES:
            self.assertEqual(languages.voice_engine(code, "boson"), "boson")
        self.assertNotIn("boson_api_key", runs.config_of(settings))

    def test_request_uses_hosted_model_exact_text_language_and_reference(self):
        with tempfile.TemporaryDirectory() as directory:
            ref = Path(directory)/"ref.wav"; ref.write_bytes(audio())
            with patch.object(boson.requests, "post", return_value=response()) as post:
                self.assertEqual(boson.speak("private-key", "A line.", "tur", ref, "Arabic reference"), audio())
            args = post.call_args.kwargs
            self.assertEqual(args["json"]["model"], "higgs-tts-3")
            self.assertEqual(args["json"]["language"], "tur")
            self.assertEqual(args["json"]["ref_text"], "Arabic reference")
            self.assertFalse(args["json"]["normalize"])
            self.assertFalse(args["allow_redirects"])
            self.assertNotIn("seed", args["json"])

    def test_sixty_four_overlap_and_next_requests_wait_then_resume_from_disk(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory); ref = root/"ref.wav"; ref.write_bytes(audio())
            ready, release, lock = threading.Event(), threading.Event(), threading.Lock()
            active = peak = entered = 0
            def post(*args, **kwargs):
                nonlocal active, peak, entered
                with lock:
                    active += 1; entered += 1; peak = max(peak, active)
                    if entered == 64: ready.set()
                self.assertTrue(release.wait(8), "test did not release the first 64 requests")
                with lock: active -= 1
                return response()
            specs = [{"id": i, "text": f"Line {i}", "language": "tur", "reference": ref,
                      "reference_text": "ref", "path": root/f"{i}.wav"} for i in range(70)]
            with patch.object(boson.requests, "post", side_effect=post) as network:
                batch = boson.Batch("key", specs)
                try:
                    self.assertTrue(ready.wait(8))
                    self.assertEqual(entered, 64)
                    release.set()
                    for i in reversed(range(70)): self.assertEqual(batch.take(i), audio())
                finally:
                    release.set(); batch.close()
                self.assertEqual(peak, 64)
                self.assertEqual(network.call_count, 70)
            with patch.object(boson.requests, "post") as network:
                batch = boson.Batch("key", specs)
                try:
                    for i in range(70): self.assertEqual(batch.take(i), audio())
                finally: batch.close()
                network.assert_not_called()

    def test_only_transient_failures_retry_and_errors_do_not_expose_credentials(self):
        with tempfile.TemporaryDirectory() as directory:
            ref = Path(directory)/"ref.wav"; ref.write_bytes(audio())
            cancel = Mock(is_set=Mock(return_value=False), wait=Mock(return_value=False))
            with patch.object(boson.requests, "post", side_effect=[response(429), response()]) as post:
                boson.speak("private-key", "Line", "eng", ref, "ref", cancel)
                self.assertEqual(post.call_count, 2)
                cancel.wait.assert_called_once()
            for status, error in ((401, ""), (429, "insufficient_quota"), (400, "")):
                with patch.object(boson.requests, "post", return_value=response(status, error)) as post:
                    with self.assertRaises(boson.BosonError) as caught:
                        boson.speak("private-key", "Line", "eng", ref, "ref")
                    self.assertNotIn("private-key", str(caught.exception))
                    self.assertEqual(post.call_count, 1)

    def test_synthesis_keeps_original_and_cached_lines_and_reference_identity(self):
        with tempfile.TemporaryDirectory() as directory:
            job = pipeline.Job(directory)
            job.data = {"direction": "ar-tr", "duration": 10., "source": "source.wav", "units": [
                {"id": i, "speaker": "S1" if i < 4 else "S2", "start": float(i-1)*2,
                 "end": float(i)*2, "ar": "الكلام", "en": f"Line {i}."} for i in range(1, 5)]}
            job.units[1]["use_original"] = True
            settings = Settings(boson_api_key="key", keep_dhikr=False, check_takes=False)
            settings.voices = {"S1": {"engine": "boson", "voice": "clone", "follow_line": True}}
            refs = {speaker: job.path("work", f"{speaker}.wav") for speaker in ("S1", "S2")}
            for ref in refs.values(): ref.write_bytes(audio())
            def reference(vo, u, v, plain=False):
                vo.ref_text = "reference " + u["speaker"]
                return refs[u["speaker"]], None
            with patch.object(pipeline.Voicer, "refs", reference):
                vo = pipeline.Voicer(job, settings)
                key = vo.key(job.units[2], vo.voice_of(job.units[2]))
                cached = job.path("tts", f"0003_{key}.wav"); cached.write_bytes(audio())
                with patch.object(boson.requests, "post", return_value=response()) as network, \
                        patch.object(pipeline, "original_slice", return_value=np.zeros(48000)):
                    pipeline.synthesize(job, settings, log=lambda *_: None)
                self.assertEqual(network.call_count, 2)
                sent = {c.kwargs["json"]["input"]: c.kwargs["json"]["ref_text"] for c in network.call_args_list}
                self.assertEqual(sent, {"Line 1.": "reference S1", "Line 4.": "reference S2"})
                self.assertTrue(job.units[1]["tts"]["original"])
                self.assertEqual(job.units[2]["tts"]["wav"], cached.relative_to(job.dir).as_posix())
                self.assertEqual(job.units[3]["tts"]["provider"], "boson")
                self.assertEqual(job.data["stage"], "synthesized")
                with patch.object(boson.requests, "post") as network, \
                        patch.object(pipeline, "original_slice", return_value=np.zeros(48000)):
                    pipeline.synthesize(job, settings, log=lambda *_: None)
                    network.assert_not_called()

    def test_cloud_failure_does_not_retry_with_another_voice_reference(self):
        vo = pipeline.Voicer.__new__(pipeline.Voicer)
        vo.s = Settings(check_takes=False)
        vo._take = Mock(side_effect=boson.BosonError("credit exhausted"))
        with self.assertRaisesRegex(boson.BosonError, "credit"):
            vo._checked({"id": 1}, 11, {"engine": "boson", "voice": "clone"})
        self.assertEqual(vo._take.call_count, 1)


if __name__ == "__main__":
    unittest.main()
