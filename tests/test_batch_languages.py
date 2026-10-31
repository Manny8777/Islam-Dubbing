"""Exercise the studio's real batch orchestration without a server or inference.

Only the selected server functions are compiled. Pipeline calls are deterministic
fakes; track switching, preset validation, and run snapshots use the real helpers.
"""
import ast
import collections
import copy
import datetime
from functools import wraps
import json
from pathlib import Path
import tempfile
import threading
import time
import traceback
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch
import uuid

from dubber import deendub, languages, runs, tracks
from dubber.config import Settings


class HttpError(Exception):
    def __init__(self, status_code, detail):
        self.status_code, self.detail = status_code, detail
        super().__init__(detail)


class Job:
    def __init__(self, directory):
        self.dir = Path(directory)
        self.data = {"direction": "ar-en", "source": "source.mp4", "duration": 10,
                     "stage": "ready", "units": [], "outputs": []}
        (self.dir / "source.mp4").write_bytes(b"mock source; never sent to a provider")

    @property
    def units(self):
        return self.data["units"]

    def save(self):
        pass

    def path(self, *parts):
        path = self.dir.joinpath(*parts)
        path.parent.mkdir(parents=True, exist_ok=True)
        return path


class BatchLanguagesTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.job = Job(self.temp.name)
        self.events, self.queued = [], []
        self.fail_directions = set()
        self.cancel_direction = None
        self.publisher_active = False
        self.settings = Settings()
        self.settings.auto_dub = True  # legacy preference must never bypass review
        patcher = patch.object(runs.Settings, "load", side_effect=lambda: copy.deepcopy(self.settings))
        patcher.start()
        self.addCleanup(patcher.stop)

        source = (Path(__file__).resolve().parents[1] / "server.py").read_text(encoding="utf-8")
        wanted = {"Cancelled", "Task", "worker", "preserve_publishing_output", "selected_directions", "step_times",
                  "start_language_batch", "start_new_job", "save_languages", "create_language_dubs", "rerun_language_dubs"}
        nodes = [node for node in ast.parse(source).body
                 if isinstance(node, (ast.FunctionDef, ast.ClassDef)) and node.name in wanted]
        missing = wanted - {node.name for node in nodes}
        self.assertFalse(missing, f"Server batch functions missing: {sorted(missing)}")
        for node in nodes:
            if isinstance(node, ast.FunctionDef):
                node.decorator_list = [d for d in node.decorator_list
                                       if isinstance(d, ast.Name) and d.id == "preserve_publishing_output"]
        self.context = {
            "copy": copy, "datetime": datetime, "json": json, "pathlib": __import__("pathlib"),
            "time": time, "uuid": uuid, "threading": threading, "wraps": wraps, "traceback": traceback,
            "HTTPException": HttpError, "Settings": Settings, "runs": runs, "tracks": tracks,
            "deendub": deendub, "STEPS": ["transcribe", "proofread", "translate", "voice"],
            "languages": languages, "Body": lambda *a: None, "get_job": lambda _id: self.job,
            "tasks": {}, "enqueue": self.enqueue, "download": self.download,
            "set_stage": lambda job, stage: job.data.update(stage=stage),
            "LAST_PANEL": Path(self.temp.name) / "last_panel.json",
            "deendub_publisher": SimpleNamespace(lock=threading.RLock(), active=lambda _: self.publisher_active),
            "engines": SimpleNamespace(ensure_speech=Mock()),
            "checks": SimpleNamespace(load_glossary=lambda: []),
            "LANGUAGES": languages.LANGUAGES,
            "DIRECTIONS": languages.DIRECTIONS,
            "render": SimpleNamespace(render=self.render),
        }
        self.context["pipeline"] = SimpleNamespace(
            DIRECTIONS=languages.DIRECTIONS,
            direction=lambda job: job.data.get("direction", "ar-en"),
            for_direction=self.for_direction,
            transcribe=self.transcribe, proofread=self.proofread,
            translate_step=self.translate, dub=self.dub,
            ensure_background=lambda job, settings, *args: self.events.append(("background", job.data["direction"])),
            build_track=self.build_track,
            STEPS=["transcribe", "proofread", "translate", "voice"],
            prepare_stages=lambda settings, job=None: [("asr", "Transcribe"), ("proof", "Proofread"), ("translate", "Translate")],
            STEP_STAGES={"transcribe": ["asr"], "proofread": ["proof"], "translate": ["translate"]},
            DUB_STAGES=[("tts", "Generate voices"), ("mix", "Mix"), ("render", "Render")],
        )
        exec(compile(ast.Module(body=nodes, type_ignores=[]), "server.py", "exec"), self.context)

    def enqueue(self, job_id, kind, stages, callback):
        task = self.context["Task"](job_id, kind, stages)
        self.context["tasks"][job_id] = task
        self.queued.append((task, callback))
        return task

    def execute(self):
        task, callback = self.queued[-1]
        task.state = "running"
        callback(task)
        return task

    def execute_worker(self):
        """Run the real worker's completion/error handling without a thread."""
        class QueueDrained(BaseException):
            pass
        class StopAfterOne:
            def __enter__(self):
                return self
            def __exit__(self, *_):
                return False
            def wait(self):
                raise QueueDrained()
        self.context.update(queue=collections.deque([self.queued[-1]]),
                            queue_cv=StopAfterOne(), gpu=threading.Lock())
        with self.assertRaises(QueueDrained):
            self.context["worker"]()
        return self.queued[-1][0]

    def for_direction(self, job, settings, validate_voices=True):
        value = copy.deepcopy(settings)
        if validate_voices:
            languages.validate_shared_voices(value.voices, [job.data["direction"]])
        for voice in value.voices.values():
            voice["lang"] = job.data["direction"].split("-")[1]
        return value

    def download(self, job_id, url, task):
        self.events.append(("download", url))
        self.job.data["source"] = "source.mp4"

    def transcribe(self, job, settings, *callbacks):
        self.events.append(("transcribe", job.data["direction"]))
        job.data["units"] = [{"id": 1, "start": 0, "end": 10, "speaker": "S1", "ar": "Source", "en": ""}]

    def proofread(self, job, settings, *callbacks):
        self.events.append(("proofread", job.data["direction"]))
        tracks.remember_source(job)

    def translate(self, job, settings, *callbacks):
        direction = job.data["direction"]
        self.events.append(("translate", direction))
        if direction in self.fail_directions:
            raise RuntimeError(f"Mock translation failure: {direction}")
        for unit in job.units:
            unit["en"] = f"Translated into {direction}"
        job.data["translation_model"] = settings.llm_model

    def dub(self, job, settings, *callbacks):
        direction = job.data["direction"]
        self.events.append(("dub", direction, runs.project_config_of(settings)))
        if direction == self.cancel_direction:
            self.queued[-1][0].cancel = True
            raise self.context["Cancelled"]()
        path = f"output/{direction.split('-')[1]}/dubbed_burned.mp4"
        job.path(path).write_bytes(f"finished {direction}".encode())
        job.data.update(outputs=[path], stage="done")

    def prepared(self):
        self.transcribe(self.job, self.settings)
        tracks.remember_source(self.job)
        self.events.clear()

    def build_track(self, job, settings):
        self.events.append(("mix", job.data["direction"]))
        return job.units, job.data["duration"], 0

    def render(self, job, settings, units, duration, tail):
        direction = job.data["direction"]
        self.events.append(("render", direction))
        output = job.path(f"output/{direction.split('-')[1]}/dubbed_burned.mp4")
        output.write_bytes(f"rendered {direction}".encode())
        return [output]

    def start(self, directions, config=None, **options):
        return self.context["start_language_batch"]("job", directions, config, **options)

    def finished_tracks(self):
        self.prepared()
        for direction in ("ar-en", "ar-fr"):
            tracks.switch(self.job, direction)
            for unit in self.job.units:
                unit["en"] = f"Approved translation {direction}"
                unit["tts"] = {"wav": f"tts/{direction}.wav"}
            self.job.path(f"tts/{direction}.wav").write_bytes(b"mock existing speech")
            path = f"output/{direction.split('-')[1]}/dubbed_burned.mp4"
            self.job.path(path).write_bytes(f"approved {direction}".encode())
            self.job.data.update(outputs=[path], stage="done", translation_model="approved-model",
                                 share={"title": f"Approved title {direction}", "description": "Approved description"},
                                 flex_plan=[{"a": 0, "b": 10, "f": 1, "hold": 0}])
            record = runs.new_run(self.job, "full", runs.project_config_of(self.settings))
            record["status"] = "done"
            runs.snapshot(self.job, record)
        tracks.switch(self.job, "ar-en")
        self.events.clear()

    def language_state(self, direction):
        data = deendub.language_snapshots(self.job.data)[direction]
        return copy.deepcopy({key: data.get(key) for key in tracks.TRACK_KEYS})

    def legacy_finished(self, with_history=True, backslash=False):
        """Old disk format: one top-level English dub, no language/track metadata."""
        self.prepared()
        self.job.data.pop("direction")
        self.job.data.pop("base_units")
        output = "output\\dubbed_burned.mp4" if backslash else "output/dubbed_burned.mp4"
        self.job.path(output).write_bytes(b"unchanged legacy English video")
        self.job.path("tts/legacy.wav").write_bytes(b"unchanged legacy English speech")
        self.job.units[0].update(en="Reviewed legacy English translation", say="Reviewed pronunciation",
                                 tts={"wav": "tts/legacy.wav"}, place=0, dub_end=10, speedup=1)
        self.job.data.update(outputs=[output], stage="done", translation_model="legacy-model",
                             share={"title": "Legacy English title", "description": "Legacy description"},
                             flex_plan=[{"a": 0, "b": 10, "f": 1, "hold": 0}])
        if with_history:
            record = runs.ensure_base(self.job, self.settings)
            record.pop("direction", None)  # observed in older on-disk run records
        self.events.clear()

    def test_selection_rejects_empty_invalid_and_mixed_source_languages(self):
        for value in ([], None, "ar-en", ["ar-xx"], ["ar-en", "en-ar"], [1], [{}]):
            with self.subTest(value=value), self.assertRaises(HttpError) as caught:
                self.context["selected_directions"](self.job, value)
            self.assertEqual(caught.exception.status_code, 400)
        self.assertEqual(self.context["selected_directions"](self.job, ["ar-fr", "ar-en"]), ["ar-fr", "ar-en"])

    def test_duplicate_selection_cannot_create_duplicate_work(self):
        try:
            selected = self.context["selected_directions"](self.job, ["ar-en", "ar-en"])
        except HttpError as error:
            self.assertEqual(error.status_code, 400)
        else:
            self.assertEqual(selected, ["ar-en"])

    def test_incompatible_engine_fails_before_enqueue_or_generation(self):
        with self.assertRaises(HttpError) as caught:
            self.start(["ar-en", "ar-ur"], {"voices": {"S1": {"engine": "chatterbox", "voice": "clone"}}})
        self.assertEqual(caught.exception.status_code, 400)
        self.assertEqual(self.queued, [])
        self.assertEqual(self.events, [])
        self.assertNotIn("runs", self.job.data)

    def test_one_queue_task_one_shared_source_pass_and_identical_saved_presets(self):
        config = {"keep_dhikr": False, "caption_scale": .82,
                  "voices": {"S1": {"engine": "higgs", "voice": "clone", "speed": .94, "follow_line": False}}}
        result = self.start(["ar-en", "ar-fr", "ar-ur"], config)
        self.assertEqual(result["kind"], "languages")
        self.assertEqual(len(self.queued), 1)
        # The queued request owns a snapshot even if the caller later changes its object.
        config["voices"]["S1"]["speed"] = 1.9
        self.execute()
        self.assertEqual([e[0] for e in self.events].count("transcribe"), 1)
        self.assertEqual([e[0] for e in self.events].count("proofread"), 1)
        self.assertEqual([e[1] for e in self.events if e[0] == "translate"], ["ar-en", "ar-fr", "ar-ur"])
        dubbed = [e for e in self.events if e[0] == "dub"]
        self.assertEqual([e[1] for e in dubbed], ["ar-en", "ar-fr", "ar-ur"])
        self.assertTrue(all(e[2] == dubbed[0][2] for e in dubbed))
        self.assertEqual(dubbed[0][2]["voices"]["S1"]["speed"], .94)
        finished = [r for r in self.job.data["runs"] if r["status"] == "done" and r.get("direction") in ("ar-en", "ar-fr", "ar-ur")]
        self.assertEqual(len(finished), 3)
        self.assertTrue(all(r["config"] == finished[0]["config"] for r in finished))
        self.assertEqual(self.job.data["direction"], "ar-en")
        self.assertEqual(self.job.data["stage"], "done")

    def test_prepared_source_is_reused_and_prior_completed_output_remains_in_history(self):
        self.prepared()
        self.job.data.pop("base_units")  # legacy projects still have reusable source lines
        old = self.job.path("output/en/dubbed_burned.mp4")
        old.write_bytes(b"previous approved English output")
        self.job.data.update(outputs=["output/en/dubbed_burned.mp4"], stage="done")
        prior = runs.ensure_base(self.job, self.settings)
        old_archive = self.job.dir / prior["outputs"][0]
        self.start(["ar-en", "ar-fr"])
        self.execute()
        self.assertFalse(any(e[0] in ("transcribe", "proofread") for e in self.events))
        self.assertEqual(old_archive.read_bytes(), b"previous approved English output")
        self.assertIn(prior, self.job.data["runs"])
        self.assertEqual(self.job.data["direction"], "ar-en")

    def test_failed_regeneration_restores_previous_output_and_finishes_next_language(self):
        self.prepared()
        self.job.path("output/en/dubbed_burned.mp4").write_bytes(b"prior English")
        previous_share = {"title": "Approved English title", "description": "Reviewed description"}
        self.job.data.update(outputs=["output/en/dubbed_burned.mp4"], stage="done", share=previous_share)
        prior = runs.ensure_base(self.job, self.settings)
        self.fail_directions.add("ar-en")
        self.start(["ar-en", "ar-fr"])
        with self.assertRaisesRegex(RuntimeError, "1 of 2 languages finished"):
            self.execute()
        self.assertEqual(self.job.data["direction"], "ar-fr")
        restored = self.job.data["tracks"]["ar-en"]
        self.assertEqual(restored["stage"], "done")
        self.assertEqual(restored["active_run"], prior["id"])
        self.assertEqual((self.job.dir / restored["outputs"][0]).read_bytes(), b"prior English")
        self.assertEqual(restored["share"], previous_share)

    def test_finished_language_without_own_history_is_archived_before_regeneration(self):
        self.prepared()
        self.job.path("output/en/dubbed_burned.mp4").write_bytes(b"prior English")
        self.job.data.update(outputs=["output/en/dubbed_burned.mp4"], stage="done")
        runs.ensure_base(self.job, self.settings)
        tracks.switch(self.job, "ar-fr")
        self.job.path("output/fr/dubbed_burned.mp4").write_bytes(b"French without run history")
        self.job.data.update(outputs=["output/fr/dubbed_burned.mp4"], stage="done")
        tracks.switch(self.job, "ar-en")
        self.fail_directions.add("ar-fr")
        self.start(["ar-fr", "ar-pt"])
        with self.assertRaisesRegex(RuntimeError, "1 of 2 languages finished"):
            self.execute()
        restored = self.job.data["tracks"]["ar-fr"]
        self.assertEqual(restored["stage"], "done")
        self.assertTrue(restored["active_run"])
        self.assertTrue(restored["outputs"][0].startswith("runs/"))
        self.assertEqual((self.job.dir / restored["outputs"][0]).read_bytes(), b"French without run history")

    def test_one_language_failure_does_not_prevent_later_languages(self):
        self.prepared()
        self.fail_directions.add("ar-fr")
        self.start(["ar-en", "ar-fr", "ar-pt"])
        with self.assertRaisesRegex(RuntimeError, "2 of 3 languages finished"):
            self.execute()
        self.assertEqual([e[1] for e in self.events if e[0] == "dub"], ["ar-en", "ar-pt"])
        statuses = {r["direction"]: r["status"] for r in self.job.data["runs"]}
        self.assertEqual(statuses, {"ar-en": "done", "ar-fr": "error", "ar-pt": "done"})
        self.assertEqual(self.job.data["direction"], "ar-en")

    def test_partial_batch_keeps_last_successful_render_done_in_worker_status(self):
        self.prepared()
        def translate(job, settings, log, on_stage):
            on_stage("translate", .1)
            self.translate(job, settings, log, on_stage)
        def dub(job, settings, log, on_stage):
            on_stage("tts", .1)
            if job.data["direction"] == "ar-ur":
                raise RuntimeError("The voice did not produce a verified Urdu take.")
            on_stage("mix")
            on_stage("render")
            self.dub(job, settings, log, on_stage)
        self.context["pipeline"].translate_step = translate
        self.context["pipeline"].dub = dub
        self.start(["ar-es", "ar-ur", "ar-pt"])
        task = self.execute_worker()
        self.assertEqual(task.state, "error")
        self.assertIn("2 of 3 languages finished. Urdu:", task.error)
        stages = {stage["key"]: stage for stage in task.view()["stages"]}
        for direction in ("ar-es", "ar-pt"):
            for key in ("translate", "tts", "mix", "render"):
                self.assertEqual(stages[f"{direction}:{key}"]["status"], "done")
                self.assertEqual(stages[f"{direction}:{key}"]["frac"], 1.0)
                self.assertIsNotNone(stages[f"{direction}:{key}"]["ended"])
        self.assertEqual(stages["ar-ur:tts"]["status"], "error")
        self.assertEqual(stages["ar-ur:mix"]["status"], "skipped")
        self.assertEqual(stages["ar-ur:render"]["status"], "skipped")
        self.assertFalse(any(stage["status"] in ("running", "pending") for stage in stages.values()))
        statuses = {r["direction"]: r["status"] for r in self.job.data["runs"]}
        self.assertEqual(statuses, {"ar-es": "done", "ar-ur": "error", "ar-pt": "done"})

    def test_render_only_partial_batch_keeps_completed_last_language_done(self):
        self.finished_tracks()
        def render(job, settings, units, duration, tail):
            if job.data["direction"] == "ar-en":
                raise RuntimeError("Mock video render failure")
            return self.render(job, settings, units, duration, tail)
        self.context["render"].render = render
        self.start(["ar-en", "ar-fr"], kind="render")
        task = self.execute_worker()
        self.assertEqual(task.state, "error")
        self.assertIn("1 of 2 languages finished", task.error)
        statuses = {stage["key"]: stage["status"] for stage in task.stages}
        self.assertEqual(statuses, {"ar-en:mix": "done", "ar-en:render": "error",
                                    "ar-fr:mix": "done", "ar-fr:render": "done"})

    def test_cancellation_stops_remaining_languages(self):
        self.prepared()
        self.cancel_direction = "ar-en"
        self.start(["ar-en", "ar-fr"])
        with self.assertRaises(self.context["Cancelled"]):
            self.execute()
        self.assertFalse(any(e[1] == "ar-fr" for e in self.events))
        self.assertEqual(self.job.data["runs"][0]["status"], "cancelled")

    def test_cancelled_queued_batch_never_starts_models(self):
        self.start(["ar-en", "ar-fr"])
        self.queued[-1][0].cancel = True
        with self.assertRaises(self.context["Cancelled"]):
            self.execute()
        self.assertEqual(self.events, [])
        self.context["engines"].ensure_speech.assert_not_called()

    def test_shared_source_failure_does_not_start_any_target(self):
        self.context["pipeline"].transcribe = Mock(side_effect=RuntimeError("No intelligible source"))
        self.start(["ar-en", "ar-fr"])
        with self.assertRaisesRegex(RuntimeError, "No intelligible source"):
            self.execute()
        self.assertEqual(self.events, [])
        self.assertFalse(self.job.data.get("runs"))

    def test_publishing_or_active_generation_blocks_a_new_batch(self):
        self.publisher_active = True
        with self.assertRaises(HttpError) as caught:
            self.start(["ar-en"])
        self.assertEqual(caught.exception.status_code, 409)
        self.publisher_active = False
        self.context["tasks"]["job"] = SimpleNamespace(state="running")
        with self.assertRaises(HttpError) as caught:
            self.start(["ar-en"])
        self.assertEqual(caught.exception.status_code, 409)
        self.assertEqual(self.queued, [])

    def test_new_upload_waits_for_language_choice_even_with_legacy_auto_dub(self):
        self.context["start_run"] = Mock(side_effect=AssertionError("New upload must not auto-generate"))
        result = self.context["start_new_job"]("job")
        self.assertEqual(result["state"], "idle")
        self.assertEqual(self.job.data["stage"], "ready")
        self.assertEqual(self.queued, [])
        self.assertEqual(self.events, [])

    def test_new_link_downloads_but_waits_before_translation_or_dubbing(self):
        self.context["start_run"] = Mock(side_effect=AssertionError("New link must not auto-generate"))
        result = self.context["start_new_job"]("job", download_url="https://example.com/clip")
        self.assertEqual(result["kind"], "download")
        self.execute()
        self.assertEqual(self.events, [("download", "https://example.com/clip")])
        self.assertEqual(self.job.data["stage"], "ready")

    def test_language_selection_route_saves_without_starting_or_switching_tracks(self):
        result = self.context["save_languages"]("job", {"languages": ["ar-fr", "ar-ur"]})
        self.assertEqual(result, {"selected_languages": ["ar-fr", "ar-ur"]})
        self.assertEqual(self.job.data["direction"], "ar-en")
        self.assertEqual(self.queued, [])
        self.assertFalse(self.job.data.get("tracks"))
        with self.assertRaises(HttpError):
            self.context["save_languages"]("job", {"languages": ["en-ar"]})
        self.assertEqual(self.job.data["selected_languages"], ["ar-fr", "ar-ur"])
        cleared = self.context["save_languages"]("job", {"languages": []})
        self.assertEqual(cleared, {"selected_languages": []})
        self.assertEqual(self.job.data["direction"], "ar-en")
        with self.assertRaises(HttpError):
            self.start([])
        self.assertEqual(self.queued, [])

    def test_batch_route_forwards_selected_languages_and_preset(self):
        handler = Mock(return_value={"state": "queued", "kind": "languages"})
        self.context["start_language_batch"] = handler
        config = {"keep_dhikr": False}
        result = self.context["create_language_dubs"]("job", {"languages": ["ar-fr"], "config": config})
        handler.assert_called_once_with("job", ["ar-fr"], config)
        self.assertEqual(result["state"], "queued")

    def test_french_only_revoice_preserves_english_bytes_state_and_history(self):
        self.finished_tracks()
        english, french = self.language_state("ar-en"), self.language_state("ar-fr")
        english_bytes = (self.job.dir / english["outputs"][0]).read_bytes()
        english_history = copy.deepcopy([r for r in self.job.data["runs"] if r["direction"] == "ar-en"])
        self.start(["ar-fr"], kind="voice")
        self.execute()
        self.assertEqual([event[0] for event in self.events], ["dub"])
        self.assertEqual(self.language_state("ar-en"), english)
        self.assertEqual((self.job.dir / english["outputs"][0]).read_bytes(), english_bytes)
        self.assertEqual([r for r in self.job.data["runs"] if r["direction"] == "ar-en"], english_history)
        latest = self.job.data["runs"][-1]
        self.assertEqual((latest["direction"], latest["kind"], latest["status"]), ("ar-fr", "voice", "done"))
        self.assertEqual([u["en"] for u in self.job.units], [u["en"] for u in french["units"]])
        self.assertEqual(self.job.data["share"], french["share"])

    def test_french_only_render_reuses_audio_and_preserves_english_exactly(self):
        self.finished_tracks()
        english, french = self.language_state("ar-en"), self.language_state("ar-fr")
        english_bytes = (self.job.dir / english["outputs"][0]).read_bytes()
        audio_before = {u["tts"]["wav"]: (self.job.dir / u["tts"]["wav"]).read_bytes() for u in french["units"]}
        self.start(["ar-fr"], {"caption_scale": .9}, kind="render")
        self.execute()
        self.assertEqual([event[0] for event in self.events], ["background", "mix", "render"])
        self.assertEqual(self.language_state("ar-en"), english)
        self.assertEqual((self.job.dir / english["outputs"][0]).read_bytes(), english_bytes)
        self.assertEqual({path: (self.job.dir / path).read_bytes() for path in audio_before}, audio_before)
        self.assertEqual(self.job.units, french["units"])
        self.assertEqual(self.job.data["share"], french["share"])
        latest = self.job.data["runs"][-1]
        self.assertEqual((latest["direction"], latest["kind"], latest["status"]), ("ar-fr", "render", "done"))
        self.assertEqual(latest["config"]["caption_scale"], .9)

    def test_revoice_missing_target_translation_is_rejected_before_queue(self):
        self.prepared()
        with self.assertRaises(HttpError) as caught:
            self.start(["ar-fr"], kind="voice")
        self.assertEqual(caught.exception.status_code, 400)
        self.assertEqual(self.queued, [])
        self.assertFalse(self.events)

    def test_render_missing_target_speech_is_rejected_before_queue(self):
        self.finished_tracks()
        for unit in self.job.data["tracks"]["ar-fr"]["units"]:
            unit.pop("tts", None)
        with self.assertRaises(HttpError) as caught:
            self.start(["ar-en", "ar-fr"], kind="render")
        self.assertEqual(caught.exception.status_code, 400)
        self.assertEqual(self.queued, [])
        self.assertFalse(self.events)

    def test_render_missing_audio_file_is_rejected_before_any_selected_language_starts(self):
        self.finished_tracks()
        unit = self.job.data["tracks"]["ar-fr"]["units"][0]
        (self.job.dir / unit["tts"]["wav"]).unlink()
        with self.assertRaises(HttpError) as caught:
            self.start(["ar-en", "ar-fr"], kind="render")
        self.assertEqual(caught.exception.status_code, 400)
        self.assertEqual(self.queued, [])
        self.assertFalse(self.events)

    def test_selected_full_rerun_reanalyzes_source_once_and_keeps_english_output(self):
        self.finished_tracks()
        tracks.switch(self.job, "ar-pt")
        tracks.switch(self.job, "ar-en")
        english = self.language_state("ar-en")
        self.start(["ar-fr", "ar-pt"], kind="full")
        self.execute()
        self.assertEqual([e[0] for e in self.events].count("transcribe"), 1)
        self.assertEqual([e[0] for e in self.events].count("proofread"), 1)
        self.assertEqual([e[1] for e in self.events if e[0] == "translate"], ["ar-fr", "ar-pt"])
        self.assertEqual([e[1] for e in self.events if e[0] == "dub"], ["ar-fr", "ar-pt"])
        self.assertEqual(self.language_state("ar-en"), english)

    def test_failed_shared_source_rerun_restores_reviewed_source_and_existing_tracks(self):
        self.finished_tracks()
        english, french = self.language_state("ar-en"), self.language_state("ar-fr")
        reviewed_source = copy.deepcopy(self.job.data["base_units"])

        def changed_transcript(job, settings, *callbacks):
            self.transcribe(job, settings, *callbacks)
            job.units[0]["ar"] = "New source text not yet reviewed"
            tracks.remember_source(job)  # the real transcribe step also updates the shared source

        self.context["pipeline"].transcribe = changed_transcript
        self.context["pipeline"].proofread = Mock(side_effect=RuntimeError("Proofreading failed"))
        self.start(["ar-fr"], kind="full")
        with self.assertRaisesRegex(RuntimeError, "Proofreading failed"):
            self.execute()
        self.assertEqual(self.language_state("ar-en"), english)
        restored = self.language_state("ar-fr")
        self.assertEqual({k: v for k, v in restored.items() if k != "outputs"},
                         {k: v for k, v in french.items() if k != "outputs"})
        self.assertEqual((self.job.dir / restored["outputs"][0]).read_bytes(), b"approved ar-fr")
        self.assertEqual(self.job.data["base_units"], reviewed_source)

    def test_translate_only_rerun_does_not_voice_and_records_a_review_run(self):
        self.finished_tracks()
        english = self.language_state("ar-en")
        self.start(["ar-fr"], kind="translate", through="translate")
        self.execute()
        self.assertEqual([e[0] for e in self.events], ["translate"])
        self.assertEqual(self.language_state("ar-en"), english)
        latest = self.job.data["runs"][-1]
        self.assertEqual((latest["direction"], latest["kind"], latest["status"]), ("ar-fr", "translate", "done"))
        self.assertEqual(latest["outputs"], [])
        self.assertEqual(self.job.data["stage"], "review")

    def test_translate_through_voice_rerun_uses_only_selected_language(self):
        self.finished_tracks()
        english = self.language_state("ar-en")
        self.start(["ar-fr"], kind="translate", through="voice")
        self.execute()
        self.assertEqual([e[0] for e in self.events], ["translate", "dub"])
        self.assertEqual(self.language_state("ar-en"), english)
        latest = self.job.data["runs"][-1]
        self.assertEqual((latest["direction"], latest["kind"], latest["status"]), ("ar-fr", "translate+", "done"))

    def test_rerun_route_forwards_selected_languages_mode_and_range(self):
        handler = Mock(return_value={"state": "queued", "kind": "languages"})
        self.context["start_language_batch"] = handler
        self.context["rerun_language_dubs"]("job", {"languages": ["ar-fr"], "config": {"keep_dhikr": False},
                                                    "kind": "translate", "through": "voice"})
        handler.assert_called_once_with("job", ["ar-fr"], {"keep_dhikr": False}, kind="translate", through="voice")

    def test_legacy_project_adds_spanish_and_urdu_without_new_project_or_changing_english(self):
        self.legacy_finished()
        english = self.language_state("ar-en")
        history = copy.deepcopy(self.job.data["runs"])
        original_project = self.job
        original_directory = self.job.dir
        self.assertNotIn("direction", self.job.data)
        self.assertNotIn("tracks", self.job.data)
        self.assertNotIn("base_units", self.job.data)
        result = self.start(["ar-es", "ar-ur"])
        self.execute()
        self.assertIs(self.job, original_project)
        self.assertEqual(self.job.dir, original_directory)
        self.assertEqual(result["job"], "job")
        self.assertEqual(len(self.queued), 1)
        self.assertEqual([event[1] for event in self.events if event[0] == "translate"], ["ar-es", "ar-ur"])
        self.assertEqual([event[1] for event in self.events if event[0] == "dub"], ["ar-es", "ar-ur"])
        self.assertFalse(any(event[0] in ("download", "transcribe", "proofread") for event in self.events))
        self.assertEqual(self.language_state("ar-en"), english)
        self.assertEqual((self.job.dir / english["outputs"][0]).read_bytes(), b"unchanged legacy English video")
        self.assertEqual((self.job.dir / "tts/legacy.wav").read_bytes(), b"unchanged legacy English speech")
        self.assertEqual(self.job.data["runs"][:len(history)], history)
        self.assertEqual(self.job.data["base_units"][0]["ar"], english["units"][0]["ar"])
        self.assertEqual(self.job.data["base_units"][0]["en"], "")
        self.assertNotIn("tts", self.job.data["base_units"][0])
        self.assertNotIn("say", self.job.data["base_units"][0])

    def test_legacy_windows_paths_and_no_history_remain_usable_after_adding_language(self):
        self.legacy_finished(with_history=False, backslash=True)
        english = self.language_state("ar-en")
        self.start(["ar-es"])
        self.execute()
        self.assertEqual(self.language_state("ar-en"), english)
        self.assertFalse(any(event[0] in ("transcribe", "proofread") for event in self.events))
        tracks.switch(self.job, "ar-en")
        self.assertEqual(self.job.data["outputs"], ["output\\dubbed_burned.mp4"])
        self.assertEqual(self.job.data["share"], english["share"])
        self.assertEqual((self.job.dir / self.job.data["outputs"][0]).read_bytes(), b"unchanged legacy English video")
        self.assertEqual([record["direction"] for record in self.job.data["runs"]], ["ar-es"])


if __name__ == "__main__":
    unittest.main()
