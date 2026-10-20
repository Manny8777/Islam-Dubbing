"""Local publisher safety, resumability and no-generation integration checks.

Run: python -m unittest discover -s tests -p test_deendub_publish.py
All remote calls are mocked. This test never uploads or publishes real media.
"""
import json
import ast
from functools import wraps
import os
from pathlib import Path
import tempfile
import threading
import time
import unittest
from unittest.mock import patch

import requests

from dubber import deendub


class FakeRemote:
    def __init__(self):
        self.calls = []
        self.uploads = {}
        self.finished = False
        self.video_done = False
        self.thumb_done = False
        self.published = False
        self.title = None
        self.description = None
        self.fail_part = None
        self.expired = False
        self.gate = None
        self.revision = "revision"

    def __call__(self, token):
        return self

    def call(self, method, path, body=None, data=None, headers=None):
        self.calls.append((method, path, body))
        if path == "/api/admin/imports":
            if self.gate:
                self.gate.wait(3)
            return {"dub": {"id": "dub-1", "status": "done" if self.published else "review",
                            "title": self.title or body["title"], "description": self.description or body["description"],
                            "video_url": "/video" if self.video_done else None,
                            "thumb_url": "/thumb" if self.thumb_done else None},
                    "published_url": "https://deendub.com/#/watch?v=dub-1&lang=en",
                    "renderer_revision": self.revision, "render_generation": None}
        if path.endswith("/upload/status"):
            if self.expired:
                raise deendub.PublishError("expired", 410)
            return {"complete": self.finished}
        if path.endswith("/upload"):
            if body["kind"] == "thumb":
                return {"url": "https://deendub.com/api/blob/thumb"}
            return {"token": "private-resume-token", "part_size": 1024 * 1024,
                    "part_count": (body["size"] + 1024 * 1024 - 1) // (1024 * 1024)}
        if "/upload/part/" in path:
            number = int(path.rsplit("/", 1)[1])
            if number == self.fail_part:
                raise deendub.PublishError("temporary failure", 503)
            self.uploads[number] = self.uploads.get(number, 0) + 1
            return {"partNumber": number, "etag": f"etag-{number}"}
        if path.endswith("/upload/finish"):
            self.finished = True
            return {"ok": True}
        if path.endswith("/complete"):
            if body["kind"] == "thumb":
                self.thumb_done = True
            else:
                self.video_done = True
            return {"id": "dub-1"}
        if path.endswith("/publish"):
            self.published = True
            self.title, self.description = body["title"], body["description"]
            return {"id": "dub-1", "status": "done"}
        if path.endswith("/details"):
            self.title, self.description = body["title"], body["description"]
            return {"id": "dub-1", "status": "done"}
        raise AssertionError(path)

    def upload_thumbnail(self, target, data):
        assert data == b"jpeg"

    def close(self):
        pass


class PublisherTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.workspace = self.root / "workspace"
        self.job = self.workspace / "test-job"
        self.output = self.job / "output" / "dubbed.mp4"
        self.output.parent.mkdir(parents=True)
        self.output.write_bytes(b"a" * (1024 * 1024 + 5))
        self.subtitle = self.output.parent / "subs_en.srt"
        self.subtitle.write_text("1\n00:00:00,000 --> 00:00:01,000\nA faithful translation.\n", encoding="utf-8")
        self.job_data = {"outputs": ["output/dubbed.mp4", "output/subs_en.srt"], "direction": "ar-en"}
        self.body = {"path": "output/dubbed.mp4", "title": "A useful title", "description": "The description."}
        self.remote = FakeRemote()
        self.publisher = deendub.Publisher(self.root, self.workspace, self.remote)
        self.env = patch.dict(os.environ, {"DEENDUB_ADMIN_TOKEN": "private-admin-token"})
        self.env.start()
        self.probe = patch.object(deendub, "probe_video", return_value=10)
        self.probe.start()
        self.ffmpeg = patch.object(deendub.subprocess, "run", side_effect=self.thumbnail)
        self.ffmpeg.start()

    def tearDown(self):
        self.ffmpeg.stop()
        self.probe.stop()
        self.env.stop()
        self.temp.cleanup()

    def thumbnail(self, args, **kwargs):
        Path(args[-1]).write_bytes(b"jpeg")

    def run_publish(self):
        self.publisher.start("test-job", self.job, self.job_data, self.body)
        self.publisher.threads["test-job"].join(5)
        self.assertFalse(self.publisher.active("test-job"))
        return self.publisher.status("test-job")

    def test_publish_snapshots_metadata_uploads_media_and_no_generation(self):
        status = self.run_publish()
        self.assertEqual(status["state"], "published")
        self.assertEqual(status["url"], "https://deendub.com/#/watch?v=dub-1&lang=en")
        self.assertEqual(self.remote.uploads, {1: 1, 2: 1})
        payload = self.remote.calls[0][2]
        self.assertEqual(payload["title"], self.body["title"])
        self.assertEqual(payload["description"], self.body["description"])
        self.assertTrue(payload["subtitles_vtt"].startswith("WEBVTT\n"))
        self.assertIn("00:00:00.000", payload["subtitles_vtt"])
        self.assertTrue(all("/request" not in path and "/redo" not in path for _, path, _ in self.remote.calls))
        self.assertFalse((self.job / "job.json").exists(), "publisher must never save mutable job data")
        self.assertEqual(list((self.publisher.storage / "test-job").glob("*.mp4")), [])
        self.assertNotIn("token", json.dumps(status))

    def test_retry_resumes_checkpoint_after_restart_and_skips_uploaded_part(self):
        self.remote.fail_part = 2
        self.assertEqual(self.run_publish()["state"], "error")
        self.publisher = deendub.Publisher(self.root, self.workspace, self.remote)
        self.remote.fail_part = None
        self.assertEqual(self.run_publish()["state"], "published")
        self.assertEqual(self.remote.uploads, {1: 1, 2: 1})

    def test_expired_session_cleared_for_next_retry(self):
        self.remote.fail_part = 2
        self.run_publish()
        self.remote.expired = True
        self.remote.fail_part = None
        self.assertEqual(self.run_publish()["state"], "error")
        self.assertNotIn("upload", self.publisher._read("test-job"))
        self.remote.expired = False
        self.assertEqual(self.run_publish()["state"], "published")
        self.assertEqual(self.remote.uploads, {1: 2, 2: 1})

    def test_new_renderer_revision_starts_fresh_session_without_stale_status_loop(self):
        self.remote.fail_part = 2
        self.run_publish()
        self.remote.revision = "new-revision"
        self.remote.fail_part = None
        self.remote.calls.clear()
        self.assertEqual(self.run_publish()["state"], "published")
        self.assertEqual(self.remote.uploads, {1: 2, 2: 1})
        self.assertFalse(any(path.endswith("/upload/status") for _, path, _ in self.remote.calls))

    def test_duplicate_returns_existing_link_without_reupload(self):
        self.run_publish()
        self.remote.calls.clear()
        self.assertEqual(self.run_publish()["state"], "published")
        self.assertEqual([p for _, p, _ in self.remote.calls], ["/api/admin/imports"])

    def test_changed_output_gets_new_hash_and_no_old_checkpoint(self):
        self.remote.fail_part = 2
        self.run_publish()
        before = self.remote.calls[0][2]["sha256"]
        self.output.write_bytes(b"b" * (1024 * 1024 + 5))
        self.remote.calls.clear()
        self.remote.fail_part = None
        self.assertEqual(self.run_publish()["state"], "published")
        after = self.remote.calls[0][2]["sha256"]
        self.assertNotEqual(before, after)
        self.assertNotIn("/api/dubs/dub-1/upload/status", [p for _, p, _ in self.remote.calls])

    def test_duplicate_saves_edited_title_and_description_without_reupload(self):
        self.run_publish()
        self.body["title"] = "Edited title"
        self.body["description"] = "Edited description."
        self.remote.calls.clear()
        self.assertEqual(self.run_publish()["state"], "published")
        self.assertEqual(self.remote.title, self.body["title"])
        self.assertEqual([p for _, p, _ in self.remote.calls], ["/api/admin/imports", "/api/admin/dubs/dub-1/details"])

    def test_reverse_direction_uses_translated_logical_en_track(self):
        self.job_data["direction"] = "en-ar"
        self.subtitle.write_text("1\n00:00:00,000 --> 00:00:01,000\nالترجمة\n", encoding="utf-8")
        self.run_publish()
        payload = self.remote.calls[0][2]
        self.assertEqual(payload["target_lang"], "ar")
        self.assertEqual(payload["source_lang"], "en")
        self.assertIn("الترجمة", payload["subtitles_vtt"])

    def test_repeat_click_is_single_worker_and_conflicting_metadata_rejected(self):
        self.remote.gate = threading.Event()
        self.publisher.start("test-job", self.job, self.job_data, self.body)
        first = self.publisher.threads["test-job"]
        self.publisher.start("test-job", self.job, self.job_data, self.body)
        self.assertIs(first, self.publisher.threads["test-job"])
        with self.assertRaises(deendub.PublishError) as caught:
            self.publisher.start("test-job", self.job, self.job_data, {**self.body, "title": "Changed"})
        self.assertEqual(caught.exception.status, 409)
        self.remote.gate.set()
        first.join(5)

    def test_status_only_returns_safe_fields_and_does_not_change_state_file(self):
        state = {"state": "uploading", "progress": .4, "message": "Uploading", "upload": {"token": "secret"},
                 "_previous": {"token": "secret"}}
        self.publisher._save("test-job", state)
        before = (self.publisher.storage / "test-job" / "state.json").read_bytes()
        public = self.publisher.status("test-job")
        self.assertEqual(public["state"], "error")
        self.assertNotIn("secret", json.dumps(public))
        self.assertEqual(before, (self.publisher.storage / "test-job" / "state.json").read_bytes())

    def test_path_traversal_even_if_in_outputs_is_rejected(self):
        outside = self.root / "outside.mp4"
        outside.write_bytes(b"abc")
        for selected in ["../../outside.mp4", str(outside), "output/subs_en.srt"]:
            with self.assertRaises(deendub.PublishError):
                deendub.checked_output(self.job, [selected], selected, self.workspace)

    def test_resolved_workspace_junction_supported(self):
        self.assertEqual(deendub.checked_output(self.job, self.job_data["outputs"],
                         self.body["path"], self.workspace), self.output.resolve())


class SecurityTests(unittest.TestCase):
    def test_origin_and_host(self):
        for host in ["127.0.0.1:7860", "localhost:7860", "[::1]:7860"]:
            deendub.require_local_request(host, "http://" + host, "127.0.0.1")
            deendub.require_local_request(host, None, "127.0.0.1")
        for host, origin, client in [
            ("attacker.example:7860", "http://attacker.example:7860", "127.0.0.1"),
            ("127.0.0.1:7860", "https://attacker.example", "127.0.0.1"),
            ("127.0.0.1:7860", "null", "127.0.0.1"),
            ("127.0.0.1:7860", "http://127.0.0.1:9999", "127.0.0.1"),
            ("127.0.0.1:7860", None, "192.168.1.100"),
            ("localhost:7860@evil.example", None, "127.0.0.1"),
        ]:
            with self.assertRaises(deendub.PublishError):
                deendub.require_local_request(host, origin, client)

    def test_remote_network_errors_do_not_expose_tokens(self):
        class Session:
            def request(self, *args, **kwargs):
                raise requests.RequestException("secret-token https://deendub.com?token=secret")
        remote = deendub.Remote("secret-token", Session())
        with patch.object(deendub.time, "sleep"), self.assertRaises(deendub.PublishError) as caught:
            remote.call("POST", "/api/admin/imports", {})
        self.assertNotIn("secret", str(caught.exception))

    def test_remote_disallows_redirects_and_sends_expected_origin(self):
        class Response:
            status_code = 302
            def json(self):
                return {"error": "https://other.example/?token=secret-token"}
            def close(self):
                pass
        class Session:
            def request(inner, *args, **kwargs):
                self.assertFalse(kwargs["allow_redirects"])
                self.assertEqual(kwargs["headers"]["Origin"], deendub.BASE)
                return Response()
        with self.assertRaises(deendub.PublishError) as caught:
            deendub.Remote("secret-token", Session()).call("POST", "/api/admin/imports", {})
        self.assertNotIn("secret-token", str(caught.exception))

    def test_thumbnail_does_not_send_admin_token_and_validates_host(self):
        class Response:
            status_code = 200
            def close(self):
                pass
        class Session:
            def request(inner, *args, **kwargs):
                self.assertNotIn("Authorization", kwargs["headers"])
                return Response()
        remote = deendub.Remote("secret-token", Session())
        remote.upload_thumbnail({"url": "https://abc.r2.cloudflarestorage.com/bucket/key?sig=a"}, b"jpeg")
        with self.assertRaises(deendub.PublishError):
            remote.upload_thumbnail({"url": "https://attacker.example/upload"}, b"jpeg")

    def test_metadata_validation(self):
        for body in [{"title": ""}, {"title": "x" * 141}, {"title": "x", "description": "x" * 10001}]:
            with self.assertRaises(deendub.PublishError):
                deendub.metadata(body)


class ServerConcurrencyTests(unittest.TestCase):
    def test_output_mutations_block_while_publishing(self):
        # Compile the real route functions without booting the GPU/server dependencies.
        source = (Path(__file__).resolve().parents[1] / "server.py").read_text(encoding="utf-8")
        wanted = {"preserve_publishing_output", "start_run", "start_prepare", "set_direction",
                  "activate_run", "delete_run"}
        functions = [n for n in ast.parse(source).body if isinstance(n, ast.FunctionDef) and n.name in wanted]
        for fn in functions:
            fn.decorator_list = [d for d in fn.decorator_list
                                 if isinstance(d, ast.Name) and d.id == "preserve_publishing_output"]
        class HttpError(Exception):
            def __init__(self, status, detail):
                self.status_code = status
        class Publisher:
            lock = threading.RLock()
            def active(self, job_id):
                return True
        context = {"wraps": wraps, "HTTPException": HttpError, "deendub_publisher": Publisher(),
                   "Body": lambda *a: None}
        exec(compile(ast.Module(body=functions, type_ignores=[]), "server.py", "exec"), context)
        for name, args in [("start_run", ("job", "render")), ("start_prepare", ("job",)),
                           ("set_direction", ("job", {"direction": "en-ar"})),
                           ("activate_run", ("job", 1)), ("delete_run", ("job", 1))]:
            with self.subTest(name=name), self.assertRaises(HttpError) as caught:
                context[name](*args)
            self.assertEqual(caught.exception.status_code, 409)


if __name__ == "__main__":
    unittest.main()
