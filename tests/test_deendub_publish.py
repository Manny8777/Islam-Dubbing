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
        self.source_done = False
        self.source_uploads = {}
        self.source_fail_part = None
        self.source_expired = False
        self.source_details = None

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
                            "source_ready": self.source_done,
                            "thumb_url": "/thumb" if self.thumb_done else None},
                    "published_url": "https://deendub.com/#/watch?v=dub-1&lang=en",
                    "renderer_revision": self.revision, "render_generation": None}
        if "/api/admin/imports/dub-1/source" in path:
            if path.endswith("/source"):
                self.source_details = body
                if self.source_done:
                    return {"existing": True, "complete": True, "dub": {"source_ready": True}}
                return {"token": "private-source-token", "part_size": 1024 * 1024,
                        "part_count": (body["size"] + 1024 * 1024 - 1) // (1024 * 1024)}
            if path.endswith("/status"):
                if self.source_expired:
                    raise deendub.PublishError("expired", 410)
                return {"complete": self.source_done, "attached": self.source_done}
            if "/part/" in path:
                number = int(path.rsplit("/", 1)[1])
                if number == self.source_fail_part:
                    raise deendub.PublishError("temporary source failure", 503)
                self.source_uploads[number] = self.source_uploads.get(number, 0) + 1
                return {"partNumber": number, "etag": f"source-etag-{number}"}
            if path.endswith("/complete"):
                self.source_done = True
                return {"complete": True, "attached": True, "dub": {"source_ready": True}}
            raise AssertionError(path)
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


class ReplacementRemote(FakeRemote):
    """Keep the currently published rendition live until a staged commit."""
    def __init__(self):
        super().__init__()
        self.live_sha = None
        self.incoming = None
        self.pending = None
        self.fail_commit = False
        self.lose_commit_response = False
        self.thumbnail_uploads = 0

    def call(self, method, path, body=None, data=None, headers=None):
        if path == "/api/admin/imports":
            result = super().call(method, path, body, data, headers)
            self.incoming = body
            if self.published and body["sha256"] != self.live_sha:
                if not self.pending or self.pending["sha256"] != body["sha256"]:
                    self.pending = {**body, "id": body["sha256"]}
                    self.finished = False
                else:
                    self.pending.update(body)
                result.update(replacement={"id": self.pending["id"]},
                              renderer_revision="local-republish-v1", render_generation=self.pending["id"])
            return result
        if "/replacements/" in path and path.endswith("/thumbnail"):
            self.calls.append((method, path, body))
            assert method == "PUT" and data == b"jpeg"
            assert headers == {"Content-Type": "image/jpeg"}
            self.thumbnail_uploads += 1
            return {"key": "replacement/" + self.pending["id"] + ".jpg"}
        if "/replacements/" in path and path.endswith("/publish"):
            self.calls.append((method, path, body))
            if self.fail_commit:
                raise deendub.PublishError("temporary commit failure", 503)
            assert body["upload_token"] == "private-resume-token"
            assert body["thumb_key"] == "replacement/" + self.pending["id"] + ".jpg"
            self.live_sha = self.pending["sha256"]
            self.title, self.description = self.pending["title"], self.pending["description"]
            self.pending = None
            if self.lose_commit_response:
                self.lose_commit_response = False
                raise deendub.PublishError("lost response", 503)
            return {"dub": {"id": "dub-1", "status": "done"}}
        result = super().call(method, path, body, data, headers)
        if path == "/api/admin/dubs/dub-1/publish":
            self.live_sha = self.incoming["sha256"]
        return result


class SubmissionRemote(FakeRemote):
    def __init__(self):
        super().__init__()
        self.submitted = False
        self.decision = "review"

    def call(self, method, path, body=None, data=None, headers=None):
        if path == "/api/studio/me":
            return {"user": {"id": "contributor", "email": "user@example.com"}, "scope": "submit-for-review"}
        if path == "/api/studio/dubs/dub-1" and method == "GET":
            return {"id": "dub-1", "status": self.decision}
        if path.endswith("/publish"):
            self.calls.append((method, path, body))
            self.submitted = True
            return {"id": "dub-1", "status": "review", "submitted_at": "2026-10-31 10:00:00"}
        result = super().call(method, path, body, data, headers)
        if path == "/api/admin/imports" and self.submitted:
            result["dub"].update(status=self.decision, submitted_at="2026-10-31 10:00:00", community_submission=True)
        return result


class PublisherTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.workspace = self.root / "workspace"
        self.job = self.workspace / "test-job"
        self.output = self.job / "output" / "dubbed.mp4"
        self.output.parent.mkdir(parents=True)
        self.output.write_bytes(b"a" * (1024 * 1024 + 5))
        self.source = self.job / "source.mp4"
        self.source.write_bytes(b"original" * 150000)
        self.subtitle = self.output.parent / "subs_en.srt"
        self.subtitle.write_text("1\n00:00:00,000 --> 00:00:01,000\nA faithful translation.\n", encoding="utf-8")
        self.job_data = {"outputs": ["output/dubbed.mp4", "output/subs_en.srt"], "direction": "ar-en",
                         "source": "source.mp4"}
        self.body = {"path": "output/dubbed.mp4", "title": "A useful title", "description": "The description."}
        self.remote = FakeRemote()
        self.publisher = deendub.Publisher(self.root, self.workspace, self.remote)
        self.env = patch.dict(os.environ, {"DEENDUB_ADMIN_TOKEN": "private-admin-token"})
        self.env.start()
        self.probe = patch.object(deendub, "probe_video", return_value=10)
        self.probe.start()
        self.ffmpeg = patch.object(deendub.subprocess, "run", side_effect=self.thumbnail)
        self.ffmpeg_mock = self.ffmpeg.start()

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

    def add_french(self):
        folder = self.job / "output" / "fr"
        folder.mkdir()
        (folder / "dubbed_burned.mp4").write_bytes(b"french mp4")
        (folder / "subs_fr.srt").write_text("1\n00:00:00,000 --> 00:00:01,000\nUne traduction fidèle.\n", encoding="utf-8")
        self.job_data["tracks"] = {"ar-fr": {
            "outputs": ["output/fr/dubbed_burned.mp4", "output/fr/subs_fr.srt"],
            "share": {"title": "Titre français", "description": "Description française"}, "stage": "done"}}

    def test_submission_connection_is_verified_persisted_privately_and_never_returned(self):
        token = "dd_studio_" + "a" * 64
        self.publisher.remote_factory = SubmissionRemote()
        result = self.publisher.connect(token)
        self.assertEqual(result["mode"], "submission")
        self.assertEqual(result["account"], "user@example.com")
        self.assertNotIn(token, json.dumps(result))
        self.assertNotIn(token, json.dumps(self.publisher.status("test-job")))
        self.assertEqual(self.publisher._token(), token)
        restarted = deendub.Publisher(self.root, self.workspace)
        self.assertEqual(restarted._token(), token)
        with self.assertRaises(deendub.PublishError):
            self.publisher.connect("an-admin-key")

    def test_submission_waits_for_review_and_retry_does_not_reupload_locked_media(self):
        token = "dd_studio_" + "a" * 64
        remote = SubmissionRemote()
        self.publisher.remote_factory = remote
        self.publisher.connect(token)
        result = self.run_publish()
        self.assertEqual(result["state"], "submitted")
        self.assertFalse(remote.published)
        self.assertTrue(remote.source_done and remote.video_done and remote.thumb_done)
        uploads = dict(remote.uploads)
        count = len(remote.calls)
        result = self.run_publish()
        self.assertEqual(result["state"], "submitted")
        self.assertEqual(remote.uploads, uploads)
        self.assertFalse(any(path.endswith(("/publish", "/details", "/source")) for _, path, _ in remote.calls[count:]))
        remote.decision = "done"
        state = self.publisher._read("test-job")
        self.publisher._save("test-job", state, checked_at=0)
        self.assertEqual(self.publisher.status("test-job")["state"], "published")

    def test_submission_rejection_is_reported_without_becoming_public(self):
        remote = SubmissionRemote()
        self.publisher.remote_factory = remote
        self.publisher.connect("dd_studio_" + "b" * 64)
        self.assertEqual(self.run_publish()["state"], "submitted")
        remote.decision = "rejected"
        self.publisher._save("test-job", self.publisher._read("test-job"), checked_at=0)
        self.assertEqual(self.publisher.status("test-job")["state"], "rejected")
        self.assertFalse(remote.published)

    def test_submission_bearer_uses_only_submission_routes(self):
        class Response:
            status_code = 200
            def json(self): return {}
            def close(self): pass
        class Session:
            def __init__(self): self.urls = []
            def request(self, method, url, **kwargs): self.urls.append(url); return Response()
        session = Session()
        remote = deendub.Remote("dd_studio_" + "c" * 64, session)
        for path in ("/api/admin/imports", "/api/admin/imports/id/source", "/api/dubs/id/upload", "/api/admin/dubs/id/publish"):
            remote.call("POST", path, {})
        self.assertTrue(all(url.startswith("https://deendub.com/api/studio/") for url in session.urls))

    def test_batch_publishes_distinct_tracks_with_shared_raw_identity_without_switching_job(self):
        self.add_french()
        before = json.dumps(self.job_data, ensure_ascii=False)
        self.body["languages"] = ["ar-en", "ar-fr"]
        status = self.run_publish()
        self.assertEqual(status["state"], "published")
        self.assertEqual(len(status["languages"]), 2)
        payloads = [b for _, p, b in self.remote.calls if p == "/api/admin/imports"]
        self.assertEqual([p["target_lang"] for p in payloads], ["en", "fr"])
        self.assertEqual(payloads[1]["title"], "Titre français")
        self.assertIn("Une traduction", payloads[1]["subtitles_vtt"])
        self.assertNotEqual(payloads[0]["sha256"], payloads[1]["sha256"])
        self.assertEqual([p["external_id"] for p in payloads], ["local:test-job:ar-en", "local:test-job:ar-fr"])
        self.assertEqual(payloads[0]["original_sha256"], deendub.file_sha256(self.source))
        self.assertEqual(payloads[0]["original_sha256"], payloads[1]["original_sha256"])
        self.assertEqual(json.dumps(self.job_data, ensure_ascii=False), before)
        self.assertNotIn("private-", json.dumps(status))

    def test_batch_retry_preserves_successes_and_private_upload_checkpoints(self):
        self.add_french()
        self.body["languages"] = ["ar-en", "ar-fr"]
        en_remote, fr_remote = FakeRemote(), FakeRemote()
        fr_remote.fail_part = 1
        count = iter([en_remote, fr_remote, en_remote, fr_remote])
        self.publisher.remote_factory = lambda token: next(count)
        first = self.run_publish()
        self.assertEqual(first["state"], "error")
        self.assertEqual([x["state"] for x in first["languages"]], ["published", "error"])
        uploads = dict(en_remote.uploads)
        fr_remote.fail_part = None
        self.publisher = deendub.Publisher(self.root, self.workspace, lambda token: next(count))
        self.assertEqual(self.run_publish()["state"], "published")
        self.assertEqual(en_remote.uploads, uploads)

    def test_batch_rejects_unfinished_or_unknown_languages_before_network(self):
        self.job_data["tracks"] = {"ar-ur": {"outputs": [], "stage": "review"}}
        for values in (["ar-ur"], ["ar-es"], ["ar-en", "ar-en"], "ar-en"):
            with self.assertRaises(deendub.PublishError):
                self.publisher.start("test-job", self.job, self.job_data, {**self.body, "languages": values})
        self.assertFalse(self.remote.calls)

    def test_language_readiness_and_snapshot_do_not_inherit_another_tracks_metadata(self):
        self.add_french()
        self.job_data.update(flex_plan=[{"a": 0}], share={"title": "English"}, active_run=6)
        snapshot = deendub.language_snapshots(self.job_data)["ar-fr"]
        self.assertNotIn("flex_plan", snapshot)
        self.assertNotIn("active_run", snapshot)
        items = deendub.publish_languages(self.job, self.job_data, self.workspace)
        self.assertEqual([x["language"] for x in items], ["en", "fr"])
        self.assertTrue(all(x["ready"] for x in items))
        self.assertEqual(items[1]["path"], "output/fr/dubbed_burned.mp4")

    def test_every_new_target_is_sent_without_falling_back_to_english(self):
        for code in ("fr", "es", "ur", "pt"):
            with self.subTest(code=code):
                self.remote.calls.clear()
                self.job_data["direction"] = "ar-" + code
                self.assertEqual(self.run_publish()["state"], "published")
                payload = next(b for _, p, b in self.remote.calls if p == "/api/admin/imports")
                self.assertEqual(payload["target_lang"], code)

    def test_publish_snapshots_metadata_uploads_media_and_no_generation(self):
        status = self.run_publish()
        self.assertEqual(status["state"], "published")
        self.assertEqual(status["url"], "https://deendub.com/#/watch?v=dub-1&lang=en")
        self.assertEqual(self.remote.uploads, {1: 1, 2: 1})
        self.assertEqual(self.remote.source_uploads, {1: 1, 2: 1})
        self.assertEqual(self.remote.source_details["sha256"], deendub.file_sha256(self.source))
        self.assertEqual(self.remote.source_details["duration_s"], 10)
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
        self.assertEqual([p for _, p, _ in self.remote.calls],
                         ["/api/admin/imports", "/api/admin/imports/dub-1/source"])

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

    def use_replacements(self):
        self.remote = ReplacementRemote()
        self.publisher.remote_factory = self.remote

    def test_rerender_replaces_same_public_id_with_stable_project_language_identity(self):
        self.use_replacements()
        first = self.run_publish()
        first_payload = self.remote.calls[0][2]
        source_uploads = dict(self.remote.source_uploads)
        self.output.write_bytes(b"new rendered video")
        self.remote.calls.clear()
        second = self.run_publish()
        self.assertEqual(second["state"], "published")
        self.assertEqual((second["dub_id"], second["url"]), (first["dub_id"], first["url"]))
        payload = self.remote.calls[0][2]
        self.assertEqual(payload["external_id"], first_payload["external_id"])
        self.assertEqual(payload["external_id"], "local:test-job:ar-en")
        self.assertNotEqual(payload["sha256"], first_payload["sha256"])
        self.assertEqual(payload["original_sha256"], first_payload["original_sha256"])
        self.assertEqual(payload["source_duration_s"], 10)
        self.assertEqual(self.remote.source_uploads, source_uploads)
        self.assertEqual(self.remote.live_sha, deendub.file_sha256(self.output))
        paths = [p for _, p, _ in self.remote.calls]
        self.assertTrue(any("/replacements/" in p and p.endswith("/publish") for p in paths))
        self.assertNotIn("/api/admin/dubs/dub-1/publish", paths)
        self.assertNotIn("/api/admin/dubs/dub-1/details", paths)
        self.assertNotIn("/api/admin/imports/dub-1/source", paths)
        state = self.publisher._read("test-job")
        self.assertIsNone(state["replacement_id"])
        self.assertIsNone(state["replacement_thumb_key"])

    def test_failed_replacement_retains_live_video_and_resumes_same_revision_after_restart(self):
        self.use_replacements()
        self.run_publish()
        original_sha = self.remote.live_sha
        self.output.write_bytes(b"b" * (1024 * 1024 + 5))
        self.remote.fail_part = 2
        self.assertEqual(self.run_publish()["state"], "error")
        self.assertEqual(self.remote.live_sha, original_sha)
        pending_id = self.publisher._read("test-job")["replacement_id"]
        self.remote.calls.clear()
        self.remote.fail_part = None
        self.publisher = deendub.Publisher(self.root, self.workspace, self.remote)
        self.assertEqual(self.run_publish()["state"], "published")
        self.assertEqual(self.remote.calls[0][2]["replacement_id"], pending_id)
        self.assertEqual(self.remote.uploads, {1: 2, 2: 2})
        self.assertEqual(self.remote.live_sha, deendub.file_sha256(self.output))
        self.assertNotIn("private-", json.dumps(self.publisher.status("test-job")))

    def test_new_output_does_not_reuse_pending_replacement_id_or_thumbnail(self):
        self.use_replacements()
        self.run_publish()
        self.output.write_bytes(b"first replacement")
        self.remote.fail_commit = True
        self.assertEqual(self.run_publish()["state"], "error")
        previous = self.publisher._read("test-job")["replacement_id"]
        self.output.write_bytes(b"different replacement")
        self.remote.calls.clear()
        self.remote.fail_commit = False
        self.assertEqual(self.run_publish()["state"], "published")
        self.assertNotIn("replacement_id", self.remote.calls[0][2])
        self.assertFalse(any(previous in p for _, p, _ in self.remote.calls))
        self.assertEqual(self.remote.thumbnail_uploads, 2)

    def test_commit_retry_reuses_staged_thumbnail_and_survives_validation_failure(self):
        self.use_replacements()
        self.run_publish()
        old_sha = self.remote.live_sha
        self.output.write_bytes(b"new output")
        self.remote.fail_commit = True
        self.assertEqual(self.run_publish()["state"], "error")
        self.assertEqual(self.remote.live_sha, old_sha)
        replacement_id = self.publisher._read("test-job")["replacement_id"]
        with patch.object(self.publisher, "_original_snapshot", side_effect=deendub.PublishError("source unavailable")):
            self.assertEqual(self.run_publish()["state"], "error")
        self.remote.calls.clear()
        self.remote.fail_commit = False
        self.publisher = deendub.Publisher(self.root, self.workspace, self.remote)
        self.assertEqual(self.run_publish()["state"], "published")
        self.assertEqual(self.remote.calls[0][2]["replacement_id"], replacement_id)
        self.assertEqual(self.remote.thumbnail_uploads, 1)
        self.assertEqual(self.remote.live_sha, deendub.file_sha256(self.output))

    def test_editing_replacement_metadata_starts_a_new_revision_without_stale_checkpoints(self):
        self.use_replacements()
        self.run_publish()
        self.output.write_bytes(b"new output")
        self.remote.fail_commit = True
        self.assertEqual(self.run_publish()["state"], "error")
        self.assertTrue(self.publisher._read("test-job")["replacement_id"])
        self.body.update(title="Corrected title", description="Corrected description")
        self.remote.calls.clear()
        self.remote.fail_commit = False
        self.assertEqual(self.run_publish()["state"], "published")
        payload = self.remote.calls[0][2]
        self.assertNotIn("replacement_id", payload)
        self.assertFalse(any(p.endswith("/upload/status") for _, p, _ in self.remote.calls))
        self.assertEqual(self.remote.thumbnail_uploads, 2)
        self.assertEqual(self.remote.title, "Corrected title")
        self.assertEqual(self.remote.description, "Corrected description")

    def test_successful_commit_with_lost_response_reuses_finished_publication_on_retry(self):
        self.use_replacements()
        self.run_publish()
        self.output.write_bytes(b"new output")
        self.remote.lose_commit_response = True
        self.assertEqual(self.run_publish()["state"], "error")
        self.assertEqual(self.remote.live_sha, deendub.file_sha256(self.output))
        self.remote.calls.clear()
        self.assertEqual(self.run_publish()["state"], "published")
        self.assertFalse(any("/replacements/" in p for _, p, _ in self.remote.calls))
        self.assertIsNone(self.publisher._read("test-job")["replacement_id"])

    def test_missing_original_is_backfilled_without_publishing_new_timing_early(self):
        self.use_replacements()
        self.run_publish()
        self.remote.source_done = False
        self.output.write_bytes(b"new output")
        self.job_data["flex_plan"] = [{"a": 0, "b": 10, "f": 1, "hold": 0}]
        self.remote.calls.clear()
        self.remote.fail_commit = True
        self.assertEqual(self.run_publish()["state"], "error")
        payload = self.remote.calls[0][2]
        self.assertEqual(payload["time_map"], self.job_data["flex_plan"])
        self.assertNotIn("time_map", self.remote.source_details)
        self.assertTrue(self.remote.source_done)

    def test_duplicate_saves_edited_title_and_description_without_reupload(self):
        self.run_publish()
        self.body["title"] = "Edited title"
        self.body["description"] = "Edited description."
        self.remote.calls.clear()
        self.assertEqual(self.run_publish()["state"], "published")
        self.assertEqual(self.remote.title, self.body["title"])
        self.assertEqual([p for _, p, _ in self.remote.calls],
                         ["/api/admin/imports", "/api/admin/imports/dub-1/source", "/api/admin/dubs/dub-1/details"])

    def test_reverse_direction_uses_translated_logical_en_track(self):
        self.job_data["direction"] = "en-ar"
        self.subtitle.write_text("1\n00:00:00,000 --> 00:00:01,000\nالترجمة\n", encoding="utf-8")
        (self.output.parent / "subs_ar.srt").write_text("1\n00:00:00,000 --> 00:00:01,000\nOriginal English\n", encoding="utf-8")
        self.job_data["outputs"].append("output/subs_ar.srt")
        self.run_publish()
        payload = self.remote.calls[0][2]
        self.assertEqual(payload["target_lang"], "ar")
        self.assertEqual(payload["source_lang"], "en")
        self.assertIn("الترجمة", payload["subtitles_vtt"])
        self.assertNotIn("Original English", payload["subtitles_vtt"])

    def test_new_reverse_and_archived_exports_use_named_arabic_subtitles(self):
        for directory, naming in (("output/ar", None), ("runs/8/output", "language")):
            folder = self.job / directory
            folder.mkdir(parents=True)
            (folder / "subs_ar.srt").write_text("Arabic target", encoding="utf-8")
            (folder / "subs_en.srt").write_text("English source", encoding="utf-8")
            outputs = [directory + "/subs_ar.srt", directory + "/subs_en.srt"]
            self.assertIn("Arabic target", deendub.subtitles_for(self.job, outputs, "ar", self.workspace, naming))

    def test_already_published_video_backfills_original_without_uploading_dub_again(self):
        self.remote.published = self.remote.video_done = self.remote.thumb_done = True
        status = self.run_publish()
        self.assertEqual(status["state"], "published")
        self.assertTrue(self.remote.source_done)
        self.assertEqual(self.remote.uploads, {})
        self.assertEqual(self.remote.source_uploads, {1: 1, 2: 1})

    def test_original_upload_resumes_after_restart(self):
        self.remote.source_fail_part = 2
        self.assertEqual(self.run_publish()["state"], "error")
        self.assertFalse(self.remote.published)
        self.publisher = deendub.Publisher(self.root, self.workspace, self.remote)
        self.remote.source_fail_part = None
        self.assertEqual(self.run_publish()["state"], "published")
        self.assertEqual(self.remote.source_uploads, {1: 1, 2: 1})

    def test_expired_original_session_is_reset_for_retry(self):
        self.remote.source_fail_part = 2
        self.run_publish()
        self.remote.source_fail_part = None
        self.remote.source_expired = True
        self.assertEqual(self.run_publish()["state"], "error")
        self.assertNotIn("source_upload", self.publisher._read("test-job"))
        self.remote.source_expired = False
        self.assertEqual(self.run_publish()["state"], "published")
        self.assertEqual(self.remote.source_uploads, {1: 2, 2: 1})

    def test_missing_original_is_an_error_not_false_published(self):
        self.source.unlink()
        self.assertEqual(self.run_publish()["state"], "error")
        self.assertIn("original", self.publisher.status("test-job")["error"])
        self.assertEqual(self.remote.calls, [])

    def test_source_path_cannot_escape_job_directory(self):
        for selected in ["../../outside.mp4", str(self.root / "outside.mp4"), None]:
            with self.assertRaises(deendub.PublishError):
                deendub.checked_source(self.job, selected, self.workspace)

    def test_compatible_original_is_copied_exactly_without_conversion(self):
        state = {}
        self.publisher._save("test-job", state)
        self.ffmpeg_mock.reset_mock()
        ready, raw, sha, duration = self.publisher._original_snapshot("test-job", self.job, self.job_data, state)
        self.assertEqual(ready, raw)
        self.assertEqual(ready.read_bytes(), self.source.read_bytes())
        self.assertEqual(sha, deendub.file_sha256(self.source))
        self.ffmpeg_mock.assert_not_called()

    def test_incompatible_original_uses_local_portable_encode_and_hashes_encoded_bytes(self):
        state = {}
        self.publisher._save("test-job", state)
        self.probe.stop()
        with patch.object(deendub, "probe_video", side_effect=[deendub.UnsupportedVideo("VP9"), 9.8]):
            ready, raw, sha, duration = self.publisher._original_snapshot("test-job", self.job, self.job_data, state)
        self.probe.start()
        self.assertNotEqual(ready, raw)
        self.assertEqual(sha, deendub.file_sha256(ready))
        self.assertEqual(duration, 9.8)
        command = self.ffmpeg_mock.call_args.args[0]
        self.assertIn("libx264", command)
        self.assertIn("aac", command)
        self.assertIn("+faststart", command)
        self.assertNotIn("dub_track.wav", " ".join(command))

    def test_matching_map_is_bound_to_source_upload(self):
        self.job_data["flex_plan"] = [{"a": 0, "b": 10, "f": 1, "hold": 0}]
        self.assertEqual(self.run_publish()["state"], "published")
        self.assertEqual(self.remote.source_details["time_map"], self.job_data["flex_plan"])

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
        # The owner's own devices over Tailscale
        deendub.require_local_request("100.85.236.29:7860", "http://100.85.236.29:7860", "100.101.2.3")
        for host, origin, client in [
            ("attacker.example:7860", "http://attacker.example:7860", "127.0.0.1"),
            ("127.0.0.1:7860", "https://attacker.example", "127.0.0.1"),
            ("127.0.0.1:7860", "null", "127.0.0.1"),
            ("127.0.0.1:7860", "http://127.0.0.1:9999", "127.0.0.1"),
            ("127.0.0.1:7860", None, "192.168.1.100"),
            ("localhost:7860@evil.example", None, "127.0.0.1"),
            ("100.85.236.29:7860", None, "192.168.1.100"),
            ("192.168.1.10:7860", None, "100.101.2.3"),
            ("127.0.0.1:7860", None, "100.101.2.3"),
            ("100.85.236.29:7860", "http://attacker.example", "100.101.2.3"),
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
                  "activate_run", "delete_run", "save_share_text"}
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
                           ("activate_run", ("job", 1)), ("delete_run", ("job", 1)),
                           ("save_share_text", ("job", {"direction": "ar-en", "title": "title", "description": "desc"}))]:
            with self.subTest(name=name), self.assertRaises(HttpError) as caught:
                context[name](*args)
            self.assertEqual(caught.exception.status_code, 409)

    def test_metadata_save_rejects_a_stale_language_without_overwriting_the_open_track(self):
        from types import SimpleNamespace
        source = (Path(__file__).resolve().parents[1] / "server.py").read_text(encoding="utf-8")
        fn = next(n for n in ast.parse(source).body if isinstance(n, ast.FunctionDef) and n.name == "save_share_text")
        fn.decorator_list = []
        class HttpError(Exception):
            def __init__(self, status, detail):
                self.status_code = status
        saved = []
        job = SimpleNamespace(data={"direction": "ar-fr", "share": {"title": "French title"}}, save=lambda: saved.append(True))
        context = {"HTTPException": HttpError, "Body": lambda *a: None, "get_job": lambda _: job,
                   "pipeline": SimpleNamespace(direction=lambda j: j.data["direction"]), "tasks": {}}
        exec(compile(ast.Module(body=[fn], type_ignores=[]), "server.py", "exec"), context)
        with self.assertRaises(HttpError) as caught:
            context["save_share_text"]("job", {"direction": "ar-en", "title": "Wrong", "description": "Wrong"})
        self.assertEqual(caught.exception.status_code, 409)
        self.assertEqual(job.data["share"]["title"], "French title")
        self.assertFalse(saved)
        out = context["save_share_text"]("job", {"direction": "ar-fr", "title": " Correct ", "description": " Description "})
        self.assertEqual(out, {"title": "Correct", "description": "Description"})
        self.assertEqual(saved, [True])


class TimingMetadataTests(unittest.TestCase):
    def test_map_validation_rejects_wrong_timeline_gaps_and_nonfinite_values(self):
        valid = [{"a": 0, "b": 2, "f": 1.5, "hold": .5},
                 {"a": 2, "b": 10, "f": 1, "hold": 0}]
        self.assertEqual(deendub.validated_time_map(valid, 10, 11.5), valid)
        self.assertIsNone(deendub.validated_time_map(valid, 9, 11.5))
        self.assertIsNone(deendub.validated_time_map(valid, 10, 20))
        self.assertIsNone(deendub.validated_time_map([{"a": 1, "b": 10, "f": 1, "hold": 0}], 10, 9))
        self.assertIsNone(deendub.validated_time_map([{"a": 0, "b": 10, "f": float("nan"), "hold": 0}], 10, 10))

    def test_historical_run_never_inherits_mutable_current_plan(self):
        current = [{"a": 0, "b": 10, "f": 2, "hold": 0}]
        saved = [{"a": 0, "b": 10, "f": 1, "hold": 0}]
        data = {"direction": "ar-en", "flex_plan": current,
                "runs": [{"id": 1, "outputs": ["runs/1/output/a.mp4"]},
                         {"id": 2, "outputs": ["runs/2/output/a.mp4"], "flex_plan": saved, "direction": "en-ar"}]}
        self.assertIsNone(deendub.output_context(".", data, "runs/1/output/a.mp4", "abc")["flex_plan"])
        self.assertEqual(deendub.output_context(".", data, "runs/2/output/a.mp4", "abc"),
                         {"direction": "en-ar", "flex_plan": saved})

    def test_current_legacy_map_requires_active_latest_snapshot_hash(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            archive = root / "runs/2/output/a.mp4"
            archive.parent.mkdir(parents=True)
            archive.write_bytes(b"same")
            plan = [{"a": 0, "b": 10, "f": 1, "hold": 0}]
            data = {"direction": "ar-en", "flex_plan": plan, "active_run": 2,
                    "runs": [{"id": 2, "status": "done", "outputs": ["runs/2/output/a.mp4"]}]}
            self.assertEqual(deendub.output_context(root, data, "output/a.mp4",
                             deendub.file_sha256(archive))["flex_plan"], plan)
            self.assertIsNone(deendub.output_context(root, data, "output/a.mp4", "wrong")["flex_plan"])
            data["runs"].append({"id": 3, "status": "error", "kind": "render", "outputs": []})
            self.assertIsNone(deendub.output_context(root, data, "output/a.mp4",
                              deendub.file_sha256(archive))["flex_plan"])
            data["runs"][0]["flex_plan"] = plan
            self.assertEqual(deendub.output_context(root, data, "output/a.mp4",
                             deendub.file_sha256(archive))["flex_plan"], plan)
            data["active_run"] = 1
            self.assertIsNone(deendub.output_context(root, data, "output/a.mp4",
                              deendub.file_sha256(archive))["flex_plan"])

    def test_run_snapshot_and_activation_preserve_map_direction_and_duration(self):
        from dubber import runs
        with tempfile.TemporaryDirectory() as temporary:
            class Job:
                dir = Path(temporary)
                units = [{"en": "test"}]
                data = {"outputs": [], "direction": "en-ar", "duration": 10,
                        "flex_plan": [{"a": 0, "b": 10, "f": 2, "hold": 0}]}
                def save(self):
                    pass
            job = Job()
            record = {"id": 1, "outputs": [], "config": {}, "status": "done"}
            job.data["runs"] = [record]
            runs.snapshot(job, record)
            job.data.update(direction="ar-en", duration=20, flex_plan=[{"wrong": True}])
            runs.activate(job, 1)
            self.assertEqual(job.data["direction"], "en-ar")
            self.assertEqual(job.data["duration"], 10)
            self.assertEqual(job.data["flex_plan"], [{"a": 0, "b": 10, "f": 2, "hold": 0}])
            del record["flex_plan"]
            runs.activate(job, 1)
            self.assertNotIn("flex_plan", job.data)


if __name__ == "__main__":
    unittest.main()
