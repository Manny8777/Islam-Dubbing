"""Publish finished local outputs to DeenDub. No generation/provider API calls.

Credentials and resumable upload checkpoints live outside the public workspace.
The web API only receives a deliberately small, credential-free status object.
"""
import copy
import hashlib
import ipaddress
import json
import math
import os
from pathlib import Path
import re
import subprocess
import threading
import time
from urllib.parse import urlsplit
import uuid

import requests
from .languages import DIRECTIONS, LANGUAGES, direction_codes
from .tracks import TRACK_KEYS

BASE = "https://deendub.com"
MAX_VIDEO = 300 * 1024 * 1024
MAX_SOURCE = 1024 * 1024 * 1024
ACTIVE = {"queued", "validating", "uploading", "publishing"}
SUBMISSION_PREFIX = "dd_studio_"


class PublishError(Exception):
    def __init__(self, message, status=400):
        super().__init__(message)
        self.status = status


class UnsupportedVideo(PublishError):
    """Valid media that needs a portable MP4 encode before browser playback."""


TAILNET = ipaddress.ip_network("100.64.0.0/10")     # Tailscale: only the owner's own devices get these addresses


def _tailnet(addr):
    try:
        return ipaddress.ip_address(addr) in TAILNET
    except (ValueError, TypeError):
        return False


def require_local_request(host, origin, client_host):
    """Only the studio itself may invoke the credentialed publishing API: opened on this computer, or from one of the
    owner's own devices over Tailscale (the studio at its 100.x address, asked by a 100.x device)."""
    try:
        host_url = urlsplit("http://" + (host or ""))
        local = host_url.hostname in {"localhost", "127.0.0.1", "::1"} and client_host in {"127.0.0.1", "::1"}
        tailnet = _tailnet(host_url.hostname) and _tailnet(client_host)
        if (not (local or tailnet)
                or host_url.username or host_url.password or host_url.path
                or host_url.query or host_url.fragment):
            raise ValueError()
        host_port = host_url.port or 80
        if origin is not None:
            origin_url = urlsplit(origin)
            if (origin_url.scheme != "http" or origin_url.netloc != host_url.netloc
                    or origin_url.path or origin_url.query or origin_url.fragment
                    or (origin_url.port or 80) != host_port):
                raise ValueError()
    except (ValueError, TypeError):
        raise PublishError("Open the studio on this computer (or over Tailscale) to publish to DeenDub.", 403)


def checked_output(job_dir, outputs, selected, workspace):
    if not isinstance(selected, str) or selected not in outputs:
        raise PublishError("Choose one of this video's finished MP4 outputs.")
    root, directory = Path(workspace).resolve(), Path(job_dir).resolve()
    file = (directory / selected).resolve()
    if root not in directory.parents or directory not in file.parents:
        raise PublishError("The output file is outside this video's folder.")
    if not file.is_file() or file.suffix.lower() != ".mp4":
        raise PublishError("The selected output must be an existing MP4 video.")
    if not 0 < file.stat().st_size <= MAX_VIDEO:
        raise PublishError("Finished videos must be no larger than 300 MB.")
    return file


def checked_source(job_dir, selected, workspace):
    if not isinstance(selected, str) or not selected.strip():
        raise PublishError("The original source video is missing. Restore it before publishing both languages.")
    root, directory = Path(workspace).resolve(), Path(job_dir).resolve()
    file = (directory / selected).resolve()
    if root not in directory.parents or directory not in file.parents:
        raise PublishError("The original source video is outside this video's folder.")
    if not file.is_file() or not 0 < file.stat().st_size <= MAX_SOURCE:
        raise PublishError("The original source video must exist and be no larger than 1 GB.")
    return file


def file_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as file:
        while chunk := file.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def output_context(job_dir, job_data, selected, output_hash):
    """Only use a timing map that belongs to the selected finished video."""
    records = job_data.get("runs") or []
    relative = selected.replace("\\", "/")
    archived = next((r for r in records if relative in r.get("outputs", [])), None)
    if archived:
        return {"direction": archived.get("direction", job_data.get("direction", "ar-en")),
                "flex_plan": archived.get("flex_plan"),
                **({"subtitle_naming": archived["subtitle_naming"]} if archived.get("subtitle_naming") else {})}
    context = {"direction": job_data.get("direction", "ar-en"), "flex_plan": None}
    if not relative.startswith("output/"):
        return context
    if not records:
        context["flex_plan"] = job_data.get("flex_plan")
        return context
    records = [r for r in records if r.get("direction", context["direction"]) == context["direction"]]
    completed = [r for r in records if r.get("status") == "done" and r.get("outputs")]
    if not completed:
        return context
    latest = max(completed, key=lambda r: int(r["id"]))
    if latest["id"] != job_data.get("active_run"):
        return context
    matching = next((p for p in latest.get("outputs", []) if Path(p).name == Path(selected).name), None)
    if not matching:
        return context
    base = Path(job_dir).resolve()
    archive = (base / matching).resolve()
    if base not in archive.parents or not archive.is_file() or file_sha256(archive) != output_hash:
        return context
    if "flex_plan" not in latest and any(int(r["id"]) > int(latest["id"]) for r in records):
        # An unsuccessful newer attempt may have overwritten the mutable working map.
        # Its older MP4 can still match perfectly, so the media hash alone is insufficient.
        return context
    return {"direction": latest.get("direction", context["direction"]),
            "flex_plan": latest.get("flex_plan", job_data.get("flex_plan"))}


def validated_time_map(plan, source_duration, final_duration):
    if not isinstance(plan, list) or not 1 <= len(plan) <= 1000:
        return None
    result, end, mapped = [], 0.0, 0.0
    for part in plan:
        if not isinstance(part, dict):
            return None
        try:
            a, b, factor, hold = (float(part[k]) for k in ("a", "b", "f", "hold"))
        except (ValueError, TypeError, KeyError):
            return None
        if (not all(math.isfinite(n) for n in (a, b, factor, hold))
                or a < 0 or b <= a or factor <= 0 or hold < 0 or abs(a - end) > .05):
            return None
        result.append({"a": a, "b": b, "f": factor, "hold": hold})
        end, mapped = b, mapped + (b - a) * factor + hold
    if abs(end - source_duration) > .05 or abs(mapped - final_duration) > 1:
        return None
    return result


def metadata(body):
    title, description = body.get("title"), body.get("description", "")
    if not isinstance(title, str) or not title.strip() or len(title.strip()) > 140:
        raise PublishError("Enter a video title of up to 140 characters.")
    if not isinstance(description, str) or len(description.strip()) > 10000:
        raise PublishError("The description must be no longer than 10,000 characters.")
    return {"path": body.get("path"), "title": title.strip(), "description": description.strip()}


def language_snapshots(job_data):
    """Read each track without changing the user's open language or project."""
    current = job_data.get("direction") or "ar-en"
    if current not in DIRECTIONS:
        raise PublishError("This video's language is not supported.")
    result = {current: copy.deepcopy(job_data)}
    for direction, track in (job_data.get("tracks") or {}).items():
        if direction == current or direction not in DIRECTIONS or direction.split("-")[0] != current.split("-")[0]:
            continue
        snapshot = copy.deepcopy(job_data)
        for key in TRACK_KEYS:
            snapshot.pop(key, None)
            if key in track:
                snapshot[key] = copy.deepcopy(track[key])
        snapshot["direction"] = direction
        result[direction] = snapshot
    return result


def publish_languages(job_dir, job_data, workspace):
    result = []
    for direction, data in language_snapshots(job_data).items():
        language = direction_codes(direction)[1]
        outputs = data.get("outputs") or []
        videos = sorted((p for p in outputs if isinstance(p, str) and p.lower().endswith(".mp4")),
                        key=lambda p: ("burned" not in p, p))
        path = None
        for candidate in videos:
            try:
                checked_output(job_dir, outputs, candidate, workspace)
                path = candidate
                break
            except PublishError:
                continue
        share = data.get("share") or {}
        result.append({"direction": direction, "language": language, "label": LANGUAGES[language]["name"],
                       "ready": bool(path), "path": path,
                       "title": str(share.get("title") or job_data.get("original_name") or "Untitled video")[:140],
                       "description": str(share.get("description") or "")[:10000]})
    return result


def probe_video(path):
    try:
        result = subprocess.run(
            ["ffprobe", "-v", "error", "-show_entries",
             "format=duration,format_name:stream=codec_type,codec_name,pix_fmt", "-of", "json", str(path)],
            capture_output=True, check=True, timeout=45)
        data = json.loads(result.stdout)
        duration = float(data.get("format", {}).get("duration", 0))
        streams = data.get("streams", [])
        video = next((s for s in streams if s.get("codec_type") == "video"), {})
        audio = next((s for s in streams if s.get("codec_type") == "audio"), {})
        if not math.isfinite(duration) or not 0 < duration <= 86400:
            raise ValueError()
        if not video or not audio:
            raise ValueError()
        if ("mp4" not in data.get("format", {}).get("format_name", "").split(",")
                or video.get("codec_name") != "h264" or audio.get("codec_name") != "aac"):
            raise UnsupportedVideo("Export an MP4 with H.264 video and AAC audio for reliable phone playback.")
        if video.get("pix_fmt") not in {"yuv420p", "yuvj420p"}:
            raise UnsupportedVideo("Export the video using standard 8-bit H.264 for phone playback.")
        return duration
    except PublishError:
        raise
    except (OSError, subprocess.SubprocessError, ValueError, TypeError, StopIteration):
        raise PublishError("The finished video could not be checked. Confirm that FFmpeg is installed and the MP4 plays.")


def subtitles_for(job_dir, outputs, target_lang, workspace, naming=None):
    """Use the selected output's subtitle sibling, never a newer mutable transcript."""
    # The renderer keeps logical names: `en` is the translated track even for en-ar.
    language_named = naming == "language" or any(
        f"output/{target_lang}/" in str(p).replace("\\", "/") for p in outputs)
    # Old reverse-direction exports used subs_en for the Arabic translation and
    # subs_ar for the English source. Preserve that convention for old archives.
    target_name = "subs_en.srt" if target_lang == "ar" and not language_named else f"subs_{target_lang}.srt"
    names = [p for p in outputs if isinstance(p, str) and Path(p).name == target_name]
    if not names:          # renders made before per-language folders
        names = [p for p in outputs if isinstance(p, str) and Path(p).name == "subs_en.srt"]
    if not names:
        return None
    directory = Path(job_dir).resolve()
    if Path(workspace).resolve() not in directory.parents:
        raise PublishError("The video folder is outside the workspace.")
    file = (directory / names[0]).resolve()
    if directory not in file.parents or not file.is_file() or file.stat().st_size > 500 * 1024:
        raise PublishError("The subtitle file is missing or too large.")
    text = file.read_text(encoding="utf-8-sig").replace("\r\n", "\n")
    text = re.sub(r"(\d\d:\d\d:\d\d),(\d{3})", r"\1.\2", text)
    return "WEBVTT\n\n" + text.strip() + "\n"


def redact(message, token=""):
    message = str(message)
    if token:
        message = message.replace(token, "[redacted]")
    message = re.sub(r"https?://[^\s]+", "[remote request]", message)
    return message[:450]


class Remote:
    def __init__(self, token, session=None):
        self.token = token
        self.session = session or requests.Session()

    def call(self, method, path, body=None, data=None, headers=None):
        if self.token.startswith(SUBMISSION_PREFIX):
            path = path.replace("/api/admin/imports", "/api/studio/imports", 1).replace("/api/admin/dubs", "/api/studio/dubs", 1)
            if path.startswith("/api/dubs/"):
                path = path.replace("/api/dubs/", "/api/studio/dubs/", 1)
        if not path.startswith("/api/"):
            raise PublishError("The publishing service returned an invalid endpoint.", 502)
        auth_headers = {"Authorization": "Bearer " + self.token, "Origin": BASE,
                        "User-Agent": "DeenDub-Local-Publisher/1.0", **(headers or {})}
        return self._request(method, BASE + path, body, data, auth_headers, True)

    def upload_thumbnail(self, target, data):
        url = target.get("url", "")
        parsed = urlsplit(url)
        # A signed R2 upload is allowed, but never send the admin bearer to that host.
        if (parsed.scheme != "https" or parsed.username or parsed.password
                or parsed.port not in {None, 443}
                or not (parsed.hostname == "deendub.com"
                        or (parsed.hostname or "").endswith(".r2.cloudflarestorage.com"))):
            raise PublishError("The publishing service returned an invalid upload address.", 502)
        self._request("PUT", url, None, data, {"Content-Type": "image/jpeg", "Origin": BASE,
                      "User-Agent": "DeenDub-Local-Publisher/1.0"}, False)

    def _request(self, method, url, body, data, headers, expect_json):
        for attempt in range(3):
            try:
                response = self.session.request(method, url, json=body, data=data, headers=headers,
                                                timeout=(10, 120), allow_redirects=False)
            except requests.RequestException:
                if attempt < 2:
                    time.sleep(1 + attempt)
                    continue
                raise PublishError("Could not reach DeenDub. Click Retry to continue the saved upload.", 502)
            try:
                if response.status_code in {429, 500, 502, 503, 504} and attempt < 2:
                    time.sleep(1 + attempt)
                    continue
                if not 200 <= response.status_code < 300:
                    status = response.status_code
                    if status in {401, 403}:
                        text = "DeenDub publishing credentials were not accepted. Check the server's publishing configuration."
                    elif status == 410:
                        text = "The upload session expired. Click Retry to start a new upload."
                    else:
                        try:
                            detail = response.json()
                            detail = detail.get("error", detail.get("message", ""))
                            if isinstance(detail, dict):
                                detail = detail.get("message", "")
                        except (ValueError, AttributeError):
                            detail = ""
                        text = f"DeenDub returned {status}." + (" " + redact(detail, self.token) if detail else "")
                    raise PublishError(text, status)
                if not expect_json:
                    return None
                try:
                    return response.json()
                except ValueError:
                    raise PublishError("DeenDub returned an incomplete response. Click Retry to check its saved progress.", 502)
            finally:
                response.close()

    def close(self):
        self.session.close()


class Publisher:
    def __init__(self, root, workspace, remote_factory=Remote):
        self.root, self.workspace = Path(root), Path(workspace)
        self.storage = self.root / ".deendub-publish-state"
        self.remote_factory = remote_factory
        self.lock = threading.RLock()
        self.threads = {}

    def _config(self):
        try:
            value = json.loads((self.root / ".deendub-publish.json").read_text(encoding="utf-8-sig"))
            return value if isinstance(value, dict) else {}
        except (OSError, ValueError):
            return {}

    def _token(self):
        config = self._config()
        submission = os.environ.get("DEENDUB_SUBMISSION_TOKEN", "").strip() or str(config.get("submission_token") or "").strip()
        if submission:
            return submission
        token = os.environ.get("DEENDUB_ADMIN_TOKEN", "").strip()
        if not token:
            try:
                config = json.loads((self.root / ".deendub-publish.json").read_text(encoding="utf-8-sig"))
                token = str(config.get("admin_token") or "").strip()
            except (OSError, ValueError, AttributeError):
                pass
        if not token:
            raise PublishError("DeenDub publishing is not configured on this computer.", 503)
        return token

    def connection(self):
        try:
            token = self._token()
            return {"configured": True, "mode": "submission" if token.startswith(SUBMISSION_PREFIX) else "admin",
                    "account": self._config().get("submission_account") if token.startswith(SUBMISSION_PREFIX) else None}
        except PublishError:
            return {"configured": False, "mode": "submission", "account": None}

    def connect(self, token):
        if not isinstance(token, str) or not re.fullmatch(r"dd_studio_[a-f0-9]{64}", token.strip()):
            raise PublishError("Paste the connection key from your DeenDub account.")
        token = token.strip()
        remote = self.remote_factory(token)
        try:
            result = remote.call("GET", "/api/studio/me")
        finally:
            remote.close()
        if result.get("scope") != "submit-for-review" or not result.get("user", {}).get("id"):
            raise PublishError("DeenDub could not verify this connection. Create a new key in your account.", 401)
        with self.lock:
            if any(thread.is_alive() for thread in self.threads.values()):
                raise PublishError("Wait for the current upload before changing your DeenDub connection.", 409)
            config = self._config()
            config.update(submission_token=token, submission_account=result["user"].get("email") or result["user"].get("name"))
            temporary = self.root / (".deendub-publish." + uuid.uuid4().hex + ".tmp")
            try:
                temporary.write_text(json.dumps(config, ensure_ascii=False), encoding="utf-8")
                temporary.chmod(0o600)
                os.replace(temporary, self.root / ".deendub-publish.json")
            finally:
                temporary.unlink(missing_ok=True)
        return self.connection()

    def _directory(self, job_id):
        if not re.fullmatch(r"[A-Za-z0-9_-]+", job_id or ""):
            raise PublishError("Invalid video identifier.")
        directory = self.storage / job_id
        if self.root.resolve() not in directory.resolve().parents:
            raise PublishError("Invalid publishing storage.")
        return directory

    def _read(self, job_id):
        try:
            return json.loads((self._directory(job_id) / "state.json").read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return {"state": "idle", "progress": 0, "message": "Ready to publish"}

    def _save(self, job_id, record, **changes):
        with self.lock:
            record.update(changes, updated_at=time.time())
            directory = self._directory(job_id)
            directory.mkdir(parents=True, exist_ok=True)
            file = directory / ("state." + uuid.uuid4().hex + ".tmp")
            file.write_text(json.dumps(record, ensure_ascii=False), encoding="utf-8")
            file.chmod(0o600)
            os.replace(file, directory / "state.json")

    def status(self, job_id):
        with self.lock:
            state = self._read(job_id)
            self._refresh_submission(job_id, state)
            if state["state"] in ACTIVE and not self.threads.get(job_id, threading.Thread()).is_alive():
                state = {**state, "state": "error", "error": "Publishing was interrupted. Click Retry to continue.",
                         "message": "Upload saved for retry"}
            fields = ("state", "progress", "message", "error", "url", "dub_id", "path", "title",
                      "description", "updated_at")
            public = {key: state[key] for key in fields if key in state}
            try:                        # the shared app has no admin key: the page hides publishing
                public["configured"] = bool(self._token())
            except PublishError:
                public["configured"] = False
            if state.get("children"):
                public["languages"] = []
                for child in state["children"]:
                    record = self._read(child["key"])
                    item = {k: record[k] for k in fields if k in record}
                    item.update({k: child[k] for k in ("direction", "language", "label")})
                    if public["state"] == "error" and item.get("state") in ACTIVE:
                        item.update(state="error", error="Publishing was interrupted. Retry to continue.")
                    public["languages"].append(item)
                items = public["languages"]
                public["progress"] = sum(float(x.get("progress") or 0) for x in items) / len(items)
                running = next((x for x in items if x.get("state") in ACTIVE), None)
                if running and public["state"] in ACTIVE:
                    public["message"] = f"{running['label']} · {running.get('message', 'Preparing')}"
                published = next((x for x in items if x.get("state") == "published"), None)
                if published:
                    public["url"], public["dub_id"] = published.get("url"), published.get("dub_id")
            try:
                self._token()
                public["configured"] = True
            except PublishError:
                public["configured"] = False
            public.update(self.connection())
            return public

    def _refresh_submission(self, job_id, state):
        if state.get("state") != "submitted" or time.time() - state.get("checked_at", 0) < 30:
            return
        try:
            token = self._token()
            if not token.startswith(SUBMISSION_PREFIX):
                return
            children = state.get("children") or [{"key": job_id}]
            remote = self.remote_factory(token)
            try:
                for child in children:
                    record = state if child["key"] == job_id else self._read(child["key"])
                    if record.get("state") != "submitted" or not record.get("dub_id"):
                        continue
                    result = remote.call("GET", f"/api/studio/dubs/{record['dub_id']}")
                    decision = {"done": "published", "rejected": "rejected"}.get(result.get("status"), "submitted")
                    self._save(child["key"], record, state=decision, checked_at=time.time(),
                               message={"published": "Approved and published on DeenDub", "rejected": "Your submission was not approved.",
                                        "submitted": "Submitted to DeenDub. Waiting for admin approval."}[decision])
                if state.get("children"):
                    decisions = [self._read(child["key"]).get("state") for child in children]
                    decision = "submitted" if "submitted" in decisions else "rejected" if "rejected" in decisions else "published"
                    self._save(job_id, state, state=decision, checked_at=time.time(),
                               message={"submitted": "Submitted to DeenDub. Waiting for admin approval.",
                                        "rejected": "Some submissions were not approved. Check each language for details.",
                                        "published": "Approved and published on DeenDub"}[decision])
            finally:
                remote.close()
        except (PublishError, requests.RequestException):
            state["checked_at"] = time.time()

    def active(self, job_id):
        with self.lock:
            thread = self.threads.get(job_id)
            return bool(thread and thread.is_alive())

    def start(self, job_id, job_dir, job_data, body):
        if "languages" in body:
            return self._start_languages(job_id, job_dir, job_data, body)
        values = metadata(body)
        output = checked_output(job_dir, job_data.get("outputs", []), values["path"], self.workspace)
        token = self._token()
        with self.lock:
            if self.active(job_id):
                old = self._read(job_id)
                if any(old.get(k) != v for k, v in values.items()):
                    raise PublishError("This video is already being published. Wait for it to finish.", 409)
                return self.status(job_id)
            previous = self._read(job_id)
            # Keep the previous checkpoint privately while checking the exact new bytes.
            state = {**values, "state": "queued", "progress": 0, "message": "Preparing to publish",
                     "_previous": previous}
            self._save(job_id, state)
            thread = threading.Thread(target=self._run, args=(job_id, Path(job_dir), copy.deepcopy(job_data),
                                      output, state, token), daemon=True, name=f"publish-{job_id[:32]}")
            self.threads[job_id] = thread
            thread.start()
            return self.status(job_id)

    def _start_languages(self, job_id, job_dir, job_data, body):
        selected = body.get("languages")
        snapshots = language_snapshots(job_data)
        if (not isinstance(selected, list) or not selected or len(selected) > len(DIRECTIONS)
                or any(not isinstance(d, str) or d not in snapshots for d in selected)
                or len(set(selected)) != len(selected)):
            raise PublishError("Choose one or more of this video's finished languages.")
        available = {x["direction"]: x for x in publish_languages(job_dir, job_data, self.workspace)}
        current = job_data.get("direction") or "ar-en"
        entries, request = [], []
        for direction in selected:
            info = available[direction]
            if not info["ready"]:
                raise PublishError(f"Finish rendering {info['label']} before publishing it.")
            values = metadata(body if direction == current else info)
            output = checked_output(job_dir, snapshots[direction].get("outputs") or [], values["path"], self.workspace)
            request.append({"direction": direction, **values})
            key = f"{job_id}--{direction}"
            entries.append(({"key": key, **{k: info[k] for k in ("direction", "language", "label")}},
                            snapshots[direction], output, values))
        token = self._token()
        with self.lock:
            previous = self._read(job_id)
            if self.active(job_id):
                if previous.get("request") != request:
                    raise PublishError("This video is already being published. Wait for it to finish.", 409)
                return self.status(job_id)
            for child, data, output, values in entries:
                checkpoint = self._read(child["key"])
                # Recover the older single-language publisher's resumable upload.
                if checkpoint.get("state") == "idle" and previous.get("path") == values["path"]:
                    checkpoint = previous
                child_state = {**values, "external_job_id": job_id, "state": "queued", "progress": 0,
                               "message": "Waiting to publish", "_previous": checkpoint}
                self._save(child["key"], child_state)
            state = {"state": "queued", "progress": 0, "message": "Preparing languages",
                     "request": request, "children": [x[0] for x in entries]}
            self._save(job_id, state)
            thread = threading.Thread(target=self._run_languages,
                                      args=(job_id, Path(job_dir), entries, state, token),
                                      daemon=True, name=f"publish-{job_id[:32]}")
            self.threads[job_id] = thread
            thread.start()
            return self.status(job_id)

    def _run_languages(self, job_id, job_dir, entries, state, token):
        try:
            self._save(job_id, state, state="uploading")
            for child, data, output, _ in entries:
                self._run(child["key"], job_dir, data, output, self._read(child["key"]), token)
            failed = [c["label"] for c, *_ in entries if self._read(c["key"]).get("state") not in {"published", "submitted"}]
            if failed:
                self._save(job_id, state, state="error", message="Some languages need another try",
                           error="Retry to finish: " + ", ".join(failed) + ". Published languages are saved.")
            else:
                pending = any(self._read(c["key"]).get("state") == "submitted" for c, *_ in entries)
                self._save(job_id, state, state="submitted" if pending else "published", progress=1,
                           message="Submitted to DeenDub. Waiting for admin approval." if pending else f"Published {len(entries)} language{'s' if len(entries) != 1 else ''} to DeenDub", error=None,
                           checked_at=time.time())
        except Exception:
            self._save(job_id, state, state="error", message="Publishing needs another try",
                       error="Your local videos and completed uploads are safe. Retry to continue.")

    def _snapshot(self, job_id, output, prefix=""):
        directory = self._directory(job_id)
        staging = directory / (prefix + "copying.mp4")
        before = output.stat()
        digest = hashlib.sha256()
        with output.open("rb") as source, staging.open("wb") as target:
            while chunk := source.read(1024 * 1024):
                target.write(chunk)
                digest.update(chunk)
            target.flush()
            os.fsync(target.fileno())
        after = output.stat()
        if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
            staging.unlink(missing_ok=True)
            raise PublishError("This output changed during publishing. Wait for its render to finish, then retry.", 409)
        sha = digest.hexdigest()
        final = directory / (prefix + sha + ".mp4")
        os.replace(staging, final)
        return final, sha

    def _original_snapshot(self, job_id, job_dir, job_data, state):
        source = checked_source(job_dir, job_data.get("source"), self.workspace)
        snapshot, sha = self._snapshot(job_id, source, "original-")
        raw_snapshot = snapshot
        try:
            duration = probe_video(snapshot)
        except UnsupportedVideo:
            self._save(job_id, state, message="Preparing the original video for phone playback")
            snapshot = raw_snapshot.with_name(raw_snapshot.stem + "-phone.mp4")
            if not snapshot.is_file():
                staging = snapshot.with_name(snapshot.stem + "-encoding.mp4")
                try:
                    from .render import video_codec
                    subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(raw_snapshot),
                                    "-map", "0:v:0", "-map", "0:a:0", *video_codec(18, "fast"),
                                    "-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2",
                                    "-c:a", "aac", "-b:a", "192k", "-threads", "2", "-movflags", "+faststart",
                                    str(staging)], check=True, capture_output=True, timeout=1800)
                    os.replace(staging, snapshot)
                except (OSError, subprocess.SubprocessError):
                    staging.unlink(missing_ok=True)
                    raise PublishError("The original video could not be prepared for phone playback. Click Retry.")
            duration = probe_video(snapshot)
            sha = file_sha256(snapshot)
        if not 0 < snapshot.stat().st_size <= MAX_SOURCE:
            raise PublishError("The original video prepared for playback exceeds the 1 GB upload limit.")
        return snapshot, raw_snapshot, sha, duration

    def _run(self, job_id, job_dir, job_data, output, state, token):
        remote = None
        try:
            self._save(job_id, state, state="validating", progress=.01, message="Checking the finished video")
            snapshot, sha = self._snapshot(job_id, output)
            duration = probe_video(snapshot)
            context = output_context(job_dir, job_data, state["path"], sha)
            source_lang, target_lang = direction_codes(context["direction"])
            original, original_raw, original_sha, original_duration = self._original_snapshot(
                job_id, job_dir, job_data, state)
            time_map = validated_time_map(context.get("flex_plan"), original_duration, duration)
            previous = state.pop("_previous", {})
            # A validation failure may wrap the last real upload checkpoint.
            # Keep that checkpoint available across another click or restart.
            while not previous.get("sha256") and isinstance(previous.get("_previous"), dict):
                previous = previous["_previous"]
            if previous.get("sha256") == sha:
                for key in ("upload", "parts", "replacement_id", "replacement_thumb_key"):
                    if previous.get(key):
                        state[key] = previous[key]
            if previous.get("source_sha256") == original_sha:
                for key in ("source_upload", "source_parts"):
                    if previous.get(key):
                        state[key] = previous[key]
            old_snapshot = previous.get("snapshot")
            if isinstance(old_snapshot, str) and re.fullmatch(r"[a-f0-9]{64}\.mp4", old_snapshot):
                old_path = self._directory(job_id) / old_snapshot
                if old_path != snapshot:
                    old_path.unlink(missing_ok=True)
            state.update(sha256=sha, snapshot=snapshot.name, size=snapshot.stat().st_size,
                         source_sha256=original_sha, source_snapshot=original.name,
                         source_raw_snapshot=original_raw.name, source_size=original.stat().st_size,
                         source_duration_s=original_duration)
            self._save(job_id, state)
            remote = self.remote_factory(token)
            subtitle = subtitles_for(job_dir, job_data.get("outputs", []), target_lang, self.workspace,
                                     context.get("subtitle_naming"))
            external_id = f"local:{state.get('external_job_id', job_id)}:{source_lang}-{target_lang}"
            payload = {"sha256": sha, "external_id": external_id,
                       "title": state["title"], "description": state["description"], "duration_s": duration,
                       "source_lang": source_lang, "target_lang": target_lang,
                       "original_sha256": file_sha256(original_raw), "source_duration_s": original_duration,
                       "time_map": time_map}
            if job_data.get("source_url"):
                payload["source_url"] = job_data["source_url"]
            if subtitle:
                payload["subtitles_vtt"] = subtitle
            details_hash = hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":"),
                                                     ensure_ascii=False).encode("utf-8")).hexdigest()
            if state.get("replacement_id") and previous.get("replacement_details_sha256") != details_hash:
                # A replacement stages metadata as well as media. An intentional
                # edit is a new revision, even when its MP4 bytes are unchanged.
                for key in ("replacement_id", "replacement_thumb_key", "upload", "parts"):
                    state.pop(key, None)
            if state.get("replacement_id"):
                payload["replacement_id"] = state["replacement_id"]
            self._save(job_id, state, replacement_details_sha256=details_hash)
            initialized = remote.call("POST", "/api/admin/imports", payload)
            dub = initialized["dub"]
            dub_id = dub["id"]
            prefix = "/api/dubs/" + dub_id
            replacement = initialized.get("replacement")
            replacement_id = replacement.get("id") if isinstance(replacement, dict) else None
            if replacement is not None and not re.fullmatch(r"[a-f0-9]{64}", replacement_id or ""):
                raise PublishError("DeenDub returned an invalid replacement identifier. Retry publishing.", 502)
            if state.get("replacement_id") != replacement_id:
                state.pop("replacement_thumb_key", None)
            self._save(job_id, state, dub_id=dub_id, url=initialized["published_url"],
                       external_id=external_id, replacement_id=replacement_id)
            if replacement_id:
                # The previous public video remains playable throughout this upload.
                # Its new timing map is committed with the finished replacement.
                if not dub.get("source_ready"):
                    self._source(remote, dub_id, original, None, job_id, state)
                replacement_prefix = f"/api/admin/imports/{dub_id}/replacements/{replacement_id}"
                upload_token = self._video(remote, replacement_prefix, initialized, snapshot, job_id, state)
                thumb_key = state.get("replacement_thumb_key")
                if not thumb_key:
                    image = self._thumbnail(snapshot, duration, job_id, state)
                    try:
                        result = remote.call("PUT", replacement_prefix + "/thumbnail", data=image.read_bytes(),
                                             headers={"Content-Type": "image/jpeg"})
                        thumb_key = result.get("key")
                        if not isinstance(thumb_key, str) or not thumb_key:
                            raise PublishError("The replacement thumbnail is not ready. Retry publishing.", 502)
                        self._save(job_id, state, replacement_thumb_key=thumb_key)
                    finally:
                        image.unlink(missing_ok=True)
                self._save(job_id, state, state="publishing", progress=.98,
                           message="Updating the existing library video")
                remote.call("POST", replacement_prefix + "/publish",
                            {"upload_token": upload_token, "thumb_key": thumb_key})
            elif not dub.get("submitted_at"):
                self._source(remote, dub_id, original, time_map, job_id, state)
            submission = token.startswith(SUBMISSION_PREFIX)
            if not replacement_id and dub.get("status") != "done" and not dub.get("submitted_at"):
                if not dub.get("video_url"):
                    self._video(remote, prefix, initialized, snapshot, job_id, state)
                if not dub.get("thumb_url"):
                    image = self._thumbnail(snapshot, duration, job_id, state)
                    target = remote.call("POST", prefix + "/upload", {"kind": "thumb", "render_generation": None})
                    remote.upload_thumbnail(target, image.read_bytes())
                    remote.call("POST", prefix + "/complete", {"kind": "thumb", "render_generation": None})
                    image.unlink(missing_ok=True)
                self._save(job_id, state, state="publishing", progress=.98, message="Adding to the public library")
                dub = remote.call("POST", f"/api/admin/dubs/{dub_id}/publish",
                                  {"title": state["title"], "description": state["description"]}) or dub
            elif not replacement_id and not submission:
                if dub.get("title") != state["title"] or (dub.get("description") or "") != state["description"]:
                    remote.call("POST", f"/api/admin/dubs/{dub_id}/details",
                                {"title": state["title"], "description": state["description"]})
            pending = submission and dub.get("status") != "done"
            self._save(job_id, state, state="submitted" if pending else "published", progress=1,
                       message="Submitted to DeenDub. Waiting for admin approval." if pending else "Published to DeenDub", error=None,
                       checked_at=time.time(),
                       upload=None, parts=None, source_upload=None, source_parts=None,
                       replacement_id=None, replacement_thumb_key=None)
            snapshot.unlink(missing_ok=True)
            original.unlink(missing_ok=True)
            original_raw.unlink(missing_ok=True)
        except PublishError as exc:
            if exc.status == 410:
                state.pop("upload", None)
                state.pop("parts", None)
                state.pop("source_upload", None)
                state.pop("source_parts", None)
            self._save(job_id, state, state="error", message="Publishing needs another try",
                       error=redact(exc, token))
        except Exception:
            self._save(job_id, state, state="error", message="Publishing needs another try",
                       error="Publishing could not finish. Your local video is safe. Click Retry to continue.")
        finally:
            if remote:
                remote.close()

    def _thumbnail(self, snapshot, duration, job_id, state):
        self._save(job_id, state, state="uploading", progress=.94, message="Adding the video thumbnail")
        image = self._directory(job_id) / "thumbnail.jpg"
        try:
            subprocess.run(["ffmpeg", "-v", "error", "-y", "-ss", str(min(2, duration / 3)),
                            "-i", str(snapshot), "-frames:v", "1", "-vf",
                            "scale=480:-2", "-q:v", "3", str(image)], check=True,
                           capture_output=True, timeout=45)
        except (OSError, subprocess.SubprocessError):
            image.unlink(missing_ok=True)
            raise PublishError("The thumbnail could not be generated. Click Retry to finish publishing.")
        return image

    def _source(self, remote, dub_id, snapshot, time_map, job_id, state):
        prefix = f"/api/admin/imports/{dub_id}/source"
        details = {"sha256": state["source_sha256"], "size": state["source_size"],
                   "duration_s": state["source_duration_s"], "content_type": "video/mp4"}
        if time_map:
            details["time_map"] = time_map
        binding = {"prefix": prefix, **details}
        upload, parts = state.get("source_upload"), state.get("source_parts") or []
        if upload and upload.get("_binding") != binding:
            upload, parts = None, []
            self._save(job_id, state, source_upload=None, source_parts=[])
        complete = False
        if upload:
            status = remote.call("POST", prefix + "/status", {"token": upload["token"]})
            if status.get("attached"):
                return
            complete = status.get("complete", False)
        else:
            upload = remote.call("POST", prefix, details)
            if upload.get("existing") and upload.get("complete"):
                return
            upload["_binding"] = binding
            self._save(job_id, state, source_upload=upload, source_parts=[])
        if not complete:
            part_size, count = upload["part_size"], upload["part_count"]
            if (not isinstance(part_size, int) or not 1024 * 1024 <= part_size <= 10 * 1024 * 1024
                    or count != math.ceil(state["source_size"] / part_size)):
                raise PublishError("DeenDub returned an invalid original-video upload size.", 502)
            done = {p["partNumber"] for p in parts}
            with snapshot.open("rb") as source:
                for number in range(1, count + 1):
                    source.seek((number - 1) * part_size)
                    chunk = source.read(part_size)
                    if number not in done:
                        result = remote.call("PUT", prefix + f"/part/{number}", data=chunk,
                                             headers={"x-upload-token": upload["token"],
                                                      "Content-Type": "application/octet-stream"})
                        parts.append({"partNumber": number, "etag": result["etag"]})
                    self._save(job_id, state, state="uploading", progress=.05 + .2 * number / count,
                               message=f"Uploading original video · {number} of {count}", source_parts=parts)
        result = remote.call("POST", prefix + "/complete",
                             {"token": upload["token"], "parts": sorted(parts, key=lambda p: p["partNumber"])})
        if not result.get("attached"):
            raise PublishError("The original video is not attached yet. Click Retry to finish both languages.", 502)

    def _video(self, remote, prefix, initialized, snapshot, job_id, state):
        revision = initialized["renderer_revision"]
        generation = initialized.get("render_generation")
        upload = state.get("upload")
        parts = state.get("parts") or []
        complete = False
        binding = {"renderer_revision": revision, "render_generation": generation, "prefix": prefix}
        if upload and upload.get("_binding") != binding:
            # Deployments can invalidate old sessions. Never keep retrying an old signed token.
            upload, parts = None, []
            self._save(job_id, state, upload=None, parts=[])
        if upload:
            result = remote.call("POST", prefix + "/upload/status", {"token": upload["token"]})
            complete = result.get("complete", False)
        else:
            upload = remote.call("POST", prefix + "/upload",
                                 {"kind": "video", "renderer_revision": revision, "render_generation": generation,
                                  "multipart": True, "size": state["size"]})
            upload["_binding"] = binding
            self._save(job_id, state, upload=upload, parts=[])
        if not complete:
            part_size, count = upload["part_size"], upload["part_count"]
            if (not isinstance(part_size, int) or not 1024 * 1024 <= part_size <= 20 * 1024 * 1024
                    or count != math.ceil(state["size"] / part_size)):
                raise PublishError("DeenDub returned an invalid upload size.", 502)
            with snapshot.open("rb") as video:
                done = {p["partNumber"] for p in parts}
                for number in range(1, count + 1):
                    video.seek((number - 1) * part_size)
                    chunk = video.read(part_size)
                    if number not in done:
                        result = remote.call("PUT", prefix + f"/upload/part/{number}", data=chunk,
                                             headers={"x-upload-token": upload["token"],
                                                      "Content-Type": "application/octet-stream"})
                        parts.append({"partNumber": number, "etag": result["etag"]})
                    self._save(job_id, state, state="uploading", progress=.25 + .65 * number / count,
                               message=f"Uploading video · {number} of {count}", parts=parts)
            remote.call("POST", prefix + "/upload/finish", {"token": upload["token"],
                                                           "parts": sorted(parts, key=lambda p: p["partNumber"])})
        remote.call("POST", prefix + "/complete", {"kind": "video", "renderer_revision": revision,
                                                  "render_generation": generation, "upload_token": upload["token"]})
        return upload["token"]
