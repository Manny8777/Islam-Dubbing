"""Islamic Talk Dubbing studio: web app + JSON API.

  python server.py            -> http://127.0.0.1:7860   (DUB_HOST=0.0.0.0 to reach it from other devices)

Long GPU work (prepare, dub, re-render) runs one job at a time in a background queue; the page polls progress.
Quick edits (text, speaker, split/merge) are immediate. LLM edits (re-translate, shorten) wait for the GPU queue.
"""
import collections
import copy
import datetime
import json
import os
import pathlib
import re
import shutil
import subprocess
import sys

import threading
import time
import traceback
import uuid
from dataclasses import asdict
from functools import wraps

import uvicorn
from fastapi import Body, FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse
from dubber.media_response import PreviewFileResponse
from fastapi.staticfiles import StaticFiles

from dubber import checks, deendub, engines, nasheeds, pipeline, render, runs, shorts, system, timeline, tracks
from dubber.backends import ChatLLM, SpeechWorker
from dubber.config import ROOT, VOICE_ENGINES, WORKSPACE, Settings
from dubber.pipeline import Job

STATIC = ROOT / "web"
KOKORO_VOICES = [
    ("bm_lewis", "Lewis · British male"), ("bm_fable", "Fable · British male"), ("bm_george", "George · British male"),
    ("bm_daniel", "Daniel · British male"), ("bf_emma", "Emma · British female"), ("bf_isabella", "Isabella · British female"),
    ("bf_alice", "Alice · British female"), ("bf_lily", "Lily · British female"), ("am_michael", "Michael · American male"),
    ("am_adam", "Adam · American male"), ("am_eric", "Eric · American male"), ("af_heart", "Heart · American female"),
    ("af_bella", "Bella · American female")]
CRITICAL = ("NEGATION", "إياك", "negation but the Arabic", "second model has", "Whisper passes differ", "term «",
            "Possible mishearing")

from dubber import settle  # noqa: E402

app = FastAPI(title="Islamic Talk Dubbing")
PLEDGE_LAUNCH = uuid.uuid4().hex  # one acknowledgement per browser and running app instance
gpu = threading.Lock()          # one GPU-heavy thing at a time
deendub_publisher = deendub.Publisher(ROOT, WORKSPACE)


def preserve_publishing_output(fn):
    """Serialize output mutations with publishing's initial snapshot reservation."""
    @wraps(fn)
    def guarded(*args, **kwargs):
        job_id = args[0] if args else kwargs["job_id"]
        with deendub_publisher.lock:
            if deendub_publisher.active(job_id):
                raise HTTPException(409, "Wait for this video's DeenDub publication to finish.")
            return fn(*args, **kwargs)
    return guarded


# ------------------------------------------------------------------ background tasks
class Cancelled(Exception):
    pass


class Task:
    def __init__(self, job_id, kind, stages):
        self.id = uuid.uuid4().hex[:8]
        self.job_id, self.kind = job_id, kind
        self.state = "queued"
        self.stages = [{"key": k, "label": label, "status": "pending", "frac": 0.0, "started": None, "ended": None}
                       for k, label in stages]
        self.log, self.error = [], None
        self.created, self.started, self.ended = time.time(), None, None
        self.cancel = False

    def on_stage(self, key, frac=None):
        if self.cancel:
            raise Cancelled()
        if not any(st["key"] == key for st in self.stages):
            return
        now = time.time()
        hit = False
        for st in self.stages:
            if st["key"] == key:
                hit = True
                if st["status"] != "running":
                    st.update(status="running", started=now)
                st["frac"] = frac if frac is not None else st["frac"]
            elif not hit and st["status"] in ("pending", "running"):
                st.update(status="done", frac=1.0, ended=now, started=st["started"] or now)

    def say(self, msg):
        if self.cancel:
            raise Cancelled()
        self.log.append(f"{datetime.datetime.now():%H:%M:%S}  {msg}")

    def view(self):
        return {"id": self.id, "job": self.job_id, "kind": self.kind, "state": self.state, "stages": self.stages,
                "log": self.log[-200:], "error": self.error, "created": self.created, "started": self.started,
                "ended": self.ended, "now": time.time()}


def step_times(t, prefix=None):
    """How long each step of a run took, from the task's stages (as the progress card shows them), for the run's
    record: {"steps": [{"label", "seconds"}], "total_s"}. prefix: one language's stages ("ar-en:") plus the shared
    ones (no prefix) in a language batch; None = every stage."""
    now, steps = time.time(), []
    for st in t.stages:
        own = ":" not in st["key"] or prefix is None or st["key"].startswith(prefix)
        if own and st.get("started"):
            secs = (st.get("ended") or now) - st["started"]
            steps.append({"label": st["label"], "seconds": round(max(0.0, secs), 1)})
    return {"steps": steps, "total_s": round(sum(x["seconds"] for x in steps), 1)}


tasks: dict = {}                       # job_id -> latest Task
queue: collections.deque = collections.deque()
queue_cv = threading.Condition()


def enqueue(job_id, kind, stages, fn):
    t = Task(job_id, kind, stages)
    tasks[job_id] = t
    with queue_cv:
        queue.append((t, fn))
        queue_cv.notify()
    return t


def worker():
    while True:
        with queue_cv:
            while not queue:
                queue_cv.wait()
            t, fn = queue.popleft()
        if t.cancel:
            continue
        t.state, t.started = "running", time.time()
        try:
            with gpu:
                fn(t)
            for st in t.stages:
                if st["status"] != "skipped":
                    st.update(status="done", frac=1.0, ended=st["ended"] or time.time())
            t.state = "done"
        except Cancelled:
            t.state, t.error = "cancelled", None
            t.log.append(f"{datetime.datetime.now():%H:%M:%S}  Cancelled.")
            for st in t.stages:
                if st["status"] == "running":
                    st["status"] = "cancelled"
            try:
                j = get_job(t.job_id)
                if j.data.get("stage") != "done":
                    j.data["stage"] = "review" if j.units and all(u.get("en") for u in j.units) else "cancelled"
                    j.save()
            except Exception:  # noqa: BLE001
                pass
        except Exception as e:  # noqa: BLE001
            t.state, t.error = "error", f"{type(e).__name__}: {e}"
            t.log.append(f"{datetime.datetime.now():%H:%M:%S}  ERROR {t.error}")
            t.log.append(traceback.format_exc(limit=3))
            for st in t.stages:
                if st["status"] == "running":
                    st["status"] = "error"
        t.ended = time.time()


threading.Thread(target=worker, daemon=True).start()


# ------------------------------------------------------------------ helpers
def get_job(job_id) -> Job:
    if not re.fullmatch(r"[A-Za-z0-9_\-]+", job_id or ""):
        raise HTTPException(400, "bad job id")
    j = Job(WORKSPACE / job_id)
    if not j.data:
        raise HTTPException(404, "no such job")
    return j


def severity(warnings):
    if any(any(c in w for c in CRITICAL) for w in warnings):
        return "crit"
    return "warn" if warnings else "ok"


def thumb(job: Job):
    if render.audio_only(job):
        return None
    t = job.dir / "thumb.jpg"
    if not t.exists():
        try:
            at = min(2.0, (job.data.get("duration") or 4) / 3)
            pipeline.ffmpeg("-ss", f"{at:.1f}", "-i", job.source, "-frames:v", "1", "-vf", "scale=240:-2", t)
        except Exception:  # noqa: BLE001
            return None
    return f"/files/{job.dir.name}/thumb.jpg"


def job_summary(job: Job):
    units = job.units
    sev = [severity(settle.open_warnings(u)) for u in units]
    t = tasks.get(job.dir.name)
    return {"id": job.dir.name, "name": job.data.get("original_name"), "created": job.data.get("created"),
            "media_type": "audio" if render.audio_only(job) else "video",
            "stage": job.data.get("stage"), "duration": job.data.get("duration"), "lines": len(units),
            "crit": sev.count("crit"), "warn": sev.count("warn"), "thumb": thumb(job),
            "task": t.view() if t else None, "outputs": job.data.get("outputs", []),
            "direction": pipeline.direction(job), "languages": tracks.languages(job),
            "selected_languages": job.data.get("selected_languages", tracks.languages(job))}


def job_full(job: Job):
    d = job_summary(job)
    s = Settings.load()
    d.update({
        "source": f"/files/{job.dir.name}/{job.data['source']}" if job.data.get("source") else None, "source_url": job.data.get("source_url"),
        "background_source": (f"/files/{job.dir.name}/{job.data['background_source']}" if job.data.get("background_source") else None),
        "background_name": job.data.get("background_name"),
        "translation_model": job.data.get("translation_model"), "second_model": job.data.get("second_model"),
        "caption_box": job.data.get("caption_box"), "cover": job.data.get("cover", s.cover_caption_box),
        "active_run": job.data.get("active_run"), "panel_config": job.data.get("panel_config"),
        "steps": job.data.get("steps") or {}, "asr_model": job.data.get("asr_model"), "share": job.data.get("share"),
        "publish_languages": deendub.publish_languages(job.dir, job.data, WORKSPACE),
        "ready_languages": [direction for direction, data in deendub.language_snapshots(job.data).items()
                            if any(pathlib.Path(rel).suffix.lower() in {".mp4", ".wav", ".mp3"}
                                   and (job.dir / rel).is_file() for rel in data.get("outputs") or [])],
        "short_of": job.data.get("short_of"),
        "caption_tracks": ({k: bool(pipeline.caption_file(job, k)) for k in pipeline.CAPTION_KINDS}
                           if "caption_tracks" in job.data else None),
        "transcript_source": job.data.get("transcript_source") or "model",
        "shorts": [dict(x, name=Job(WORKSPACE / x["id"]).data.get("original_name"))
                   for x in job.data.get("shorts") or [] if (WORKSPACE / x["id"] / "job.json").exists()],
        "runs": [dict(r, outputs=[{"url": f"/files/{job.dir.name}/{p}", "name": pathlib.PurePosixPath(p).name} for p in r.get("outputs", [])])
                 for r in reversed(job.data.get("runs", []))],
        "outputs": [{"path": p, "url": f"/files/{job.dir.name}/{p.replace(chr(92), '/')}", "name": pathlib.PureWindowsPath(p).name,
                     "full_path": str((job.dir / p).resolve())}
                    for p in job.data.get("outputs", [])],
        "final": [{"path": f.relative_to(job.dir).as_posix(), "name": f.name, "full_path": str(f.resolve()),
                   "language": render.iso3_name(f.stem),
                   "url": f"/files/{job.dir.name}/{f.relative_to(job.dir).as_posix()}"} for f in render.final_files(job)],
        "final_dir": str((job.dir / render.FINAL_DIR).resolve()),
        "units": [{
            "id": u["id"], "start": u["start"], "end": u["end"], "speaker": u["speaker"], "ar": u["ar"],
            "ar_asr": u.get("ar_asr", ""), "en": u["en"], "en_alt": u.get("en_alt", ""),
            "ar_in": u.get("ar_in") or u.get("ar_asr", ""), "proof_note": u.get("proof_note", ""),
            "ar_translated": u.get("ar_translated"), "asr_diff": u.get("asr_diff") or [],
            "en_before_shorten": u.get("en_before_shorten"), "warnings": settle.shown_warnings(u),
            "settle_note": settle.note(u),
            "ar_auto": u.get("ar_auto") if (u.get("ar_auto") or {}).get("changed") else None, "en_auto": u.get("en_auto"),
            "severity": severity(settle.open_warnings(u)),
            "suggest": [x for x in u.get("ar_suggest", []) if x["heard"] in u["ar"]],
            "splittable": len(u.get("segs") or []) > 1,
            "tts": (f"/files/{job.dir.name}/{u['tts']['wav'].replace(chr(92), '/')}" if u.get("tts") else None),
            "place": u.get("place"), "speedup": u.get("speedup"), "sim": (u.get("tts") or {}).get("sim"), "ar_alts": u.get("ar_alts") or [], "tone": u.get("tone"),
            "use_original": bool(u.get("use_original")),
            "say": u.get("say") if u.get("say") and u.get("say_for") == u["en"] and u.get("say") != u["en"] and pipeline.say_matches(u["en"], u["say"]) else None,
        } for u in job.units],
    })
    return d


def recheck(job: Job):
    checks.check_all(job.units, checks.load_glossary())
    job.save()


def set_stage(job: Job, stage):
    job.data["stage"] = stage
    job.save()


# ------------------------------------------------------------------ API: system
@app.get("/api/health")
def health():
    from concurrent.futures import ThreadPoolExecutor
    s = Settings.load()
    out = {"speech": None, "llm": None}

    def speech():
        try:
            out["speech"] = SpeechWorker(s.speech_url).health()
        except Exception as e:  # noqa: BLE001
            out["speech_error"] = type(e).__name__

    def llm():
        try:
            out["llm"] = {"models": len(ChatLLM.for_settings(s).models())}
        except Exception as e:  # noqa: BLE001
            out["llm_error"] = type(e).__name__
    with ThreadPoolExecutor(2) as ex:
        list(ex.map(lambda f: f(), (speech, llm)))
    out["busy"] = any(t.state in ("queued", "running") for t in tasks.values() if t.job_id != "_setup")
    return out


@app.get("/api/system")
def system_check():
    return system.check()


@app.post("/api/setup/start-speech")
def setup_start_speech():
    r = engines.ensure_speech(wait=120)
    if r in ("unavailable", "crashed"):
        raise HTTPException(400, "The built-in speech engine isn't installed (run install.bat), or it failed to start: "
                                 "see workspace/_logs/speech.log." if r == "crashed" else
                                 "The built-in speech engine isn't installed yet. Run install.bat once.")
    return {"status": r}


@app.post("/api/setup/apply-recommended")
def setup_apply_recommended():
    rec = system.check()["recommended"]
    s = Settings.load()
    if rec.get("llm_model"):
        s.llm_model = rec["llm_model"]
    s.second_model = rec.get("second_model") or ""
    s.save()
    return get_settings()


@app.post("/api/setup/ollama-pull")
def setup_ollama_pull(body: dict = Body(...)):
    name = str(body.get("name", "")).strip()
    if not re.fullmatch(r"[A-Za-z0-9._:/-]+", name):
        raise HTTPException(400, "bad model name")
    if not system.ollama()["running"]:
        raise HTTPException(400, "Ollama isn't running. Install it from ollama.com and start it, then try again.")

    def run(t: Task):
        t.on_stage("pull", 0.0)

        def prog(frac, msg):
            if frac is not None:
                t.on_stage("pull", frac)
            if msg and msg != getattr(prog, "m", None):
                prog.m = msg
                t.say(msg)
        engines.ollama_pull(name, prog)
        t.on_stage("use")
        engines.use_ollama(name)
        t.say(f"Translation now uses {name} through Ollama.")
    return enqueue("_setup", "setup", [("pull", f"Download {name}"), ("use", "Switch translation to it")], run).view()


@app.get("/api/languages")
def language_catalog():
    from dubber.languages import direction_info
    return {d: direction_info(d) for d in pipeline.DIRECTIONS}


@app.get("/api/settings")
def get_settings():
    s = Settings.load()
    d = asdict(s)
    from dubber.boson import api_key
    d["boson_configured"] = bool(api_key(s))
    d["boson_api_key"] = ""  # keep the saved credential on the server, including in browser drafts
    from dubber import subscriptions
    d["subscriptions"] = subscriptions.status()
    d["glossary"] = checks.GLOSSARY_FILE.read_text(encoding="utf-8")
    d["default_prompts"] = {"translation_prompt": pipeline.PROMPT, "proof_prompt": pipeline.PROOF_PROMPT}
    return d


@app.put("/api/settings")
def put_settings(data: dict = Body(...)):
    s = Settings.load()
    if data.pop("boson_clear_key", False):
        s.boson_api_key = ""
    if "boson_api_key" in data:
        key = str(data.pop("boson_api_key") or "").strip()
        if key:
            s.boson_api_key = key
    if "glossary" in data:
        try:
            checks.load_glossary(data["glossary"])
        except Exception as e:  # noqa: BLE001
            raise HTTPException(400, f"Glossary is not valid JSON: {e}")
        checks.GLOSSARY_FILE.write_text(data.pop("glossary"), encoding="utf-8")
    data.pop("default_prompts", None)
    for k, v in data.items():
        if hasattr(s, k):
            cur = getattr(s, k)
            if k == "temperature":                  # blank = the model's own default
                v = None if v in (None, "") else float(v)
            elif k in ("translation_prompt", "proof_prompt") and str(v).strip() == (pipeline.PROMPT if k == "translation_prompt" else pipeline.PROOF_PROMPT).strip():
                v = ""                              # unchanged from the built-in prompt: keep following it
            elif isinstance(cur, bool):
                v = bool(v)
            elif isinstance(cur, int) and not isinstance(cur, bool):
                v = int(float(v))
            elif isinstance(cur, float):
                v = float(v)
            setattr(s, k, v)
    s.save()
    return get_settings()


@app.get("/api/models")
def models():
    s = Settings.load()
    try:
        from dubber import subscriptions
        return {"models": ChatLLM.for_settings(s).models(), "labels": subscriptions.catalog()}
    except Exception as e:  # noqa: BLE001
        return {"models": [], "error": str(e)}


def subscription_local_request(request):
    import ipaddress
    try:
        local = ipaddress.ip_address(request.client.host).is_loopback
    except (ValueError, AttributeError):
        local = False
    if not local:
        raise HTTPException(403, 'Manage subscription connections from this computer at http://127.0.0.1:7860.')


@app.get('/api/subscriptions')
def subscription_status(request: Request):
    subscription_local_request(request)
    from dubber import subscriptions
    return subscriptions.status()


@app.post('/api/subscriptions/{provider}/{action}')
def subscription_action(provider: str, action: str, request: Request, body: dict = Body(default={})):
    subscription_local_request(request)
    from dubber import subscriptions
    account = body.get('account_id')
    operations = {('chatgpt','connect'):lambda:subscriptions.chatgpt.start(account),
                  ('chatgpt','select'):lambda:subscriptions.chatgpt.select(account),
                  ('chatgpt','disconnect'):lambda:subscriptions.chatgpt.disconnect(account),
                  ('gemini','install'):subscriptions.gemini.install,
                  ('gemini','connect'):subscriptions.gemini.start_login,
                  ('gemini','check'):subscriptions.gemini.check,
                  ('gemini','disconnect'):subscriptions.gemini.disconnect}
    operation = operations.get((provider, action))
    if operation is None:
        raise HTTPException(404, 'Unknown subscription action.')
    try:
        operation()
        return subscriptions.status()
    except (ValueError, RuntimeError) as error:
        raise HTTPException(400, str(error)) from None


@app.get("/api/voices")
def voices():
    return {"kokoro": [{"id": v, "label": label} for v, label in KOKORO_VOICES]}


@app.get("/api/presets")
def presets():
    names = models()["models"]

    def pick(*pats):
        for p in pats:
            m = next((n for n in names if re.search(p, n, re.I)), None)
            if m:
                return m
        return ""
    big, mid = pick(r"swift.*27b(?!.*uncensored)", r"27b", r"32b"), pick(r"qwen.*9b", r"9b", r"8b", r"7b")
    return {"presets": [
        {"id": "best", "label": "Gemini · best quality", "desc": "Gemini groups sentences and translates in one go; "
         "2nd Whisper pass and questioner detection on.",
         "values": {"llm_model": "gemini-flash-latest", "asr_second_pass": True, "guess_speakers": True, "beam_size": 5}},
        {"id": "local", "label": f"All local · {big or mid or 'local model'}", "desc": "Nothing leaves your PC; slower "
         "and a little less polished than Gemini.",
         "values": {"llm_model": big or mid, "asr_second_pass": True, "guess_speakers": True, "beam_size": 5,
                    "free_vram_between_stages": True}},
        {"id": "fast", "label": "Fast draft", "desc": "One Whisper pass, no questioner detection. For a quick look.",
         "values": {"asr_second_pass": False, "guess_speakers": False, "beam_size": 3}},
    ]}


# ------------------------------------------------------------------ API: jobs
@app.get("/api/jobs")
def list_jobs():
    out = []
    for name in Job.list_all():
        try:
            out.append(job_summary(Job(WORKSPACE / name)))
        except Exception:  # noqa: BLE001
            continue
    out.sort(key=lambda j: j.get("created") or "", reverse=True)    # newest first, whatever the file name
    return {"jobs": out}


@app.post("/api/jobs")
async def create_job(file: UploadFile = File(...), direction: str = Form("ar-en"), background: UploadFile | None = File(None)):
    suffix = pathlib.Path(file.filename or "video.mp4").suffix.lower() or ".mp4"
    if suffix == ".wav" and background is None:
        raise HTTPException(400, "Choose both the Vocal WAV and Background WAV files.")
    if background is not None and (suffix != ".wav" or pathlib.Path(background.filename or "").suffix.lower() != ".wav"):
        raise HTTPException(400, "WAV mode needs two WAV files: Vocal and Background.")
    tmp_dir = WORKSPACE / "_uploads"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    stem = re.sub(r"[^A-Za-z0-9_-]+", "_", pathlib.Path(file.filename or "video").stem)[:40] or "video"
    tmp = tmp_dir / f"{stem}{suffix}"
    with open(tmp, "wb") as f:
        while chunk := await file.read(1 << 20):
            f.write(chunk)
    job = Job.create(tmp)
    job.data["original_name"] = file.filename
    job.data["direction"] = direction if direction in pipeline.DIRECTIONS else "ar-en"
    if background is not None:
        with job.path("background.wav").open("wb") as target:
            while chunk := await background.read(1 << 20):
                target.write(chunk)
        job.data["background_source"] = "background.wav"
        job.data["background_name"] = background.filename
    tmp.unlink(missing_ok=True)
    box = initial_caption_box(job)
    job.data["stage"] = "queued"
    job.save()
    start_new_job(job.dir.name)
    return job_summary(job)


@preserve_publishing_output
def start_prepare(job_id, download_url=None):
    s = Settings.load()

    def run(t: Task):
        if download_url:
            t.on_stage("download", 0.0)
            download(job_id, download_url, t)
        job = get_job(job_id)
        set_stage(job, "preparing")
        if engines.ensure_speech() == "starting":
            t.say("Starting the built-in speech engine…")
        pipeline.prepare(job, Settings.load(), checks.load_glossary(), t.say, t.on_stage)
        job = get_job(job_id)
        set_stage(job, "review")
    stages = ([("download", "Download video")] if download_url else []) + pipeline.prepare_stages(s, get_job(job_id))
    return enqueue(job_id, "prepare", stages, run)


# ------------------------------------------------------------------ download from a link (X, YouTube, TikTok…)
def ytdlp_cmd():
    exe = shutil.which("yt-dlp")
    if exe:
        return [exe]
    try:
        import yt_dlp  # noqa: F401
        return [sys.executable, "-m", "yt_dlp"]
    except ImportError:
        raise RuntimeError("yt-dlp is not installed. Install it with:  pip install yt-dlp")


def download(job_id, url, t: Task):
    """yt-dlp into the job folder. A failed download is tried once more after a short wait: YouTube now and then
    refuses one with HTTP 403 and lets the same video through a moment later."""
    try:
        return _download(job_id, url, t)
    except RuntimeError as e:
        t.say(f"{e} · trying once more in 20 s")
        time.sleep(20)
        return _download(job_id, url, t)


def _download(job_id, url, t: Task):
    job = get_job(job_id)
    t.say(f"Downloading {url}")
    js = engines.ytdlp_js_args()           # YouTube needs a JavaScript runtime (the app's own deno, or node)
    # Only part of the video: yt-dlp fetches just that stretch; the cut is re-encoded so it starts on the exact second.
    clip = job.data.get("clip")
    part = ["--download-sections", f"*{clip[0]}-{clip[1]}", "--force-keyframes-at-cuts"] if clip else []
    cmd = ytdlp_cmd() + js + part + [
        "--no-playlist", "--newline", "--progress", "--no-simulate",
        # The best the page has: highest resolution, then frame rate, in SDR (HDR comes out washed-out in the dub).
        # No height cap: on a vertical Short "height<=1080" picked the 608x1080 copy over the 1080x1920 one.
        # Audio: the speaker's original track. YouTube adds AI-dubbed tracks (English "dubbed-auto") and on some
        # formats one of those is the default.
        "-f", "bv*+ba[format_note*=original]/bv*+ba/b", "-S", "res,fps,hdr:SDR", "--merge-output-format", "mp4",
        # X serves HLS in ~2.6 s pieces and throttles each connection (~70 KB/s): one piece at a time, a 6-minute
        # 1080p video took over half an hour. Several pieces at once; plain (non-fragmented) downloads are unaffected.
        "--concurrent-fragments", "8",
        "-o", str(job.dir / "source.%(ext)s"),
        "--print", "before_dl:TITLE %(title)s", "--print", "after_move:FILE %(filepath)s", url]
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf-8",
                         errors="replace")
    title, path, tail = None, None, []
    for line in p.stdout:
        line = line.strip()
        tail = (tail + [line])[-8:]
        m = re.search(r"\[download\]\s+([\d.]+)%", line)
        if m:
            t.on_stage("download", float(m.group(1)) / 100)
        elif line.startswith("TITLE "):
            title = line[6:]
            t.say(f"Title: {title}")
        elif line.startswith("FILE "):
            path = line[5:]
    if p.wait() != 0 or not path or not pathlib.Path(path).exists():
        raise RuntimeError("Download failed: " + " | ".join(tail[-3:]))
    job = get_job(job_id)
    job.data["source"] = pathlib.Path(path).name
    job.data["original_name"] = (title or url)[:120] + (f" ({clock(clip[0])}–{clock(clip[1])})" if clip else "")
    job.data["source_url"] = url
    box = initial_caption_box(job)
    job.save()
    t.say(f"Downloaded {pathlib.Path(path).name}" + (" · found a caption box to cover" if box else ""))
    pipeline.fetch_captions(get_job(job_id), t.say)


def video_key(url):
    """The same video whatever the link looks like: youtube:<id> for watch / shorts / youtu.be links, else the link."""
    m = re.search(r"(?:youtube\.com/(?:shorts/|watch\?(?:.*&)?v=|embed/|live/)|youtu\.be/)([A-Za-z0-9_-]{11})", url or "")
    return f"youtube:{m.group(1)}" if m else (url or "").strip().rstrip("/")


def job_for_url(url, clip=None):
    """An existing job for this video (the same part of it, when only a part was added), or None."""
    key = video_key(url)
    for f in WORKSPACE.glob("*/job.json"):
        try:
            d = json.loads(f.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if d.get("source_url") and video_key(d["source_url"]) == key and d.get("clip") == clip:
            return f.parent.name
    return None


def parse_clock(v):
    """'32:10', '1:02:03' or '95' -> seconds."""
    parts = str(v).strip().split(":")
    if not 1 <= len(parts) <= 3 or not all(re.fullmatch(r"\d+(\.\d+)?", p) for p in parts):
        raise ValueError(v)
    return sum(float(p) * 60 ** i for i, p in enumerate(reversed(parts)))


def clock(sec):
    sec = int(round(sec))
    return f"{sec // 3600}:{sec % 3600 // 60:02d}:{sec % 60:02d}" if sec >= 3600 else f"{sec // 60}:{sec % 60:02d}"


def parse_part(text):
    """'32:10-38:55' -> [1930, 2335]; empty -> None."""
    text = str(text or "").strip()
    if not text:
        return None
    try:
        a, b = (parse_clock(x) for x in re.split(r"\s*[-–—]\s*|\s+to\s+", text, maxsplit=1))
    except ValueError:
        raise HTTPException(400, "Write the part as start-end, for example 32:10-38:55")
    if b <= a:
        raise HTTPException(400, "The part has to end after it starts.")
    return [a, b]


@app.post("/api/jobs/url")
def create_job_from_url(body: dict = Body(...)):
    """Add and download a source. Dubbing starts only after the settings/languages are chosen."""
    url = str(body.get("url", "")).strip()
    if not re.match(r"https?://\S+$", url):
        raise HTTPException(400, "Paste a full link starting with http:// or https://")
    clip = parse_part(body.get("part"))
    existing = None if body.get("force") else job_for_url(url, clip)
    if existing:
        raise HTTPException(409, {"message": "This video is already in the app. Choose its languages there.", "job": existing})
    host = re.sub(r"^https?://(www\.|m\.|mobile\.)?", "", url).split("/")[0]
    stamp = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
    base = f"{re.sub(r'[^A-Za-z0-9_-]+', '_', host)[:30]}_{stamp}"
    folder, n = WORKSPACE / base, 1
    while folder.exists():                      # two links in the same second
        n += 1
        folder = WORKSPACE / f"{base}-{n}"
    folder.mkdir(parents=True)
    job = Job(folder)
    job.data = {"source": None, "original_name": url, "source_url": url, "created": stamp, "stage": "queued", "units": [],
                "direction": body.get("direction") if body.get("direction") in pipeline.DIRECTIONS else "ar-en"}
    if clip:
        job.data["clip"] = clip
    job.save()
    start_new_job(job.dir.name, download_url=url)
    return job_summary(job)


@app.post("/api/jobs/{job_id}/prepare")
def rerun_prepare(job_id: str):
    job = get_job(job_id)
    t = tasks.get(job_id)
    if t and t.state in ("queued", "running"):
        raise HTTPException(409, "This job is already running.")
    url = job.data.get("source_url") if not job.data.get("source") else None   # link that never finished downloading
    return start_prepare(job_id, download_url=url).view()


@app.post("/api/jobs/{job_id}/captions")
def detect_captions(job_id: str):
    """Look for the video's own captions again (creator / automatic), e.g. for a video added before this existed."""
    job = get_job(job_id)
    if not job.data.get("source_url"):
        raise HTTPException(400, "Only videos added from a link have captions to fetch.")
    job.data.pop("caption_tracks", None)
    pipeline.fetch_captions(job, lambda *a: None)
    return job_full(get_job(job_id))


@app.get("/api/jobs/{job_id}")
def read_job(job_id: str):
    return job_full(get_job(job_id))


@app.delete("/api/jobs/{job_id}")
def delete_job(job_id: str):
    job = get_job(job_id)
    t = tasks.get(job_id)
    if t and t.state in ("queued", "running"):
        raise HTTPException(409, "This job is still running.")
    if deendub_publisher.active(job_id):
        raise HTTPException(409, "Wait for this video's DeenDub publication to finish.")
    shutil.rmtree(job.dir)
    tasks.pop(job_id, None)
    return {"deleted": job_id}


def initial_caption_box(job):
    """A new video starts from the last choices made on the Output tab: the cover on or off as last applied, and the
    last subtitle position (Settings caption_frac). With the cover on, burned-in captions found in this video are
    covered instead (the box goes over them)."""
    if render.audio_only(job):
        job.data["caption_box"], job.data["cover"] = None, False
        return None
    s = Settings.load()
    box = render.detect_caption_box(job.source) if s.cover_caption_box else None
    job.data["caption_box"], job.data["cover"] = (list(box) if box else None), bool(s.cover_caption_box)
    return box


@app.patch("/api/jobs/{job_id}")
def patch_job(job_id: str, data: dict = Body(...)):
    job = get_job(job_id)
    if "cover" in data:
        job.data["cover"] = bool(data["cover"])
    if "caption_box" in data:
        job.data["caption_box"] = [int(v) for v in data["caption_box"]] if data["caption_box"] else None
    if "transcript_source" in data:
        if data["transcript_source"] not in ("model", *pipeline.CAPTION_KINDS):
            raise HTTPException(400, "Unknown transcript source.")
        job.data["transcript_source"] = data["transcript_source"]
    if "name" in data:
        job.data["original_name"] = str(data["name"])[:120]
    job.save()
    if data.get("remember"):            # Apply and re-render: these become the starting point for new videos
        s = Settings.load()
        if "cover" in data:
            s.cover_caption_box = bool(data["cover"])
        box = job.data.get("caption_box")
        if box:
            w, h = render.video_size(job.source)
            s.caption_frac = [round(box[0] / w, 4), round(box[1] / h, 4), round(box[2] / w, 4), round(box[3] / h, 4)]
        s.save()
    return job_full(job)


SHARE_PROMPT = """You write social media posts for short dubbed Islamic talks (Arabic scholars dubbed into English).
From the English transcript, write:
- "title": a short, engaging title for the video, at most 80 characters. Plain words, no clickbait, no emoji, no
  hashtags, no quotation marks around it. Name the topic the scholar answers or teaches.
- "description": 2 to 3 sentences that tell a viewer what the scholar explains in this clip and why it is worth
  watching. Faithful to the transcript: add no claims, rulings, hadith or verses that are not in it. No hashtags,
  no emoji.
Keep Islamic terms the way the transcript writes them (Allah, the Prophet ﷺ, etc.).
Reply with only a JSON object: {"title": "...", "description": "..."}"""


@app.post("/api/jobs/{job_id}/share-text")
def share_text(job_id: str):
    """Title and description for a social post, written by Claude (Sonnet) from the dubbed English. Saved on the job
    so it shows again next time; calling this again writes a new one."""
    job = get_job(job_id)
    s = Settings.load()
    speech = " ".join(checks.spoken(u.get("en")) for u in job.units if (u.get("en") or "").strip())
    if not speech:
        raise HTTPException(400, "Translate this language before writing its title and description.")
    model = "claude-sonnet-5-5" if s.anthropic_api_key else (s.proof_model or s.llm_model)
    source_name, target_name = pipeline.DIRECTIONS[pipeline.direction(job)]
    if pipeline.direction(job) == "ar-pt":
        target_name = "Brazilian Portuguese"
    prompt = (SHARE_PROMPT.replace("short dubbed Islamic talks (Arabic scholars dubbed into English)",
                                  f"short Islamic talks dubbed from {source_name} into {target_name}")
              .replace("From the English transcript", f"From the {target_name} transcript")
              + f"\nWrite the title and the description in {target_name}.")
    try:
        text = ChatLLM.for_settings(s).chat(model, prompt, f"Transcript:\n{speech}", max_tokens=1000)
        text = re.sub(r"<think>.*?</think>", "", text, flags=re.S)
        out = json.loads(text[text.index("{"): text.rindex("}") + 1])
    except (ValueError, RuntimeError) as e:
        raise HTTPException(502, f"Couldn't write the title: {e}")
    job.data["share"] = {"title": str(out.get("title", "")).strip().strip('"'),
                         "description": str(out.get("description", "")).strip(), "model": model}
    job.save()
    return job.data["share"]


@app.put("/api/jobs/{job_id}/share-text")
@preserve_publishing_output
def save_share_text(job_id: str, body: dict = Body(...)):
    """Save edits to this language's metadata without making a model request."""
    job = get_job(job_id)
    if body.get("direction") != pipeline.direction(job):
        raise HTTPException(409, "The open language changed. Reopen this language before saving its title.")
    task = tasks.get(job_id)
    if task and task.state in ("queued", "running"):
        raise HTTPException(409, "Wait for this video's current task before editing its title.")
    title, description = body.get("title"), body.get("description")
    if not isinstance(title, str) or len(title.strip()) > 140:
        raise HTTPException(400, "The title must be no longer than 140 characters.")
    if not isinstance(description, str) or len(description.strip()) > 10000:
        raise HTTPException(400, "The description must be no longer than 10,000 characters.")
    job.data["share"] = {**(job.data.get("share") or {}), "title": title.strip(),
                         "description": description.strip()}
    job.save()
    return job.data["share"]


@app.put("/api/jobs/{job_id}/direction")
@preserve_publishing_output
def set_direction(job_id: str, body: dict = Body(...)):
    """Open (or add) another dub language of this video. Same spoken language (Arabic -> English / French):
    each language keeps its own lines, voices, history and output/<lang>/ folder, sharing the transcript. A different
    spoken language (Arabic <-> English) takes effect on the next run from Transcribe."""
    job = get_job(job_id)
    d = body.get("direction")
    if d not in pipeline.DIRECTIONS:
        raise HTTPException(400, "unknown direction")
    t = tasks.get(job_id)
    if t and t.state in ("queued", "running"):
        raise HTTPException(409, "This video is running; switch language when it has finished.")
    if job.units and d.split("-")[0] == pipeline.direction(job).split("-")[0]:
        added = tracks.switch(job, d)
    else:
        job.data["direction"], added = d, False
        job.save()
    return {"direction": d, "added": added}


@app.post("/api/jobs/{job_id}/reveal")
def reveal(job_id: str, body: dict = Body(...)):
    """Open the folder of one of the job's output files in Explorer, with the file selected."""
    job = get_job(job_id)
    rel = str(body.get("path", ""))
    final = [f.relative_to(job.dir).as_posix() for f in render.final_files(job)]
    if rel not in job.data.get("outputs", []) and rel not in final:
        raise HTTPException(400, "unknown output file")
    f = (job.dir / rel).resolve()
    if os.name == "nt":
        subprocess.Popen(["explorer", "/select,", str(f)])
    else:
        subprocess.Popen(["open" if sys.platform == "darwin" else "xdg-open", str(f.parent)])
    return {"ok": True}


@app.put("/api/deendub/connection")
def connect_deendub(request: Request, body: dict = Body(...)):
    try:
        deendub.require_local_request(request.headers.get("host"), request.headers.get("origin"), request.client.host if request.client else None)
        return deendub_publisher.connect(body.get("key"))
    except deendub.PublishError as exc:
        raise HTTPException(exc.status, str(exc))


@app.get("/api/jobs/{job_id}/publish-deendub")
def deendub_publish_status(job_id: str, request: Request):
    try:
        deendub.require_local_request(request.headers.get("host"), request.headers.get("origin"),
                                     request.client.host if request.client else None)
        job = get_job(job_id)
        return {**deendub_publisher.status(job_id),
                "available_languages": deendub.publish_languages(job.dir, job.data, WORKSPACE)}
    except deendub.PublishError as exc:
        raise HTTPException(exc.status, str(exc))


@app.post("/api/jobs/{job_id}/publish-deendub")
def deendub_publish(job_id: str, request: Request, body: dict = Body(...)):
    try:
        deendub.require_local_request(request.headers.get("host"), request.headers.get("origin"),
                                     request.client.host if request.client else None)
        with deendub_publisher.lock:
            job = get_job(job_id)
            task = tasks.get(job_id)
            if task and task.state in ("queued", "running"):
                raise HTTPException(409, "Wait for this video's current task to finish before publishing.")
            return deendub_publisher.start(job_id, job.dir, job.data, body)
    except deendub.PublishError as exc:
        raise HTTPException(exc.status, str(exc))


@app.get("/api/jobs/{job_id}/strip")
def short_strip(job_id: str):
    """Thumbnails and waveform of the finished video for the short studio's timeline (made once per render)."""
    job = get_job(job_id)
    try:
        meta = shorts.strip(job)
    except ValueError as e:
        raise HTTPException(400, str(e))
    return {**{k: v for k, v in meta.items() if k != "key"}, "video": f"/files/{job_id}/{meta['video']}",
            "sheets": [f"/files/{job_id}/{p}" for p in meta["sheets"]]}


@app.post("/api/jobs/{job_id}/shorts")
def make_short(job_id: str, body: dict = Body(...)):
    """Cut a part of the finished video into a short of its own (Output tab, "Make a short"): framed, zoomed,
    captioned for its shape, one project per short. Runs as this video's task."""
    job = get_job(job_id)
    t = tasks.get(job_id)
    if t and t.state in ("queued", "running"):
        raise HTTPException(409, "This video is running; wait for it to finish first.")
    try:
        a, b = float(body.get("start")), float(body.get("end"))
    except (TypeError, ValueError):
        raise HTTPException(400, "Set the short's start and end.")
    if not 1.0 <= b - a <= shorts.MAX_SHORT_S:
        raise HTTPException(400, f"A short must be between 1 second and {int(shorts.MAX_SHORT_S // 60)} minutes long.")
    if body.get("aspect") not in (None, "", *shorts.ASPECTS):
        raise HTTPException(400, "Unknown shape.")
    spec = {"start": a, "end": b, "aspect": body.get("aspect") or None, "keys": shorts.clean_keys(body.get("keys")),
            "languages": [d for d in body.get("languages") or [] if d in tracks.languages(job)],
            "end_card": bool(body.get("end_card"))}
    langs = spec["languages"] or [pipeline.direction(job)]
    stages = [("short:cut", "Cut and frame")] + [(f"short:{d}", f"{pipeline.DIRECTIONS[d][1]} short") for d in langs]

    def run(task):
        shorts.make_short(get_job(job_id), spec, task.say, task.on_stage)

    return enqueue(job_id, "short", stages, run).view()


@app.post("/api/jobs/{job_id}/detect-box")
def detect_box(job_id: str):
    job = get_job(job_id)
    box = render.detect_caption_box(job.source)
    job.data["caption_box"], job.data["cover"] = (list(box) if box else None), bool(box)
    job.save()
    return {"caption_box": job.data["caption_box"], "cover": job.data["cover"]}


@app.post("/api/jobs/{job_id}/cancel")
def cancel(job_id: str):
    t = tasks.get(job_id)
    if not t or t.state not in ("queued", "running"):
        raise HTTPException(400, "Nothing is running for this job.")
    t.cancel = True
    if t.state == "queued":
        t.state, t.ended = "cancelled", time.time()
    return t.view()


@app.get("/api/jobs/{job_id}/task")
def read_task(job_id: str):
    t = tasks.get(job_id)
    return t.view() if t else {"state": "idle"}


# ------------------------------------------------------------------ API: Output timeline
@app.get("/api/jobs/{job_id}/timeline")
def read_timeline(job_id: str):
    job = get_job(job_id)
    return timeline.payload(job, lambda p: f"/files/{job.dir.name}/{p.relative_to(job.dir).as_posix()}"
                            + f"?v={int(p.stat().st_mtime)}")


@app.put("/api/jobs/{job_id}/timeline")
def save_timeline(job_id: str, body: dict = Body(...)):
    """The timeline's edits (line mute / delete / trim / move / volume, lane mute / volume / cuts); the next render
    applies them."""
    job = get_job(job_id)
    t = tasks.get(job_id)
    if t and t.state in ("queued", "running") and t.kind != "download":
        raise HTTPException(409, "Wait for this video's current task before editing the timeline.")
    try:
        timeline.save_edits(job, body)
    except (TypeError, ValueError) as e:
        raise HTTPException(400, f"Bad timeline edit: {e}")
    return {"saved": True}


# ------------------------------------------------------------------ API: line edits
@app.put("/api/jobs/{job_id}/lines")
def update_lines(job_id: str, lines: list = Body(...)):
    job = get_job(job_id)
    by_id = {u["id"]: u for u in job.units}
    for row in lines:
        u = by_id.get(int(row["id"]))
        if not u:
            continue
        for k in ("speaker", "ar", "en"):
            if k in row and row[k] is not None:
                u[k] = str(row[k]).strip()
        for k in ("start", "end"):
            if k in row and row[k] is not None:
                u[k] = round(float(row[k]), 2)
    recheck(job)
    return job_full(job)


def _line_ids(job, ids):
    known = {u["id"] for u in job.units}
    ids = {int(i) for i in ids or []} & known
    if not ids:
        raise HTTPException(400, "no such line")
    return ids


@app.post("/api/jobs/{job_id}/lines/split")
def split(job_id: str, body: dict = Body(...)):
    job = get_job(job_id)
    try:
        new = pipeline.split_line(job, int(body["id"]))
    except (ValueError, StopIteration) as e:
        raise HTTPException(400, str(e) or "no such line")
    with gpu:
        pipeline.translate(job, Settings.load(), checks.load_glossary(), lambda m: None, only_ids=new)
    return job_full(get_job(job_id))


@app.post("/api/jobs/{job_id}/lines/merge")
def merge(job_id: str, body: dict = Body(...)):
    job = get_job(job_id)
    try:
        pipeline.merge_with_next(job, int(body["id"]))
    except (ValueError, StopIteration) as e:
        raise HTTPException(400, str(e) or "no such line")
    recheck(job)
    return job_full(job)


@app.post("/api/jobs/{job_id}/lines/{uid}/original")
def toggle_original(job_id: str, uid: int, body: dict = Body(default={})):
    """Play the original audio for this line instead of a dubbed voice (a sung poem, a clip, a nasheed), in every
    language: the line's time span is flagged in the open language, every other language, and the shared source
    lines that new languages start from. Takes effect at the next Dub step (Re-dub / Re-run)."""
    job = get_job(job_id)
    t = tasks.get(job_id)
    if t and t.state in ("queued", "running"):
        raise HTTPException(409, "This video is running; wait for it to finish first.")
    u = next((x for x in job.units if x["id"] == uid), None)
    if not u:
        raise HTTPException(404, "No such line.")
    on = bool(body.get("on", not u.get("use_original")))
    a, b = u["start"], u["end"]
    lists = [job.units, job.data.get("base_units") or []] + [tr.get("units") or [] for tr in (job.data.get("tracks") or {}).values()]
    for units in lists:
        for x in units:
            overlap = min(b, x["end"]) - max(a, x["start"])
            if overlap > 0.5 * max(0.05, x["end"] - x["start"]):      # mostly inside this line's time
                if on:
                    x["use_original"] = True
                else:
                    x.pop("use_original", None)
                x["tts"] = None if units is not lists[1] else x.get("tts")
    job.save()
    return job_full(job)


@app.post("/api/jobs/{job_id}/lines/accept")
def accept(job_id: str, body: dict = Body(...)):
    job = get_job(job_id)
    changed = pipeline.apply_suggestions(job, _line_ids(job, body.get("ids")))
    if changed:
        with gpu:
            pipeline.translate(job, Settings.load(), checks.load_glossary(), lambda m: None, only_ids=set(changed))
    return job_full(get_job(job_id))


@app.post("/api/jobs/{job_id}/lines/use-alt")
def use_alt(job_id: str, body: dict = Body(...)):
    job = get_job(job_id)
    for u in job.units:
        if u["id"] in _line_ids(job, body.get("ids")) and u.get("en_alt"):
            u["en_alt"], u["en"] = u["en"], u["en_alt"]
    recheck(job)
    return job_full(job)


@app.post("/api/jobs/{job_id}/lines/retranslate")
def retranslate(job_id: str, body: dict = Body(...)):
    job = get_job(job_id)
    ids = _line_ids(job, body.get("ids")) if body.get("ids") else None
    with gpu:
        pipeline.translate(job, Settings.load(), checks.load_glossary(), lambda m: None, only_ids=ids)
    return job_full(get_job(job_id))


@app.post("/api/jobs/{job_id}/lines/retranscribe")
def retranscribe_line(job_id: str, body: dict = Body(...)):
    job = get_job(job_id)
    s = runs.settings_with(job.data.get("panel_config"))
    s = pipeline.for_direction(job, s)
    model = body.get("model") or s.whisper_model
    with gpu:
        engines.ensure_speech(s)
        pipeline.retranscribe_line(job, s, int(body["id"]), model)
    return job_full(get_job(job_id))


@app.post("/api/jobs/{job_id}/lines/use-ar")
def use_alternative_arabic(job_id: str, body: dict = Body(...)):
    """Put one of the line's transcripts into the Arabic. The English is now out of date: Re-translate it."""
    job = get_job(job_id)
    u = next(x for x in job.units if x["id"] == int(body["id"]))
    u["ar"] = u["ar_asr"] = u["ar_alts"][int(body["i"])]["text"]     # the transcript itself (step 1)
    u.pop("ar_auto", None)
    recheck(job)
    return job_full(job)


@app.post("/api/jobs/{job_id}/lines/shorten")
def shorten(job_id: str, body: dict = Body(...)):
    job = get_job(job_id)
    ids = _line_ids(job, body.get("ids")) if body.get("ids") else set(pipeline.too_long_ids(job))
    if ids:
        with gpu:
            pipeline.shorten(job, Settings.load(), ids, glossary=checks.load_glossary())
        recheck(job)
    return job_full(get_job(job_id))


@app.post("/api/jobs/{job_id}/lines/undo-auto")
def undo_auto(job_id: str, body: dict = Body(...)):
    """Put back what was there before the model's automatic decision (which = 'ar' or 'en')."""
    job = get_job(job_id)
    which = body.get("which", "en")
    for u in job.units:
        if u["id"] in _line_ids(job, body.get("ids")):
            a = u.get(f"{which}_auto")
            if a and a.get("from"):
                u[which] = a["from"]
                u.pop(f"{which}_auto", None)
    recheck(job)
    return job_full(job)


@app.post("/api/jobs/{job_id}/lines/undo-shorten")
def undo_shorten(job_id: str, body: dict = Body(...)):
    job = get_job(job_id)
    for u in job.units:
        if u["id"] in _line_ids(job, body.get("ids")) and u.get("en_before_shorten"):
            u["en"] = u.pop("en_before_shorten")
    recheck(job)
    return job_full(job)


@app.post("/api/jobs/{job_id}/lines/preview")
def preview_voice(job_id: str, body: dict = Body(...)):
    job = get_job(job_id)
    u = next((x for x in job.units if x["id"] == int(body["id"])), None)
    if not u or not u["en"].strip():
        raise HTTPException(400, "That line has no English yet.")
    s = runs.settings_with(job.data.get("panel_config"))      # preview with what the Experiment panel shows
    s = pipeline.for_direction(job, s)
    v = next(iter(s.voices.values()))         # one voice setting serves every speaker
    with gpu:
        engines.ensure_speech(s)
        data = pipeline.Voicer(job, s).line(u, v=v)
    name = f"preview_{u['id']}_{int(time.time())}.wav"
    for old in job.dir.glob("work/preview_*.wav"):
        old.unlink(missing_ok=True)
    job.path("work", name).write_bytes(data)
    return {"url": f"/files/{job_id}/work/{name}"}


@app.post("/api/jobs/{job_id}/lines/{uid}/revoice")
def revoice(job_id: str, uid: int):
    """Voice one line again (new seeds, checked against the speaker's voice) with the settings of the dub the job
    has now. The video needs a re-render to include it."""
    job = get_job(job_id)
    t = tasks.get(job_id)
    if t and t.state in ("queued", "running"):
        raise HTTPException(409, "This job is running; wait for it to finish first.")
    u = next((x for x in job.units if x["id"] == uid), None)
    if not u or not (u.get("en") or "").strip():
        raise HTTPException(400, "That line has no English to voice.")
    active = next((r for r in job.data.get("runs", []) if r["id"] == job.data.get("active_run")), None)
    s = runs.settings_with(job.data.get("panel_config") or (active or {}).get("config"))
    s = pipeline.for_direction(job, s)
    with gpu:
        engines.ensure_speech(s)
        tts = pipeline.revoice_line(job, s, uid)
    return {"tts": f"/files/{job_id}/{tts['wav']}", "sim": tts.get("sim")}


@app.post("/api/voices/preview")
def preview_stock_voice(body: dict = Body(...)):
    s = Settings.load()
    text = body.get("text") or "In the name of Allah, the Most Merciful. This is how this voice sounds."
    with gpu:
        data = SpeechWorker(s.speech_url).tts(text, engine="kokoro", voice=body.get("voice"),
                                              speed=float(body.get("speed", 1.0)))
    d = WORKSPACE / "_voice_previews"
    d.mkdir(parents=True, exist_ok=True)
    name = f"{re.sub(r'[^a-z_]', '', body.get('voice', 'v'))}_{int(time.time())}.wav"
    (d / name).write_bytes(data)
    return {"url": f"/files/_voice_previews/{name}"}


# ------------------------------------------------------------------ API: dub / render
# ------------------------------------------------------------------ API: runs (regenerate with other settings, keep all)
STEPS = pipeline.STEPS                       # transcribe, proofread, translate, voice (= dub)


@preserve_publishing_output
def start_run(job_id, kind, overrides=None, download_url=None, through=None):
    """kind: one step (transcribe / proofread / translate / voice), "full" (all four), "render", or "captions"
    (burn the captions again on the last video, its sound kept as it is).
    through: the last step to run (default: the step itself, or every step for "full")."""
    if kind not in STEPS + ["full", "render", "captions"]:
        raise HTTPException(400, "unknown run kind")
    job = get_job(job_id)
    t = tasks.get(job_id)
    if t and t.state in ("queued", "running"):
        raise HTTPException(409, "This job is already running; wait for it or cancel it first.")
    if kind in ("proofread", "translate", "voice", "render", "captions") and not job.units:
        raise HTTPException(400, "Transcribe this video first (step 1).")
    first = "transcribe" if kind == "full" else kind
    last = through or ("voice" if kind == "full" else kind)
    if kind == "captions" and not render.last_video(job):
        raise HTTPException(400, "There is no finished video yet: create the video first.")
    steps = [] if kind in ("render", "captions") else STEPS[STEPS.index(first): STEPS.index(last) + 1]
    if "voice" in steps and "translate" not in steps and not any((u.get("en") or "").strip() for u in job.units):
        raise HTTPException(400, "This language has no translation yet: run step 3, Translate, first.")
    if kind == "render" and not any(u.get("tts") for u in job.units):
        raise HTTPException(400, "Nothing voiced yet: run step 4, Dub, first.")
    try:
        shared = runs.project_settings(job, overrides, [pipeline.direction(job)] if "voice" in steps else None)
        s = pipeline.for_direction(job, shared, validate_voices="voice" in steps)
    except (ValueError, TypeError) as e:
        raise HTTPException(400, str(e))
    if "translate" not in steps:       # Re-voice keeps all text: no rewriting lines to fit the speaker's time
        s.fit_lengths = False
    runs.set_project_config(job, runs.project_config_of(shared))
    runs.ensure_working_archive(job, shared)
    r = runs.new_run(job, kind if len(steps) <= 1 else "full" if steps == STEPS else f"{first}+", runs.project_config_of(shared))
    if len(steps) > 1 and steps != STEPS:
        r["kind_label"] = " → ".join(runs.KINDS[x] for x in steps)
        job.save()
    rid = r["id"]
    pause = steps and steps[-1] != "voice"

    def run(t: Task):
        j = get_job(job_id)
        rr = runs.get_run(j, rid)
        rr["status"] = "running"
        j.save()
        t.say(f"Run #{rid}: {rr['kind_label']} · {rr['label']}")
        try:
            if download_url:
                t.on_stage("download", 0.0)
                download(job_id, download_url, t)
                j = get_job(job_id)
            if set(steps) & {"transcribe", "voice"} or "translate" in steps:
                engines.ensure_speech(s)
            for step in steps:
                j = get_job(job_id)
                if step == "transcribe":
                    set_stage(j, "preparing")
                    pipeline.transcribe(j, s, t.say, t.on_stage)
                elif step == "proofread":
                    set_stage(j, "preparing")
                    pipeline.proofread(j, s, t.say, t.on_stage)
                elif step == "translate":
                    set_stage(j, "preparing")
                    pipeline.translate_step(j, s, t.say, t.on_stage)
                else:
                    set_stage(j, "dubbing")
                    pipeline.dub(j, s, t.say, t.on_stage)
            j = get_job(job_id)
            if kind == "render":
                t.on_stage("mix")
                pipeline.ensure_background(j, s, t.say)
                units, duration, tail = pipeline.build_track(j, s)
                t.on_stage("render")
                outs = render.render(j, s, units, duration, tail)
                j.data["outputs"] = [p.relative_to(j.dir).as_posix() for p in outs]
                j.data["stage"] = "done"
                j.save()
            elif kind == "captions":
                t.on_stage("render")
                # the lines the last render captioned; a render older than this feature places them again
                units, duration, tail = render.caption_inputs(j) or pipeline.build_track(j, s)
                outs = render.recaption(j, s, units, duration, tail)
                j = get_job(job_id)
                j.data["outputs"] = [p.relative_to(j.dir).as_posix() for p in outs]
                j.data["stage"] = "done"
                j.save()
            elif pause:
                set_stage(j, "review")
                t.say(f"Done: check step {STEPS.index(steps[-1]) + 1}, then run the next step.")
            j = get_job(job_id)
            rr = runs.get_run(j, rid)
            rr["status"], rr["finished"] = "done", runs._now()
            rr["timings"] = step_times(t)
            runs.snapshot(j, rr)
            if pause:
                rr["outputs"] = []      # text only so far; the video still on disk belongs to an earlier run
                j.save()
            t.say(f"Run #{rid} saved. Earlier runs are kept in the history.")
        except BaseException:
            j = get_job(job_id)
            rr = runs.get_run(j, rid)
            rr["status"] = "cancelled" if t.cancel else "error"
            j.save()
            raise

    keep = {k for st in steps if st != "voice" for k in pipeline.STEP_STAGES[st]}
    stages = [x for x in pipeline.prepare_stages(s, job) if x[0] in keep]
    if "voice" in steps:
        stages += pipeline.DUB_STAGES
    if kind == "render":
        stages = pipeline.DUB_STAGES[1:]
    if kind == "captions":
        stages = [("render", "Burn captions")]
    if download_url:
        stages = [("download", "Download video")] + stages
    return enqueue(job_id, kind, stages, run).view()


def start_new_job(job_id, download_url=None):
    """Download/preview only: every new source waits for shared options and selected languages."""
    job = get_job(job_id)
    if not job.data.get("panel_config"):
        try:
            last = json.loads(LAST_PANEL.read_text(encoding="utf-8")) if LAST_PANEL.exists() else {}
        except (OSError, ValueError):
            last = {}
        runs.set_project_config(job, last)
    job.data.setdefault("selected_languages", [pipeline.direction(job)])
    job.save()
    if download_url:
        def run(t: Task):
            t.on_stage("download", 0.0)
            download(job_id, download_url, t)
            set_stage(get_job(job_id), "ready")
            t.say("Downloaded. Choose your shared settings and languages, then press Create selected dubs.")
        return enqueue(job_id, "download", [("download", "Download video")], run).view()
    set_stage(get_job(job_id), "ready")
    return {"state": "idle"}


def selected_directions(job, values):
    """Validate a selection without switching the current output or creating tracks."""
    if not isinstance(values, list) or not values or len(values) > len(pipeline.DIRECTIONS):
        raise HTTPException(400, "Select at least one target language.")
    source = pipeline.direction(job).split("-")[0]
    selected = []
    for value in values:
        if not isinstance(value, str) or value not in pipeline.DIRECTIONS or value.split("-")[0] != source:
            raise HTTPException(400, "Choose supported target languages for this video's source language.")
        if value in selected:
            raise HTTPException(400, "Each target language can only be selected once.")
        selected.append(value)
    return selected


@app.put("/api/jobs/{job_id}/languages")
@preserve_publishing_output
def save_languages(job_id: str, body: dict = Body(...)):
    job = get_job(job_id)
    task = tasks.get(job_id)
    if task and task.state in ("queued", "running") and task.kind != "download":
        raise HTTPException(409, "Wait for this video's current task before changing its languages.")
    job.data["selected_languages"] = [] if body.get("languages") == [] else selected_directions(job, body.get("languages"))
    job.save()
    return {"selected_languages": job.data["selected_languages"]}


@preserve_publishing_output
def start_language_batch(job_id, languages, overrides=None, kind="create", through=None):
    """Run only the checked tracks, sharing source analysis and an immutable preset."""
    job = get_job(job_id)
    task = tasks.get(job_id)
    if task and task.state in ("queued", "running"):
        raise HTTPException(409, "This video is already running; wait for it or cancel it first.")
    selected = selected_directions(job, languages)
    if kind not in STEPS + ["create", "full", "render"]:
        raise HTTPException(400, "Unknown re-run option.")
    if kind in ("create", "full"):
        steps = list(STEPS)
    elif kind == "render":
        steps = []
    else:
        last = through or kind
        if last not in STEPS or STEPS.index(last) < STEPS.index(kind):
            raise HTTPException(400, "Choose an end stage at or after the starting stage.")
        steps = STEPS[STEPS.index(kind):STEPS.index(last) + 1]
    if kind == "create" and (job.data.get("base_units") or job.units):
        steps = [step for step in steps if step not in ("transcribe", "proofread")]
    shared_steps = [step for step in steps if step in ("transcribe", "proofread")]
    target_steps = [step for step in steps if step in ("translate", "voice")]
    needs_voice = "voice" in target_steps
    snapshots = {**(job.data.get("tracks") or {}), pipeline.direction(job): job.data}
    if kind != "create":
        for d in selected:
            if d not in snapshots:
                raise HTTPException(400, "Choose existing language tracks to re-run.")
            units = snapshots[d].get("units") or []
            if "transcribe" not in steps and not units:
                raise HTTPException(400, f"Transcribe {pipeline.DIRECTIONS[d][1]} first.")
            if needs_voice and "translate" not in steps and not any((u.get("en") or "").strip() for u in units):
                raise HTTPException(400, f"Translate {pipeline.DIRECTIONS[d][1]} before re-voicing it.")
            if kind == "render" and not any(u.get("tts") for u in units):
                raise HTTPException(400, f"Create voices for {pipeline.DIRECTIONS[d][1]} before re-rendering it.")
            if kind == "render" and any(not isinstance(u["tts"], dict) or not u["tts"].get("wav")
                                         or job.dir.resolve() not in (job.dir / u["tts"]["wav"]).resolve().parents
                                         or not (job.dir / u["tts"]["wav"]).is_file()
                                         for u in units if u.get("tts")):
                raise HTTPException(400, f"Some saved {pipeline.DIRECTIONS[d][1]} audio is missing. Re-voice it first.")
    try:
        shared = runs.project_settings(job, overrides, selected if needs_voice else None)
        config = runs.project_config_of(shared)
        adapted = {}
        for d in selected:
            target_job = copy.copy(job)
            target_job.data = dict(job.data, direction=d)
            adapted[d] = pipeline.for_direction(target_job, shared, validate_voices=needs_voice)
            if "translate" not in steps:   # Re-voice keeps all text: no rewriting lines to fit the speaker's time
                adapted[d].fit_lengths = False
    except (ValueError, TypeError) as e:
        raise HTTPException(400, str(e))
    if not job.data.get("source") and not job.data.get("source_url"):
        raise HTTPException(400, "Add a source video before creating dubs.")
    runs.set_project_config(job, config)
    if kind == "create":
        job.data["selected_languages"] = list(selected)
        job.save()
    LAST_PANEL.parent.mkdir(parents=True, exist_ok=True)
    LAST_PANEL.write_text(json.dumps(config, ensure_ascii=False), encoding="utf-8")
    first_settings = adapted[selected[0]]
    download_url = job.data.get("source_url") if not job.data.get("source") else None
    source_keys = {key for step in shared_steps for key in pipeline.STEP_STAGES[step]}
    stages = ([("download", "Download video")] if download_url else [])
    stages += [(key, label) for key, label in pipeline.prepare_stages(first_settings, job) if key in source_keys]
    for d in selected:
        target_stages = [(key, label) for key, label in pipeline.prepare_stages(adapted[d])
                         if "translate" in target_steps and key in pipeline.STEP_STAGES["translate"]]
        if needs_voice:
            target_stages += pipeline.DUB_STAGES
        elif kind == "render":
            target_stages += pipeline.DUB_STAGES[1:]
        stages += [(f"{d}:{key}", f"{pipeline.DIRECTIONS[d][1]} · {label}") for key, label in target_stages]

    def run(t: Task):
        completed, errors, preserved, before_tracks = [], [], {}, {}
        source_finished = False
        original_job = get_job(job_id)
        original_direction = pipeline.direction(original_job)
        source_state = {key: copy.deepcopy(original_job.data[key]) for key in ("base_units", "asr_model", "second_model")
                        if key in original_job.data}
        source_steps = {key: copy.deepcopy(value) for key, value in (original_job.data.get("steps") or {}).items()
                        if key not in tracks.LANG_STEPS}
        try:
            t.say(f"Working on {len(selected)} selected language(s) with one shared preset.")
            if download_url:
                t.on_stage("download", 0.0)
                download(job_id, download_url, t)
            # Archive BEFORE shared source work; unselected tracks are never changed.
            for d in selected:
                t.say(f"Preserving previous {pipeline.DIRECTIONS[d][1]} output…")
                j = get_job(job_id)
                tracks.switch(j, d)
                runs.ensure_working_archive(j, shared)
                preserved[d] = (j.data.get("active_run"), copy.deepcopy(j.data.get("share")))
                before_tracks[d] = {key: copy.deepcopy(j.data.get(key)) for key in tracks.TRACK_KEYS}
            j = get_job(job_id)
            tracks.switch(j, selected[0])
            if "transcribe" in steps or target_steps:
                engines.ensure_speech(first_settings)
            if shared_steps:
                if "transcribe" not in shared_steps:
                    j.data["units"] = copy.deepcopy(j.data.get("base_units") or tracks.source_lines(j.units))
                    j.save()
                for step in shared_steps:
                    j = get_job(job_id)
                    set_stage(j, "preparing")
                    getattr(pipeline, step)(j, first_settings, t.say, t.on_stage)
            j = get_job(job_id)
            if not j.data.get("base_units"):
                tracks.remember_source(j)
                j.save()
            base_units = copy.deepcopy(j.data.get("base_units") or [])
            if not base_units:
                raise RuntimeError("No source speech was found. Check the source transcript before dubbing.")
            source_finished = True
            for d in selected:
                t.say(f"Starting {pipeline.DIRECTIONS[d][1]}…")
                j = get_job(job_id)
                tracks.switch(j, d)
                previous_run, previous_share = preserved[d]
                record_kind = "full" if kind == "create" else f"{kind}+" if len(steps) > 1 and kind != "full" else kind
                record = runs.new_run(j, record_kind, config)
                rid = record["id"]
                record["status"] = "running"
                label = " → ".join(runs.KINDS[step] for step in steps) if record_kind.endswith("+") else runs.KINDS.get(record_kind, record_kind)
                record["kind_label"] = f"{pipeline.DIRECTIONS[d][1]} · {label}"
                if kind in ("create", "full") or shared_steps:
                    j.data["units"] = copy.deepcopy(base_units)
                if "translate" in target_steps or shared_steps:
                    j.data.pop("share", None)
                if kind != "render":
                    j.data.pop("flex_plan", None)
                j.data["outputs"] = []
                j.save()
                def on_stage(key, frac=None):
                    t.on_stage(f"{d}:{key}", frac)
                try:
                    for step in target_steps:
                        j = get_job(job_id)
                        set_stage(j, "dubbing" if step == "voice" else "preparing")
                        fn = pipeline.dub if step == "voice" else pipeline.translate_step
                        fn(j, adapted[d], t.say, on_stage)
                    j = get_job(job_id)
                    if kind == "render":
                        on_stage("mix")
                        pipeline.ensure_background(j, adapted[d], t.say)
                        units, duration, tail = pipeline.build_track(j, adapted[d])
                        on_stage("render")
                        outputs = render.render(j, adapted[d], units, duration, tail)
                        j.data["outputs"] = [p.relative_to(j.dir).as_posix() for p in outputs]
                        j.data["stage"] = "done"
                        j.save()
                    elif not needs_voice:
                        set_stage(j, "review")
                    record = runs.get_run(j, rid)
                    record.update(status="done", finished=runs._now(), timings=step_times(t, f"{d}:"))
                    runs.snapshot(j, record)
                    # The next stage normally closes the current one, but this
                    # language may be last in a partially failed batch. Finish
                    # its stages now so the batch summary cannot mark its saved
                    # render as the error that happened in another language.
                    finished_at = time.time()
                    for st in t.stages:
                        if st["key"].startswith(f"{d}:") and st["status"] in ("pending", "running"):
                            st.update(status="done", frac=1.0, ended=st["ended"] or finished_at,
                                      started=st["started"] or finished_at)
                    completed.append(d)
                    t.say(f"{pipeline.DIRECTIONS[d][1]} saved as run #{rid}.")
                except BaseException as e:
                    j = get_job(job_id)
                    record = runs.get_run(j, rid)
                    record.update(status="cancelled" if t.cancel or isinstance(e, Cancelled) else "error",
                                  finished=runs._now(), error=str(e))
                    j.save()
                    if previous_run:
                        runs.activate(j, previous_run)
                        j.data["share"] = previous_share
                        j.save()
                    if t.cancel or isinstance(e, Cancelled) or not isinstance(e, Exception):
                        raise
                    errors.append(f"{pipeline.DIRECTIONS[d][1]}: {e}")
                    for st in t.stages:
                        if st["key"].startswith(f"{d}:"):
                            if st["status"] == "running":
                                st.update(status="error", ended=time.time())
                            elif st["status"] == "pending":
                                st.update(status="skipped", ended=time.time())
                    t.say(f"Could not finish {pipeline.DIRECTIONS[d][1]}: {e}. Continuing with the next language.")
            if errors:
                raise RuntimeError(f"{len(completed)} of {len(selected)} languages finished. " + " | ".join(errors))
        except BaseException:
            if not source_finished:
                for d, (previous_run, previous_share) in preserved.items():
                    j = get_job(job_id)
                    if previous_run:
                        runs.activate(j, previous_run)
                        j.data["share"] = previous_share
                    else:
                        tracks.switch(j, d)
                        for key, value in before_tracks[d].items():
                            if value is None:
                                j.data.pop(key, None)
                            else:
                                j.data[key] = copy.deepcopy(value)
                    j.save()
                if shared_steps:
                    j = get_job(job_id)
                    for key in ("base_units", "asr_model", "second_model"):
                        if key in source_state:
                            j.data[key] = source_state[key]
                        else:
                            j.data.pop(key, None)
                    language_steps = {key: value for key, value in (j.data.get("steps") or {}).items()
                                      if key in tracks.LANG_STEPS}
                    j.data["steps"] = {**source_steps, **language_steps}
                    j.save()
            raise
        finally:
            j = get_job(job_id)
            tracks.switch(j, completed[0] if completed else original_direction)

    return enqueue(job_id, "languages", stages, run).view()


@app.post("/api/jobs/{job_id}/dub-languages")
def create_language_dubs(job_id: str, body: dict = Body(...)):
    return start_language_batch(job_id, body.get("languages"), body.get("config") or {})


@app.post("/api/jobs/{job_id}/rerun-languages")
def rerun_language_dubs(job_id: str, body: dict = Body(...)):
    return start_language_batch(job_id, body.get("languages"), body.get("config") or {},
                                kind=body.get("kind", "voice"), through=body.get("through"))


@app.post("/api/jobs/{job_id}/runs")
def create_run(job_id: str, body: dict = Body(...)):
    job = get_job(job_id)
    url = job.data.get("source_url") if not job.data.get("source") else None     # link not downloaded yet
    return start_run(job_id, body.get("kind", "voice"), body.get("config") or {}, download_url=url,
                     through=body.get("through"))


LAST_PANEL = WORKSPACE / "_last_panel.json"


@app.put("/api/jobs/{job_id}/panel")
@preserve_publishing_output
def save_panel(job_id: str, body: dict = Body(...)):
    """Remember the Experiment panel's choices for this job, and as the starting point for the next job."""
    job = get_job(job_id)
    task = tasks.get(job_id)
    if task and task.state in ("queued", "running") and task.kind != "download":
        raise HTTPException(409, "Wait for this video's current task before changing its preset.")
    try:
        cfg = runs.set_project_config(job, body.get("config") or {})
    except (TypeError, ValueError) as e:
        raise HTTPException(400, str(e))
    LAST_PANEL.parent.mkdir(parents=True, exist_ok=True)
    LAST_PANEL.write_text(json.dumps(cfg, ensure_ascii=False), encoding="utf-8")
    return {"saved": True}


@app.post("/api/jobs/{job_id}/runs/{rid}/activate")
@preserve_publishing_output
def activate_run(job_id: str, rid: int):
    job = get_job(job_id)
    t = tasks.get(job_id)
    if t and t.state in ("queued", "running"):
        raise HTTPException(409, "Wait for the current run to finish first.")
    try:
        runs.activate(job, rid)
    except KeyError as e:
        raise HTTPException(404, str(e))
    return job_full(job)


@app.patch("/api/jobs/{job_id}/runs/{rid}")
def edit_run(job_id: str, rid: int, body: dict = Body(...)):
    job = get_job(job_id)
    r = runs.get_run(job, rid)
    for k in ("note", "star"):
        if k in body:
            r[k] = body[k]
    job.save()
    return job_full(job)


@app.delete("/api/jobs/{job_id}/runs/{rid}")
@preserve_publishing_output
def delete_run(job_id: str, rid: int):
    job = get_job(job_id)
    runs.delete(job, rid)
    return job_full(job)


@app.post("/api/nasheeds")
def upload_nasheed(file: UploadFile = File(...)):
    try:
        name = nasheeds.save_track(file.file, file.filename, render.NASHEEDS)
    except ValueError as error:
        raise HTTPException(400, str(error)) from error
    except RuntimeError as error:
        raise HTTPException(503, str(error)) from error
    finally:
        file.file.close()
    return {"name": name, "nasheeds": render.nasheed_beds()}


@app.get("/api/nasheeds/{name}")
def nasheed_file(name: str):
    """One background nasheed, to preview it next to its name in the Output settings."""
    if name not in render.nasheed_beds():
        raise HTTPException(404, "no such nasheed")
    return FileResponse(render.NASHEEDS / name)


@app.get("/api/run-options")
def run_options():
    s = Settings.load()
    from dubber import subscriptions
    try:
        llms = ChatLLM.for_settings(s).models()
    except Exception:  # noqa: BLE001
        llms = []
    try:
        h = SpeechWorker(s.speech_url).health()
    except Exception:  # noqa: BLE001
        h = {}
    names = ["large-v3", "large-v3-turbo", "large-v2", "medium", "small"] if h.get("asr_switchable") else \
        [h.get("asr_model") or s.whisper_model]
    whisper = [{"id": n, "label": f"Whisper {n}"} for n in names]
    extra = {
        "cohere": {"id": "cohere:CohereLabs/cohere-transcribe-arabic-07-2026", "label": "Cohere Transcribe Arabic 2B · Apache-2.0"},
        "nemo": {"id": "nemo:NAMAA-Space/EgypTalk-ASR-v2", "label": "EgypTalk-ASR-v2 (NeMo, Egyptian) · CC-BY-4.0"},
        "seamless": {"id": "seamless:facebook/seamless-m4t-v2-large", "label": "SeamlessM4T v2 Large · non-commercial, test only"},
        "audar": {"id": "audar:audarai/Audar-ASR-V1-Turbo", "label": "Audar-ASR-V1-Turbo 2.3B · #1 Arabic leaderboard"},
        "voxtral": {"id": "voxtral:mistralai/Voxtral-Mini-4B-Realtime-Arabic", "label": "Voxtral Mini 4B Realtime Arabic (Mistral) · dialects"},
    }
    whisper += [extra[k] for k in ("cohere", "audar", "voxtral", "nemo", "seamless") if k in (h.get("asr_addons") or [])]
    if engines.fish_key(s):
        whisper.append({"id": "fish:transcribe-1-pro", "label": "Fish Audio transcribe-1-pro · paid API, $0.36 / audio hour"})
    return {"whisper": whisper, "whisper_switchable": bool(h.get("asr_switchable")), "llm": llms,
            "llm_labels": subscriptions.catalog(),
            "nasheeds": render.nasheed_beds(),
            "voices": [{"id": v, "label": label} for v, label in KOKORO_VOICES], "tts_engines": [e for e in VOICE_ENGINES if engines.sidecar_installed(e, s)] or [e for e in VOICE_ENGINES if e != "boson"],
            "defaults": runs.config_of(s),
            "last_panel": json.loads(LAST_PANEL.read_text(encoding="utf-8")) if LAST_PANEL.exists() else None}


# The older one-click buttons now simply create runs with the current settings.
@app.post("/api/jobs/{job_id}/dub")
def start_dub(job_id: str):
    return start_run(job_id, "voice")


@app.post("/api/jobs/{job_id}/rerender")
def start_rerender(job_id: str):
    return start_run(job_id, "render")




# ------------------------------------------------------------------ files + page
@app.get("/files/{job_id}/{path:path}")
def files(job_id: str, path: str):
    if not re.fullmatch(r"[A-Za-z0-9_\-]+", job_id):
        raise HTTPException(400, "bad id")
    base = (WORKSPACE / job_id).resolve()
    f = (base / path).resolve()
    if base not in f.parents or not f.is_file():
        raise HTTPException(404, "not found")
    return PreviewFileResponse(f)


@app.get("/")
def index():
    # Version the asset URLs by file time so browsers always pick up a new app.js / app.css.
    v = int(max((STATIC / f).stat().st_mtime for f in ("app.js", "app.css", "i18n.js", "index.html", "timeline.js", "shortstudio.js")))
    html = (STATIC / "index.html").read_text(encoding="utf-8").replace("{{v}}", str(v)).replace("{{pledge_launch}}", PLEDGE_LAUNCH)
    return HTMLResponse(html, headers={"Cache-Control": "no-store"})


app.mount("/static", StaticFiles(directory=STATIC), name="static")


@app.exception_handler(Exception)
async def errors(request, exc):
    return JSONResponse({"detail": f"{type(exc).__name__}: {exc}"}, status_code=500)


if __name__ == "__main__":
    # Redirected Windows consoles otherwise use a legacy code page. A diagnostic containing
    # Urdu/Arabic must not turn a voice-preview request into a UnicodeEncodeError.
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="backslashreplace")
    host = os.environ.get("DUB_HOST", "127.0.0.1")
    port = int(os.environ.get("DUB_PORT", "7860"))
    if not os.environ.get("DUB_NO_BROWSER"):
        threading.Timer(1.5, lambda: __import__("webbrowser").open(f"http://127.0.0.1:{port}")).start()
    threading.Thread(target=engines.ensure_speech, daemon=True).start()   # warm up the built-in engine if used
    print(f"Islamic Talk Dubbing is running at http://127.0.0.1:{port}  (Ctrl+C to stop)", flush=True)
    try:
        uvicorn.run(app, host=host, port=port, log_level="warning")
    finally:
        engines.stop_speech()
