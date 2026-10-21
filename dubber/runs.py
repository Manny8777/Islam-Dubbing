"""Experiment runs: every regeneration of a job is kept with the settings it used, its lines and its outputs.

A job's working state (job.json units + output/) is whatever run is active. Each finished run is snapshotted to
runs/<n>/ (units.json + output/…), so the user can flip between runs and compare. Runs are only removed on request.
"""
import copy
import datetime
import json
import shutil

from .config import Settings, normalize_voices
from .languages import DIRECTIONS

# Settings a run can override (shown in the run panel).
RUN_FIELDS = ["clean_audio", "clean_background_db", "whisper_model", "beam_size", "vad_filter", "asr_second_pass", "guess_speakers", "stop_at", "pause_ms", "smart_blocks", "tone_from_audio",
              "proof_model", "tashkeel", "proofread_arabic",
              "llm_model", "temperature", "keep_dhikr", "ar_voice_engine", "fr_voice_engine", "es_voice_engine", "ur_voice_engine", "pt_voice_engine", "voices", "clean_reference", "max_speedup", "max_natural_speed", "squeeze_pauses", "fast_retake", "video_flex", "max_video_stretch", "video_shrink", "max_video_shrink", "burn_subtitles",
              "subtitle_languages", "subtitle_style", "deendub_logo", "caption_scale", "original_audio_db", "keep_background", "background_db", "fill_gaps"]
KINDS = {
    "transcribe": "Transcribe",
    "proofread": "Proofread",
    "full": "All steps",
    "translate": "Translate",
    "voice": "Dub",
    "render": "Re-render",
    "original": "Original",
}


def settings_with(overrides):
    s = Settings.load()
    for k, v in (overrides or {}).items():
        if k in RUN_FIELDS and v is not None:
            cur = getattr(s, k)
            if isinstance(cur, bool):
                v = bool(v)
            elif isinstance(cur, int):
                v = int(float(v))
            elif isinstance(cur, float):
                v = float(v)
            setattr(s, k, v)
    s.voices = normalize_voices(s.voices)
    return s


def config_of(s: Settings):
    return {k: copy.deepcopy(getattr(s, k)) for k in RUN_FIELDS}


def label_of(kind, cfg):
    v = cfg.get("voices") or {}
    voices = "/".join(f"{x.get('voice') or x.get('engine')}" for x in v.values())
    asr = str(cfg.get("whisper_model", "?")).split("/")[-1]
    return f"{asr} · {cfg.get('llm_model', '?')} · {voices}"


def _now():
    return datetime.datetime.now().strftime("%Y%m%d-%H%M%S")


def runs(job):
    return job.data.setdefault("runs", [])


def new_run(job, kind, cfg):
    rs = runs(job)
    rid = max([r["id"] for r in rs] or [0]) + 1
    r = {"id": rid, "kind": kind, "kind_label": KINDS.get(kind, kind), "config": cfg, "label": label_of(kind, cfg),
         "created": _now(), "status": "queued", "outputs": [], "note": "", "star": False, "based_on": job.data.get("active_run"),
         "direction": job.data.get("direction", "ar-en")}
    rs.append(r)
    job.save()
    return r


def get_run(job, rid):
    r = next((x for x in runs(job) if x["id"] == int(rid)), None)
    if not r:
        raise KeyError(f"no run {rid}")
    return r


def snapshot(job, r):
    """Copy the job's current lines and outputs into runs/<id>/."""
    current_outputs = job.data.get("outputs", [])
    target = (job.data.get("direction") or "ar-en").split("-")[1]
    if any(rel.replace("\\", "/").startswith(f"output/{target}/") for rel in current_outputs):
        r["subtitle_naming"] = "language"
    elif any(rel.replace("\\", "/").startswith("output/") for rel in current_outputs):
        r["subtitle_naming"] = "logical"
    elif r.get("subtitle_naming") not in {"language", "logical"}:
        source_run = next((other for other in runs(job) if other is not r and
                           set(other.get("outputs", [])) & set(current_outputs)), {})
        r["subtitle_naming"] = source_run.get("subtitle_naming", "logical")
    d = job.dir / "runs" / str(r["id"])
    if d.exists():
        shutil.rmtree(d)
    (d / "output").mkdir(parents=True)
    (d / "units.json").write_text(json.dumps(job.units, ensure_ascii=False, indent=1), encoding="utf-8")
    outs = []
    for rel in job.data.get("outputs", []):
        src = job.dir / rel
        if src.exists():
            shutil.copy2(src, d / "output" / src.name)
            outs.append(f"runs/{r['id']}/output/{src.name}")
    r["outputs"] = outs
    r["lines"] = len(job.units)
    r["translation_model"] = job.data.get("translation_model")
    r["direction"] = job.data.get("direction", "ar-en")
    r["duration"] = job.data.get("duration")
    r["flex_plan"] = copy.deepcopy(job.data.get("flex_plan"))
    job.data["active_run"] = r["id"]
    job.save()


def ensure_base(job, s: Settings):
    """The first time someone experiments on a job that was already dubbed, keep that dub as run 1 ('Original')."""
    if runs(job) or not job.data.get("outputs"):
        return None
    cfg = config_of(s)
    if job.data.get("translation_model"):
        cfg["llm_model"] = job.data["translation_model"]
    cfg["second_model"] = job.data.get("second_model", cfg.get("second_model"))
    r = new_run(job, "original", cfg)
    r["status"] = "done"
    r["note"] = "Settings are approximate: this dub was made before run history existed."
    snapshot(job, r)
    return r


def activate(job, rid):
    r = get_run(job, rid)
    if r.get("direction") and r["direction"] != (job.data.get("direction") or "ar-en"):
        from . import tracks
        tracks.switch(job, r["direction"])       # a run of another language: open that language first
    f = job.dir / "runs" / str(r["id"]) / "units.json"
    if not f.exists():
        raise KeyError(f"run {rid} has no saved lines")
    job.data["units"] = json.loads(f.read_text(encoding="utf-8"))
    job.data["outputs"] = list(r["outputs"])
    job.data["active_run"] = r["id"]
    job.data["translation_model"] = r.get("translation_model") or r["config"].get("llm_model")
    if r.get("direction") in DIRECTIONS:
        job.data["direction"] = r["direction"]
    if r.get("duration") is not None:
        job.data["duration"] = r["duration"]
    if r.get("flex_plan"):
        job.data["flex_plan"] = copy.deepcopy(r["flex_plan"])
    else:
        job.data.pop("flex_plan", None)
    job.data["stage"] = "done" if r["outputs"] else "review"
    job.save()
    return r


def delete(job, rid):
    r = get_run(job, rid)
    shutil.rmtree(job.dir / "runs" / str(r["id"]), ignore_errors=True)
    job.data["runs"] = [x for x in runs(job) if x["id"] != r["id"]]
    if job.data.get("active_run") == r["id"]:
        job.data["active_run"] = None
    job.save()
