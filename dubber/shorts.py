"""Shorts: a part of a finished dub, framed for social video (9:16, 1:1, 16:9) with zoom points, as a project of its
own (its own captions for the new shape, its own title and description, published as its own DeenDub video).

The part is picked on the finished video of the open language, whose timeline differs from the original's when the
video adapts to the dub (flex plan). It is anchored in the ORIGINAL's time: the short's source is the original cut
and framed, and each language gets the matching piece of its own dub track and of its own flex plan, so render()
retimes and captions it exactly as it did the whole video."""
import copy
import datetime
import pathlib
import subprocess

import soundfile as sf

from . import pipeline, render, runs, tracks
from .languages import DIRECTIONS

ASPECTS = {"9:16": 9 / 16, "1:1": 1.0, "16:9": 16 / 9, "4:5": 4 / 5}
MAX_ZOOM = 3.0
MOVE_S = 0.6               # a zoom point is reached this long after its time (eased), or by the next point
MAX_SHORT_S = 600.0


# ------------------------------------------------------------------ time: original <-> dub (flex plan)
def to_dub(plan, s):
    """The dub-timeline time of original time s."""
    if not plan:
        return s
    t = 0.0
    for p in plan:
        if s < p["b"] or p is plan[-1]:
            return t + max(0.0, s - p["a"]) * p["f"] + (p["hold"] if s >= p["b"] else 0.0)
        t += (p["b"] - p["a"]) * p["f"] + p["hold"]
    return t


def to_source(plan, t):
    """The original time shown at dub time t (a held frame maps to its segment's end)."""
    if not plan:
        return t
    d = 0.0
    for p in plan:
        play = (p["b"] - p["a"]) * p["f"]
        if t <= d + play + p["hold"] or p is plan[-1]:
            return p["a"] + min(max(0.0, t - d), play) / p["f"]
        d += play + p["hold"]
    return plan[-1]["b"]


def cut_plan(plan, s0, s1):
    """The flex plan for original time [s0, s1], shifted so s0 is 0: segments cut at the edges keep their factor,
    and a hold only when the segment's end is inside."""
    out = []
    for p in plan or []:
        a, b = max(p["a"], s0), min(p["b"], s1)
        if b - a <= 0.001:
            continue
        out.append({"a": round(a - s0, 3), "b": round(b - s0, 3), "f": p["f"],
                    "hold": p["hold"] if p["b"] <= s1 + 1e-6 else 0.0})
    return out


# ------------------------------------------------------------------ framing
def frame_size(w, h, aspect):
    """The largest crop of a w x h video with the wanted aspect, in even pixels (no upscaling)."""
    ar = ASPECTS.get(aspect)
    if not ar:
        return w - w % 2, h - h % 2
    cw, ch = (round(h * ar), h) if h * ar <= w else (w, round(w / ar))
    return cw - cw % 2, ch - ch % 2


def ease_expr(keys, field, T):
    """An ffmpeg expression in T: each key's value is reached MOVE_S after its time (smoothstep from the one
    before, or by the next key if that comes sooner) and held until the next key."""
    v = [float(k[field]) for k in keys]
    expr = f"{v[0]:.4f}"
    for i in range(1, len(keys)):
        t0 = float(keys[i]["t"])
        d = max(0.05, min(MOVE_S, (float(keys[i + 1]["t"]) - t0) if i + 1 < len(keys) else MOVE_S))
        p = f"clip(({T}-{t0:.3f})/{d:.3f},0,1)"
        move = f"({v[i - 1]:.4f}+({v[i] - v[i - 1]:.4f})*(3*{p}*{p}-2*{p}*{p}*{p}))"
        expr = f"if(lt({T},{t0:.3f}),{expr},if(lt({T},{t0 + d:.3f}),{move},{v[i]:.4f}))"
    return expr


def clean_keys(keys):
    keys = sorted((dict(k) for k in (keys or [])), key=lambda k: float(k.get("t", 0))) or [{"t": 0}]
    for k in keys:
        k["t"] = max(0.0, float(k.get("t", 0)))
        k["zoom"] = min(MAX_ZOOM, max(1.0, float(k.get("zoom", 1))))
        k["x"], k["y"] = (min(1.0, max(0.0, float(k.get(c, 0.5)))) for c in ("x", "y"))
    return keys


def frame_filter(w, h, aspect, keys, fps):
    """ffmpeg filters that crop to the shape around each key's centre (x, y as 0-1 of the frame), then zoom into
    that crop. keys: [{"t": s, "x", "y", "zoom"}] in the clip's own time; one key = a fixed frame."""
    cw, ch = frame_size(w, h, aspect)
    keys = clean_keys(keys)
    x, y = ease_expr(keys, "x", "t"), ease_expr(keys, "y", "t")
    out = f"crop={cw}:{ch}:x='clip(({x})*iw-{cw}/2,0,iw-{cw})':y='clip(({y})*ih-{ch}/2,0,ih-{ch})'"
    if any(k["zoom"] > 1.001 for k in keys):
        # zoompan cuts a window of 1/zoom of the crop around its centre and scales it back to the frame; its clock
        # is the input frame number over the frame rate.
        z = ease_expr(keys, "zoom", f"(in/{fps:.4f})")
        out += (f",scale={cw * 2}:{ch * 2}:flags=lanczos,zoompan=z='{z}':x='iw/2-iw/zoom/2':y='ih/2-ih/zoom/2'"
                f":d=1:s={cw}x{ch}:fps={fps:.4f}")
    return out + ",setsar=1"


# ------------------------------------------------------------------ the short as a project
def _stamp(t):
    t = int(round(t))
    return f"{t // 3600}:{t % 3600 // 60:02d}:{t % 60:02d}" if t >= 3600 else f"{t // 60}:{t % 60:02d}"


def _new_id(parent):
    n = 1 + sum(1 for x in parent.data.get("shorts") or [])
    while (pipeline.WORKSPACE / f"{parent.dir.name}-s{n}").exists():
        n += 1
    return f"{parent.dir.name}-s{n}"


def _cut_audio(src, dst, a, b):
    info = sf.info(str(src))
    lo, hi = int(max(0.0, a) * info.samplerate), int(max(0.0, b) * info.samplerate)
    data, sr = sf.read(str(src), start=min(lo, info.frames), stop=min(hi, info.frames), dtype="float32")
    sf.write(str(dst), data, sr)


def _settings(parent, overrides=None):
    cfg = dict(parent.data.get("panel_config") or {})
    cfg.update(overrides or {})
    return runs.settings_with(cfg)


def make_short(parent, spec, log=print, on_stage=lambda *a, **k: None):
    """Make the short described by spec and return its project (pipeline.Job).
    spec: start, end (seconds on the open language's finished video), aspect, keys [{t, x, y, zoom}] (t from the
    short's start), languages (directions with a finished video; the open one if empty), end_card (bool)."""
    a, b = float(spec["start"]), float(spec["end"])
    if not 1.0 <= b - a <= MAX_SHORT_S:
        raise ValueError(f"A short must be between 1 second and {int(MAX_SHORT_S // 60)} minutes long.")
    first = parent.data.get("direction") or "ar-en"
    langs = [d for d in (spec.get("languages") or [first]) if d in DIRECTIONS and d in tracks.languages(parent)]
    langs = [first] + [d for d in langs if d != first] if first in langs else langs
    if not langs:
        raise ValueError("Choose a language with a finished video.")
    s = _settings(parent)
    plan0 = parent.data.get("flex_plan") if s.video_flex else None
    s0, s1 = to_source(plan0, a), to_source(plan0, b)
    duration = parent.data.get("duration") or pipeline.duration_of(parent.source)
    s1 = min(s1, duration)
    child_id = _new_id(parent)
    child = pipeline.Job(pipeline.WORKSPACE / child_id)
    child.dir.mkdir(parents=True)
    on_stage("short:cut")
    log(f"Short {_stamp(a)}-{_stamp(b)}: the original from {_stamp(s0)} to {_stamp(s1)}, framed {spec.get('aspect') or 'as it is'}")
    # The original, cut and framed: zoom points are picked on the open language's video, so their times go back
    # to the original's through its flex plan.
    w, h = render.video_size(parent.source)
    fps = render.video_fps(parent.source)
    keys = [dict(k, t=max(0.0, to_source(plan0, a + float(k["t"])) - s0)) for k in (spec.get("keys") or [])]
    vf = frame_filter(w, h, spec.get("aspect"), keys, fps)
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-ss", f"{s0:.3f}", "-t", f"{s1 - s0:.3f}", "-i", str(parent.source),
                    "-vf", vf, *render.video_codec(16, "fast"),
                    "-c:a", "aac", "-b:a", "256k", str(child.path("source.mp4"))], check=True, capture_output=True)
    for name in ("background44.wav", "audio24k.wav", "vocals24k.wav"):
        if (parent.dir / "work" / name).exists():
            _cut_audio(parent.dir / "work" / name, child.path("work", name), s0, s1)
    child.data = {"source": "source.mp4", "created": datetime.datetime.now().strftime("%Y%m%d-%H%M%S"),
                  "original_name": f"{parent.data.get('original_name') or parent.dir.name} · short {_stamp(a)}-{_stamp(b)}",
                  "short_of": {"job": parent.dir.name, "start": round(a, 3), "end": round(b, 3), "direction": first,
                               "source_start": round(s0, 3), "source_end": round(s1, 3), "aspect": spec.get("aspect"),
                               "keys": spec.get("keys") or []},
                  "duration": round(s1 - s0, 3), "panel_config": copy.deepcopy(parent.data.get("panel_config") or {}),
                  "selected_languages": langs, "caption_box": None, "cover": False, "stage": "done", "units": [],
                  "steps": copy.deepcopy(parent.data.get("steps") or {})}
    child.data["panel_config"]["end_card"] = bool(spec.get("end_card"))
    child.save()
    done = {}
    try:
        for d in langs:
            name = DIRECTIONS[d][1]
            on_stage(f"short:{d}")
            log(f"{name}: placing the dub…")
            tracks.switch(parent, d)
            parent.save()
            sd = _settings(parent)
            pipeline.ensure_background(parent, sd, log)
            units, _dur, _tail = pipeline.build_track(parent, sd)
            plan = parent.data.get("flex_plan") if sd.video_flex else None
            da, db = to_dub(plan, s0), to_dub(plan, s1)
            _cut_audio(parent.dir / "work" / "dub_track.wav", child.path("work", "dub_track.wav"), da, db)
            shifted = []
            for u in units:
                end = u.get("dub_end") or u["place"]
                if end <= da + 0.05 or u["place"] >= db - 0.05:
                    continue
                v = copy.deepcopy(u)
                for k in ("place", "dub_end", "place_raw", "dub_end_raw"):
                    if v.get(k) is not None:
                        v[k] = round(v[k] - da, 3)
                v["start"], v["end"] = round(max(0.0, u["start"] - s0), 3), round(max(0.0, u["end"] - s0), 3)
                shifted.append(v)
            child.data.update({"direction": d, "units": [v for v in shifted if not v.get("recitation")], "flex_plan": cut_plan(plan, s0, s1) if plan else None,
                               "share": None, "outputs": []})
            log(f"{name}: rendering the short ({len(shifted)} lines)…")
            sc = _settings(child)
            outs = render.render(child, sc, shifted, (db - da) if plan else (s1 - s0), 0.0)
            child.data["outputs"] = [p.relative_to(child.dir).as_posix() for p in outs]
            done[d] = {k: copy.deepcopy(child.data.get(k)) for k in tracks.TRACK_KEYS}
            done[d]["steps"] = {}
    finally:
        tracks.switch(parent, first)
        parent.data.setdefault("shorts", []).append({"id": child_id, "start": round(a, 3), "end": round(b, 3),
                                                     "aspect": spec.get("aspect"), "languages": list(done)})
        parent.save()
    if not done:
        raise RuntimeError("No language could be rendered.")
    # The open language is the first; the others wait as tracks, as in any project.
    open_d = langs[0] if langs[0] in done else next(iter(done))
    child.data.update(done[open_d])
    child.data["direction"] = open_d
    child.data["tracks"] = {d: t for d, t in done.items() if d != open_d}
    child.data["base_units"] = tracks.source_lines(child.data["units"])
    child.save()
    log(f"Short ready: {child_id} ({', '.join(DIRECTIONS[d][1] for d in done)})")
    return child


# ------------------------------------------------------------------ the short studio's timeline
STRIP_TILE_W = 160
STRIP_COLS = STRIP_ROWS = 10
STRIP_MAX = 400            # at most this many thumbnails, however long the video
PEAKS_PER_S = 10


def strip(job):
    """Thumbnails (sprite sheets of 10 x 10) and a waveform (0-255 peaks, PEAKS_PER_S a second) of the open
    language's finished video, for the short studio's timeline. Made once per render and kept in work/strip."""
    import base64
    import json

    import numpy as np
    outs = [p for p in job.data.get("outputs") or [] if p.lower().endswith(".mp4")]
    outs.sort(key=lambda p: "burned" not in p)
    if not outs:
        raise ValueError("This video has no finished MP4 yet.")
    vid = job.dir / outs[0]
    folder = job.path("work", "strip", pathlib.PurePosixPath(outs[0]).parent.name or "out", "x").parent
    key = f"{outs[0]}:{vid.stat().st_mtime_ns}"
    meta_file = folder / "meta.json"
    if meta_file.exists():
        meta = json.loads(meta_file.read_text(encoding="utf-8"))
        if meta.get("key") == key:
            return meta
    for old in folder.glob("sheet_*.jpg"):
        old.unlink()
    dur = render.video_duration(vid)
    w, h = render.video_size(vid)
    tw, th = STRIP_TILE_W, max(2, round(STRIP_TILE_W * h / w / 2) * 2)
    every = max(2.0, dur / STRIP_MAX)
    # Key frames only: fast on a two-hour video, and near enough for a thumbnail every few seconds.
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-skip_frame", "nokey", "-i", str(vid), "-an",
                    "-vf", f"fps=1/{every:.3f},scale={tw}:{th},tile={STRIP_COLS}x{STRIP_ROWS}", "-fps_mode", "vfr",
                    "-q:v", "5", str(folder / "sheet_%03d.jpg")], check=True, capture_output=True)
    pcm = subprocess.run(["ffmpeg", "-v", "error", "-i", str(vid), "-vn", "-ac", "1", "-ar", "2000", "-f", "s16le", "-"],
                         check=True, capture_output=True).stdout
    a = np.abs(np.frombuffer(pcm, dtype=np.int16).astype(np.float32)) / 32768.0
    n = 2000 // PEAKS_PER_S
    a = a[: len(a) // n * n].reshape(-1, n).max(axis=1) if len(a) >= n else np.zeros(1, np.float32)
    peaks = np.clip(np.sqrt(a) * 255, 0, 255).astype(np.uint8)          # square root: quiet speech still shows
    sheets = sorted(folder.glob("sheet_*.jpg"))
    rel = folder.relative_to(job.dir).as_posix()
    meta = {"key": key, "video": outs[0], "duration": round(dur, 3), "width": w, "height": h, "every": round(every, 3),
            "count": int(np.ceil(dur / every)), "cols": STRIP_COLS, "rows": STRIP_ROWS, "tw": tw, "th": th,
            "sheets": [f"{rel}/{p.name}" for p in sheets], "peaks_per_s": PEAKS_PER_S,
            "peaks": base64.b64encode(peaks.tobytes()).decode()}
    meta_file.write_text(json.dumps(meta), encoding="utf-8")
    return meta
