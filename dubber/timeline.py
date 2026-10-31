"""The Output tab's timeline: one clip per dubbed line, plus the background and the original audio as lanes.

Edits are kept with the language's track and applied on the next render (build_track and render.render):
  per line   u["clip"] = {"for": <the take's wav>, "mute", "delete", "trim_in", "trim_out", "shift", "db"}
             (only while the line keeps that take: re-voicing a line starts it clean)
  per lane   job.data["lanes"] = {"dub": {"mute", "db"}, "bg": {"mute", "db", "cuts": [[a, b], ...]},
             "orig": {...}, "bed": {...}}  (cuts: stretches of the output timeline where the lane is silent;
             mute None = as the run's settings have it, True / False = muted / unmuted on the timeline)
Every lane is shown even when the run's settings leave it out (muted, then): Background (the separated music and
room sound), Original (the original audio: under the dub at its set level and between the lines, or only between
the lines when the settings leave it out) and Nasheed (the background nasheed chosen in the Output settings).
Times are seconds on the finished video's timeline. A render also leaves what the timeline plays: each line's
fitted take before edits (work/clips/<lang>/<id>.wav) and the other lanes as heard in the mix, before cuts
(work/lanes/<lang>_bg.wav, _orig.wav, _bed.wav), so the page can preview edits before the next render.
"""
import json
import subprocess

LANES = ("dub", "bg", "orig", "bed")
FADE_S = 0.03          # ramp at each cut edge so it doesn't click
PREVIEW_SR = 22050


def lang(job):
    return (job.data.get("direction") or "ar-en").split("-")[1]


def clip_edit(u):
    """The line's edits, if they were made on the take it has now; else {}."""
    c = u.get("clip") or {}
    tts = u.get("tts") or {}
    return c if c and c.get("for") == tts.get("wav") else {}


def lanes(job):
    out = {}
    for k in LANES:
        v = dict((job.data.get("lanes") or {}).get(k) or {})
        if k == "dub":
            v["mute"] = bool(v.get("mute"))
        elif not v.get("set"):     # not set on the timeline (or saved before lanes could be off): a mute still mutes
            v["mute"] = True if v.get("mute") else None
        v["db"] = float(v.get("db") or 0.0)
        if k != "dub":
            v["cuts"] = sorted([float(a), float(b)] for a, b in (v.get("cuts") or []) if float(b) - float(a) > 0.01)
        out[k] = v
    return out


def edit_wav(wav, sr, e):
    """(audio, seconds the start moved) after the line's trim and volume. None when the line is muted or deleted."""
    if e.get("mute") or e.get("delete"):
        return None, 0.0
    a = max(0, int(float(e.get("trim_in") or 0) * sr))
    b = len(wav) - max(0, int(float(e.get("trim_out") or 0) * sr))
    if b - a < sr // 50:
        return None, 0.0
    wav = wav[a:b]
    db = float(e.get("db") or 0.0)
    if abs(db) > 0.01:
        wav = wav * (10 ** (db / 20))
    return wav, a / sr


def cut_gain(cuts):
    """ffmpeg volume expression in t: 0 inside every cut (with short ramps), 1 elsewhere. None without cuts."""
    if not cuts:
        return None
    f = FADE_S
    inside = "+".join(f"clip((t-{a - f:.3f})/{f},0,1)*clip(({b + f:.3f}-t)/{f},0,1)" for a, b in cuts)
    return f"max(0,1-({inside}))"


def save_edits(job, body):
    """Store the timeline's edits from the page: {"clips": {id: {...}}, "lanes": {...}}."""
    by_id = {str(u["id"]): u for u in job.units}
    for cid, e in (body.get("clips") or {}).items():
        u = by_id.get(str(cid))
        if u is None or not u.get("tts"):
            continue
        e = e or {}
        clean = {"for": u["tts"]["wav"]}
        for k in ("mute", "delete"):
            if e.get(k):
                clean[k] = True
        for k, lo, hi in (("trim_in", 0, 600), ("trim_out", 0, 600), ("shift", -600, 600), ("db", -40, 20)):
            v = float(e.get(k) or 0)
            if abs(v) > 0.001:
                clean[k] = round(min(hi, max(lo, v)), 3)
        if len(clean) > 1:
            u["clip"] = clean
        else:
            u.pop("clip", None)
    if "lanes" in body:
        out = {}
        for k in LANES:
            v = (body["lanes"] or {}).get(k) or {}
            mute = bool(v.get("mute")) if k == "dub" else (None if v.get("mute") is None else bool(v["mute"]))
            lane = {"mute": mute, "db": round(min(20.0, max(-40.0, float(v.get("db") or 0))), 1)}
            if k != "dub" and mute is not None:
                lane["set"] = True       # muted or unmuted on the timeline: overrides the run's settings
            if k != "dub":
                lane["cuts"] = sorted([round(float(a), 3), round(float(b), 3)] for a, b in (v.get("cuts") or [])
                                      if float(b) - float(a) > 0.01)
            out[k] = lane
        job.data["lanes"] = out
    job.save()


def lane_stems(job, s, plan, keep_orig, env, music, total, duck=None):
    """Write the background and original lanes as they'd sound in the mix, before cuts and lane levels, at a light
    sample rate for the page's preview. Uses the render's own inputs and retiming, so they line up with the video.
    music: a separated background exists; duck: where the background gives way to the original (the run's gap fill).
    A lane with nothing to play loses its old file."""
    for k, present in (("bg", music), ("orig", keep_orig or env)):
        if not present:
            job.path("work", "lanes", f"{lang(job)}_{k}.wav").unlink(missing_ok=True)
    if not (music or keep_orig or env):
        return
    from .render import flex_filters, video_fps
    flex, src_a, bg_a = "", "0:a", "2:a"
    if plan:
        ins = (["0:a"] if keep_orig or env else []) + (["2:a"] if music else [])
        flex, _, outs = flex_filters(plan, video_fps(job.source), "0:v", ins)
        src_a, bg_a = outs.get("0:a", src_a), outs.get("2:a", bg_a)
    out = job.path("work", "lanes")
    out.mkdir(parents=True, exist_ok=True)
    parts, maps = [], []
    if music:
        dk = f",volume='1-({duck})':eval=frame" if duck else ""
        parts.append(f"[{bg_a}]aresample={PREVIEW_SR},volume={s.background_db}dB{dk},apad=whole_dur={total:.3f}[bgs]")
        maps.append(("[bgs]", out / f"{lang(job)}_bg.wav"))
    if keep_orig or env:
        legs = []
        if keep_orig and env:
            parts.append(f"[{src_a}]asplit=2[oa][ob]")
            a, b = "oa", "ob"
        else:
            a = b = src_a
        if keep_orig:
            parts.append(f"[{a}]aresample={PREVIEW_SR},volume={s.original_audio_db}dB,apad=whole_dur={total:.3f}[o1]")
            legs.append("[o1]")
        if env:
            parts.append(f"[{b}]aresample={PREVIEW_SR},volume='{env}':eval=frame,apad=whole_dur={total:.3f}[o2]")
            legs.append("[o2]")
        parts.append("".join(legs) + (f"amix=inputs={len(legs)}:duration=first:normalize=0[os]" if len(legs) > 1
                                      else "anull[os]"))
        maps.append(("[os]", out / f"{lang(job)}_orig.wav"))
    graph = (flex + ";[vflex]nullsink;" if flex else "") + ";".join(parts)      # the retimed video isn't needed
    gfile = job.path("work", "lanes_graph.txt")
    gfile.write_text(graph, encoding="utf-8")
    cmd = ["ffmpeg", "-v", "error", "-y", "-i", str(job.source)]
    bg_file = job.path("work", "background44.wav")
    cmd += ["-i", str(bg_file), "-i", str(bg_file)] if music else []      # the background is input 2, as in render
    cmd += ["-/filter_complex", gfile.relative_to(job.dir).as_posix()]
    for label, path in maps:
        cmd += ["-map", label, "-t", f"{total:.3f}", "-ac", "1", "-c:a", "pcm_s16le", str(path)]
    subprocess.run(cmd, check=True, cwd=job.dir, capture_output=True)


def payload(job, file_url):
    """What the page needs to draw and play the timeline. file_url(path) -> URL of a file in the job folder."""
    meta = job.data.get("timeline_meta") or {}
    tag = lang(job)
    clips = []
    for u in job.units:
        if not u.get("tts") or u.get("place_raw") is None:
            continue
        wav = job.path("work", "clips", tag, f"{u['id']}.wav")
        clips.append({"id": u["id"], "speaker": u.get("speaker"), "en": u.get("en", ""), "ar": u.get("ar", ""),
                      "start": u.get("start"), "end": u.get("end"),
                      "place": u["place_raw"], "length": round(u["dub_end_raw"] - u["place_raw"], 3),
                      "url": file_url(wav) if wav.exists() else None,
                      "edit": {k: v for k, v in clip_edit(u).items() if k != "for"}})
    stems = {k: job.path("work", "lanes", f"{tag}_{k}.wav") for k in ("bg", "orig", "bed")}
    lane = lanes(job)
    in_run = meta.get("in_run") or {}
    for k, p in stems.items():
        lane[k]["url"] = file_url(p) if p.exists() else None
        lane[k]["in_run"] = bool(in_run.get(k))       # what the run's settings had; the page shows it muted if not
    lane["bed"]["name"] = meta.get("bed") or ""
    ready = bool(meta) and bool(clips) and all(c["url"] for c in clips)
    return {"ready": ready, "duration": meta.get("duration"), "flex": bool(meta.get("flex")),
            "rendered": meta.get("at"), "clips": clips, "lanes": lane}


def write_meta(job, total, flex, in_run=None, bed=""):
    import time
    job.data["timeline_meta"] = {"duration": round(total, 3), "flex": bool(flex), "at": time.strftime("%Y%m%d-%H%M%S"),
                                 "in_run": in_run or {}, "bed": bed}
    job.save()


def dumps(x):
    return json.dumps(x, ensure_ascii=False)
