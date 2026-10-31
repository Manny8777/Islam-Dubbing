"""Subtitles (SRT + styled ASS) and the final ffmpeg mux."""
import pathlib
import re
import subprocess

from . import timeline
from .checks import spoken
from .languages import LANGUAGES, direction_codes

_nvenc = None


def has_nvenc():
    """Whether ffmpeg can encode H.264 on the NVIDIA card (tried once with a tiny encode)."""
    global _nvenc
    if _nvenc is None:
        try:
            _nvenc = subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "color=s=256x256:d=0.2",
                                     "-c:v", "h264_nvenc", "-f", "null", "-"], capture_output=True, timeout=30).returncode == 0
        except Exception:  # noqa: BLE001
            _nvenc = False
    return _nvenc


def video_codec(crf, cpu_preset="medium"):
    """ffmpeg arguments for the H.264 video of every render. Burned subtitles mean every frame is encoded again, and
    x264 on the CPU was nine tenths of the render (10 s of a 4K Short: 30 s on the CPU, 5 s on the card's NVENC).
    NVENC (constant quality) when the card has it, else x264 at -crf. NVENC's -cq of the same number came out twice
    x264's size; crf + 4 is a little above x264's size at the same look."""
    if has_nvenc():
        return ["-c:v", "h264_nvenc", "-preset", "p5", "-tune", "hq", "-rc", "vbr", "-cq", str(int(crf) + 4), "-b:v", "0",
                "-pix_fmt", "yuv420p"]
    return ["-c:v", "libx264", "-crf", str(crf), "-preset", cpu_preset, "-pix_fmt", "yuv420p"]


def ts(t, ass=False):
    h, r = divmod(max(0.0, t), 3600)
    m, s = divmod(r, 60)
    if ass:
        return f"{int(h)}:{int(m):02d}:{s:05.2f}"
    return f"{int(h):02d}:{int(m):02d}:{int(s):02d},{int(round((s % 1) * 1000)) % 1000:03d}"


def chunks(text, n):
    """Split text into n pieces of similar length, preferring breaks after punctuation."""
    ws = text.split()
    if n <= 1:
        return [text]
    if len(ws) < 2 * n:
        return [" ".join(ws[i * len(ws) // n:(i + 1) * len(ws) // n]) for i in range(n)]
    out, target, cur = [], len(text) / n, []
    for i, w in enumerate(ws):
        cur.append(w)
        size = len(" ".join(cur))
        left = len(ws) - i - 1
        if len(out) < n - 1 and left >= n - 1 - len(out) and (
                size >= target * 1.15 or (size >= target * 0.6 and re.search(r"[,.;:?!،؛؟۔]$", w))):
            out.append(" ".join(cur))
            cur = []
    out.append(" ".join(cur))
    return out + [""] * (n - len(out))


def video_size(path):
    w, h = subprocess.check_output(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
                                    "stream=width,height", "-of", "csv=p=0:s=x", str(path)]).decode().strip().split("x")
    return int(w), int(h)


def video_fps(path):
    r = subprocess.check_output(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=r_frame_rate",
                                 "-of", "csv=p=0", str(path)]).decode().strip()
    num, _, den = r.partition("/")
    return float(num) / float(den or 1)


def video_duration(path):
    return float(subprocess.check_output(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0",
                                          str(path)]).decode().strip())


def _atempo_chain(rate):
    """atempo accepts 0.5-2.0 per stage; chain stages for anything outside."""
    stages = []
    while rate > 2.0:
        stages.append(2.0)
        rate /= 2.0
    while rate < 0.5:
        stages.append(0.5)
        rate /= 0.5
    stages.append(rate)
    return ",".join(f"atempo={x:.5f}" for x in stages)


def flex_filters(plan, fps, video_in="0:v", audio_ins=()):
    """Retime the video (and any original-timeline audio inputs) segment by segment as planned by
    pipeline.build_flex_track: each segment plays at factor f (f > 1 slower) and may end with a held frame."""
    parts, vlabels = [], []
    alabels = {a: [] for a in audio_ins}
    for k, p in enumerate(plan):
        hold = f",tpad=stop_mode=clone:stop_duration={p['hold']:.3f}" if p["hold"] else ""
        parts.append(f"[{video_in}]trim=start={p['a']:.3f}:end={p['b']:.3f},setpts=(PTS-STARTPTS)*{p['f']:.5f}{hold}[fv{k}]")
        vlabels.append(f"[fv{k}]")
        for a in audio_ins:
            pad = f",apad=pad_dur={p['hold']:.3f}" if p["hold"] else ""
            tag = a.replace(":", "")
            parts.append(f"[{a}]atrim=start={p['a']:.3f}:end={p['b']:.3f},asetpts=PTS-STARTPTS,"
                         f"{_atempo_chain(1.0 / p['f'])}{pad}[fa{tag}{k}]")
            alabels[a].append(f"[fa{tag}{k}]")
    n = len(plan)
    parts.append(f"{''.join(vlabels)}concat=n={n}:v=1:a=0,fps={fps:.3f}[vflex]")
    out_audio = {}
    for a, labs in alabels.items():
        tag = a.replace(":", "")
        parts.append(f"{''.join(labs)}concat=n={n}:v=0:a=1[aflex{tag}]")
        out_audio[a] = f"aflex{tag}"
    return ";".join(parts), "vflex", out_audio


def detect_caption_box(path, samples=16):
    """Find a solid dark caption box burned into the lower part of the video (as many clip channels use).

    Samples frames, marks pixels that are dark in most of them, then finds the largest dark band in the lower 60%
    of the frame. Returns (x, y, w, h) or None.
    """
    import numpy as np
    w, h = video_size(path)
    dur = float(subprocess.check_output(["ffprobe", "-v", "error", "-show_entries", "format=duration",
                                         "-of", "csv=p=0", str(path)]).decode())
    frames = []
    for i in range(samples):
        t = dur * (i + 0.5) / samples
        raw = subprocess.run(["ffmpeg", "-v", "error", "-ss", f"{t:.2f}", "-i", str(path), "-frames:v", "1",
                              "-f", "rawvideo", "-pix_fmt", "gray", "-"], capture_output=True, check=True).stdout
        if len(raw) == w * h:
            frames.append(np.frombuffer(raw, np.uint8).reshape(h, w))
    if not frames:
        return None
    # A caption box is near-black whenever no letter covers that pixel. Letters move from caption to caption,
    # so the 25th-percentile brightness of a box pixel is ~0, while a dark night scene stays well above it.
    dark = np.percentile(np.stack(frames), 25, axis=0) < 14
    rows = dark.mean(axis=1)
    # Smooth over a few rows: lines of caption text make individual rows look less dark.
    rows = np.convolve(rows, np.ones(9) / 9, mode="same")
    top0 = int(h * 0.4)
    best, start = (0, 0, 0), None
    for y in range(top0, h + 1):
        on = y < h and rows[y] > 0.4
        if on and start is None:
            start = y
        if not on and start is not None:
            if y - start > best[0]:
                best = (y - start, start, y)
            start = None
    height, y0, y1 = best
    if height < h * 0.08:
        return None
    cols = dark[y0:y1].mean(axis=0) > 0.5
    xs = np.flatnonzero(cols)
    if len(xs) < w * 0.3:
        return None
    pad = 2
    return int(xs[0]) + pad, y0 + pad, int(xs[-1] - xs[0]) - 2 * pad, height - 2 * pad


def cues_for(units, s, duration, tail, width=None, max_w=None):
    """Caption cues (start, end, english, arabic) on the dub's timeline. With the video width known, each dubbed
    line is split into pieces of at most two caption lines, shown while the voice speaks them: the voiced span is
    shared out by text length, and the last piece stays a moment after the voice stops (not until the next line)."""
    cues = []
    for k, u in enumerate(units):
        start = u["place"]
        nxt = units[k + 1]["place"] if k + 1 < len(units) else duration + tail
        voice_end = u.get("dub_end") or u["end"]
        en = spoken(u["en"])                      # no [sad] / [sigh] tags on screen
        if width:
            from .deendub_style import split_lines
            en_parts = split_lines(en, width, 2, s.caption_scale, max_w)
            end = max(start + 0.5, min(nxt, voice_end + 0.4))
            speak_end = max(start + 0.3, min(voice_end, end))
        else:
            n = max(1, -(-len(en) // max(20, s.subtitle_chunk_chars)))
            en_parts = chunks(en, n)
            end = nxt if k + 1 < len(units) else min(duration + tail, max(voice_end, u["end"]))
            speak_end = end
        ar_parts = chunks(u["ar"], len(en_parts))
        weights = [max(1, len(c)) for c in en_parts]
        t = start
        for i, (en_c, ar_c, w) in enumerate(zip(en_parts, ar_parts, weights)):
            t2 = end if i == len(en_parts) - 1 else t + (speak_end - start) * w / sum(weights)
            cues.append((t, t2, en_c, ar_c.strip("،,.؛:")))
            t = t2
    return cues


def default_box(s, width, height):
    """The default subtitle area (Settings caption_frac, fractions of the frame) in this video's pixels, centred
    across the frame: caption_frac is remembered from whichever video was rendered last, and its left edge kept
    a box made on another video off-centre (job 20261027-152721: 82% wide from the left edge, captions bottom-left)."""
    _fx, fy, fw, fh = (s.caption_frac or [0.0033, 0.8593, 0.9918, 0.1389])[:4]
    fw = min(fw, 1.0)
    return (round((1 - fw) / 2 * width), round(fy * height), round(fw * width), round(fh * height))


def caption_area(job, s, width, height):
    """Where the subtitles go: the job's own box (detected, or set with the Output tab's sliders), else the default."""
    if job.data.get("caption_box"):
        return tuple(int(v) for v in job.data["caption_box"])
    return default_box(s, width, height)


def caption_cover(job, s, width, height):
    """The black box painted over that area (captions already burned into the source), or None when off.
    Per-job setting wins over the global default."""
    return caption_area(job, s, width, height) if job.data.get("cover", s.cover_caption_box) else None


ISO3 = {code: language["iso3"] for code, language in LANGUAGES.items()}


def subtitle_font(code):
    if code == "ur":
        if pathlib.Path("C:/Windows/Fonts/MehrNastaliq.ttf").is_file():
            return "Mehr Nastaliq Web"
        return "Noto Nastaliq Urdu"
    if code == "zh":
        return "Microsoft YaHei"
    return "Arial"


def target_uses_ass(job):
    # Urdu uses libass/HarfBuzz shaping and Nastaliq positioning, instead of Latin PNG measurements.
    return direction_codes(job.data.get("direction") or "ar-en")[1] == "ur"


def write_subs(job, s, cues, width, height, skip_en=False):
    srt_en, srt_ar = [], []
    for i, (t1, t2, en, ar) in enumerate(cues, 1):
        srt_en += [str(i), f"{ts(t1)} --> {ts(t2)}", en, ""]
        srt_ar += [str(i), f"{ts(t1)} --> {ts(t2)}", ar, ""]
    src, tgt = direction_codes(job.data.get("direction") or "ar-en")
    en_srt, ar_srt = job.path("output", tgt, f"subs_{tgt}.srt"), job.path("output", tgt, f"subs_{src}.srt")
    en_srt.write_text("\n".join(srt_en), encoding="utf-8")
    ar_srt.write_text("\n".join(srt_ar), encoding="utf-8")

    # Burned-in style. With the caption-box cover on, both languages sit inside the box; otherwise
    # English sits low and Arabic above it, each with a translucent background for legibility.
    scale = height / 1024
    en_fs, ar_fs = round(s.en_font_size * scale * s.caption_scale), round(s.ar_font_size * scale * s.caption_scale)
    if tgt == "ur":
        en_fs = round(en_fs * 1.4)  # Nastaliq's tall em needs a larger size for comparable readable letters.
    box = caption_area(job, s, width, height)
    if box:
        bx, by, bw, bh = box
        ml, mr = bx + 14, width - bx - bw + 14
        ar_style = (8, ml, mr, by + 24)
        en_style = (2, ml, mr, height - by - bh + 24)
        # on the black cover the text needs no background; on the bare video it gets a translucent one
        border, back = (1, "&H00000000") if caption_cover(job, s, width, height) else (3, "&H70000000")
    else:
        margin = round(40 * scale)
        en_style = (2, margin, margin, round(height * 0.12))
        ar_style = (2, margin, margin, round(height * 0.12) + en_fs * 4)
        border, back = 3, "&H70000000"
    hdr = ["[Script Info]", "ScriptType: v4.00+", f"PlayResX: {width}", f"PlayResY: {height}", "WrapStyle: 0", "",
           "[V4+ Styles]",
           "Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, "
           "Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, "
           "MarginR, MarginV, Encoding",
           f"Style: AR,{subtitle_font(src)},{ar_fs},&H00B8F0FF,&H00B8F0FF,&H00000000,{back},1,0,0,0,100,100,0,0,{border},1,0,"
           f"{ar_style[0]},{ar_style[1]},{ar_style[2]},{ar_style[3]},1",
           f"Style: EN,{subtitle_font(tgt)},{en_fs},&H00FFFFFF,&H00FFFFFF,&H00000000,{back},1,0,0,0,100,100,0,0,{border},1,0,"
           f"{en_style[0]},{en_style[1]},{en_style[2]},{en_style[3]},1",
           "", "[Events]", "Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text"]
    langs = s.subtitle_languages
    # English alone: centred in the box (both ways), so a bigger caption grows around the same spot instead of
    # being pinned to the box's bottom edge, which is the frame's edge when the box reaches the bottom.
    en_at = (rf"{{\an5\pos({bx + bw / 2:.0f},{by + bh / 2:.0f})}}"
             if box and langs == "en" and tgt != "ur" else "")
    for t1, t2, en, ar in cues:
        ar = str(ar).replace("\r", "").replace("\n", r"\N")
        en = en_at + str(en).replace("\r", "").replace("\n", r"\N")
        if langs in ("both", "ar") and ar:
            hdr.append(f"Dialogue: 0,{ts(t1, 1)},{ts(t2, 1)},AR,,0,0,0,,{ar}")
        if langs in ("both", "en") and en and not skip_en:      # skip_en: drawn in deendub style instead
            hdr.append(f"Dialogue: 0,{ts(t1, 1)},{ts(t2, 1)},EN,,0,0,0,,{en}")
    ass = job.path("work", "subs.ass")
    ass.write_text("\n".join(hdr), encoding="utf-8-sig")
    return en_srt, ar_srt, ass


def caption_track(job, pics, w, h):
    """Burned caption images as ONE ffmpeg input instead of one input each: every caption is put on a full-frame
    transparent canvas and listed with how long it shows (blank frames in between) in an ffconcat file. A 28-minute
    video had 940 captions, and 940 "-i" arguments passed Windows' command-line limit (WinError 206); one chained
    overlay per caption was slow too. Returns (still images such as the logo, the ffconcat path or None)."""
    from PIL import Image
    still = [x for x in pics if x[3] is None]
    caps = sorted((x for x in pics if x[3] is not None), key=lambda x: x[3])
    if not caps:
        return still, None
    d = job.path("work", "deendub_overlays")
    blank = d / "blank.png"
    Image.new("RGBA", (w, h), (0, 0, 0, 0)).save(blank)
    lines, t = ["ffconcat version 1.0"], 0.0

    def show(path, dur):
        if dur > 0.0005:
            lines.extend([f"file '{path.name}'", f"duration {dur:.3f}"])

    for k, (p, x, y, t1, t2) in enumerate(caps):
        t1 = max(t1, t)                                   # a caption never starts before the previous one ends
        if t2 <= t1:
            continue
        full = d / f"full_{k:04d}.png"
        canvas = Image.new("RGBA", (w, h), (0, 0, 0, 0))
        canvas.alpha_composite(Image.open(p).convert("RGBA"), (int(x), int(y)))
        canvas.save(full)
        show(blank, t1 - t)
        show(full, t2 - t1)
        t = t2
    show(blank, 1.0)
    lines.append(f"file '{blank.name}'")                  # the concat demuxer needs the last file listed twice
    lst = d / "captions.ffconcat"
    lst.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return still, lst


GAP_MIN_S = 0.8            # a stretch this long with no dubbed voice plays the original audio
GAP_FADE_S = 0.25


NASHEEDS = pathlib.Path(__file__).resolve().parent.parent / "assets" / "nasheeds"
BED_FADE_IN_S, BED_FADE_OUT_S = 2.0, 3.0
VOICE_DB = -18.0           # the dubbed voice is levelled to about this (mean); a bed's level is set relative to it
_bed_levels = {}


def _mean_db(path):
    if path not in _bed_levels:
        p = subprocess.run(["ffmpeg", "-hide_banner", "-i", str(path), "-af", "volumedetect", "-f", "null", "-"],
                           capture_output=True, text=True, errors="replace")
        m = re.search(r"mean_volume:\s*(-?[\d.]+) dB", p.stderr)
        _bed_levels[path] = float(m.group(1)) if m else VOICE_DB
    return _bed_levels[path]


def nasheed_beds():
    """The background nasheeds that can go under a dub (assets/nasheeds)."""
    return sorted(p.name for p in NASHEEDS.glob("*") if p.suffix.lower() in (".mp3", ".wav", ".m4a", ".ogg", ".flac"))


def with_bed(job, dub, name, db, voice_fx="", bed_fx="", stem=None, mute=False):
    """The dubbed track with a background nasheed under it: looped to the track's length, fading in and out, at db
    BELOW THE VOICE (each nasheed is first brought to the voice's loudness: their own levels differ by 10 dB or
    more, and a quiet one at -22 dB came out 26 dB under the voice, barely audible). Mixed into the dub track before
    the render, so the render's inputs stay the same. voice_fx / bed_fx: the Output timeline's Dub and Nasheed lane
    edits (filters). stem: also write the bed alone, before its lane edits, for the timeline's preview. mute: the
    Nasheed lane is muted (only the stem is written)."""
    src = NASHEEDS / name
    if not name or not src.exists():
        return dub
    import soundfile as sf
    dur = sf.info(str(dub)).duration
    out = job.path("work", "dub_bed.wav")
    gain = VOICE_DB - _mean_db(src) + db
    bed = (f"[1:a]aresample=48000,aformat=channel_layouts=mono,volume={gain:.1f}dB,"
           f"afade=t=in:d={BED_FADE_IN_S},afade=t=out:st={max(0.0, dur - BED_FADE_OUT_S):.2f}:d={BED_FADE_OUT_S}")
    if stem:
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-stream_loop", "-1", "-i", str(src), "-filter_complex",
                        bed.replace("[1:a]", "[0:a]") + f",aresample={timeline.PREVIEW_SR}[b]", "-map", "[b]",
                        "-t", f"{dur:.3f}", "-ac", "1", "-c:a", "pcm_s16le", str(stem)], check=True, capture_output=True)
    if mute:
        return dub
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(dub), "-stream_loop", "-1", "-i", str(src), "-filter_complex",
                    f"{bed}{bed_fx}[b];[0:a]aresample=48000{voice_fx}[v];[v][b]amix=inputs=2:duration=first:normalize=0[a]",
                    "-map", "[a]", "-t", f"{dur:.3f}", "-c:a", "pcm_f32le", str(out)], check=True, capture_output=True)
    return out


ENDCARDS = pathlib.Path(__file__).resolve().parent.parent / "assets" / "endcard"


def end_card_for(width, height):
    """The deendub end card that fits this frame: the vertical one for portrait videos, the 16:9 one otherwise."""
    return ENDCARDS / ("deendub_endcard_vertical.mp4" if height > width else "deendub_endcard_wide.mp4")


def with_end_card(job, s, out, width, height):
    """The rendered video with the deendub end card after it (Like, Follow, Repost and "the one who guides to good
    is like the one who does it" in eight languages): scaled to fit the frame on the card's own dark ground, silent.
    Subtitle tracks of an unburned video are kept."""
    card = end_card_for(width, height)
    if not card.exists():
        return out
    tmp = out.with_name(out.stem + "_card" + out.suffix)
    graph = (f"[1:v]scale={width}:{height}:force_original_aspect_ratio=decrease,"
             f"pad={width}:{height}:(ow-iw)/2:(oh-ih)/2:color=0x0a0c14,setsar=1,fps={video_fps(out)},format=yuv420p[cv];"
             f"[0:v]setsar=1,format=yuv420p[mv];[0:a]aresample=48000,aformat=channel_layouts=stereo[ma];"
             f"anullsrc=r=48000:cl=stereo,atrim=0:{video_duration(card):.3f}[ca];"
             f"[mv][ma][cv][ca]concat=n=2:v=1:a=1[v][a]")
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(out), "-i", str(card), "-filter_complex", graph,
                    "-map", "[v]", "-map", "[a]", "-map", "0:s?", "-c:s", "copy", "-map_metadata", "0",
                    *video_codec(s.video_crf), "-c:a", "aac", "-b:a", "192k",
                    "-movflags", "+faststart", str(tmp)], check=True, capture_output=True)
    tmp.replace(out)
    return out


def gap_envelope(units, total):
    """An ffmpeg expression in t: 1 where nobody is dubbed for GAP_MIN_S or more (before the first line, between
    lines, after the last), 0 under the dubbed voice, with GAP_FADE_S ramps. The original audio plays at this
    level and the separated background at 1 minus it: an athan, a nasheed or a sound effect between lines is heard
    as it was (the separator files a muezzin under "voice", so the background alone left it silent: job 213424)."""
    spans, t = [], 0.0
    # Where each line was laid out (place_raw), not where a timeline edit moved or trimmed it: the gap fill and the
    # timeline's original-audio lane stay the same, and a muted original or background is the timeline's job.
    placed = [(u.get("place_raw", u["place"]), u.get("dub_end_raw", u.get("dub_end") or u["place"]))
              for u in units if u.get("place") is not None]
    for start, end in sorted(placed):
        a, b = t + 0.15, start - 0.05
        if b - a >= GAP_MIN_S:
            spans.append((a, b))
        t = max(t, end or start)
    if total - (t + 0.15) >= GAP_MIN_S:
        spans.append((t + 0.15, total + 1))
    if not spans:
        return None
    f = GAP_FADE_S
    return "+".join(f"clip((t-{a:.3f})/{f},0,1)*clip(({b:.3f}-t)/{f},0,1)" for a, b in spans)


def render(job, s, units, duration, tail):
    width, height = video_size(job.source)
    burn = s.burn_subtitles and s.subtitle_languages != "none"
    deen = s.subtitle_style == "deendub"
    ass_target = target_uses_ass(job)
    cb = job.data.get("caption_box")
    deen_w = None
    if s.subtitle_style == "deendub":
        from .deendub_style import box_text_width
        deen_w = box_text_width(width, cb, s.caption_scale)
    shown = [u for u in units if not u.get("dub_deleted")]      # a line deleted on the timeline loses its subtitle too
    cues = cues_for(shown, s, duration, tail, None if ass_target and not deen else width, deen_w)
    en_srt, ar_srt, ass = write_subs(job, s, cues, width, height, skip_en=deen)
    # deendub style: English captions and the logo as PNG overlays (the site's own look); Arabic stays on libass,
    # which shapes Arabic letters. A caption box set on the Output tab places the captions: centred in it, wrapping
    # at its width (Left / Width sliders) and at its height's middle (Top / Height sliders).
    pics = []
    if deen and (burn or s.deendub_logo):
        from . import deendub_style
        # Urdu: shaped by libass (Nastaliq), on the same boxes as every other language
        pics = deendub_style.overlays(job, cues, width, height, captions=burn and s.subtitle_languages in ("both", "en"),
                                      shaped_font=subtitle_font("ur") if ass_target else None,
                                      logo=s.deendub_logo, center_y=(cb[1] + cb[3] / 2) if cb else None,
                                      scale=s.caption_scale, center_x=(cb[0] + cb[2] / 2) if cb else None,
                                      max_w=deen_w)
    dub = job.path("work", "dub_track.wav")
    bg_file = job.path("work", "background44.wav")
    plan = job.data.get("flex_plan") if s.video_flex else None
    total = duration + tail
    # What this run's settings put in the mix. The Output timeline shows every lane anyway (one left out, muted), and a
    # lane muted or unmuted there overrides the settings: an unmuted Original is the original between the lines.
    keep_orig = s.original_audio_db > -60
    env_run = gap_envelope(units, total) if s.fill_gaps else None
    in_run = {"bg": bool(s.keep_background and bg_file.exists()), "orig": bool(keep_orig or env_run),
              "bed": bool(getattr(s, "bed_nasheed", "") and (NASHEEDS / s.bed_nasheed).exists())}
    env_lane = env_run or gap_envelope(units, total)
    lanes = timeline.lanes(job)
    on = {k: (in_run[k] if lanes[k]["mute"] is None else not lanes[k]["mute"]) for k in in_run}

    def lane_fx(k):
        cut = timeline.cut_gain(lanes[k]["cuts"])
        return ((f",volume={lanes[k]['db']}dB" if lanes[k]["db"] else "")
                + (f",volume='{cut}':eval=frame" if cut else ""))
    dub_fx = ",volume=0" if lanes["dub"]["mute"] else (f",volume={lanes['dub']['db']}dB" if lanes["dub"]["db"] else "")
    try:              # the Output timeline plays these lanes before the next render
        timeline.lane_stems(job, s, plan, keep_orig if in_run["orig"] else False,
                            env_run if in_run["orig"] else env_lane, bg_file.exists(), total,
                            duck=env_run if in_run["orig"] else None)
    except Exception as e:  # noqa: BLE001 - only the timeline's preview needs them
        print(f"timeline lanes not written: {e}")
    bed_stem = job.path("work", "lanes", f"{timeline.lang(job)}_bed.wav")
    if in_run["bed"]:            # a background nasheed under the whole dub (Output settings)
        bed_stem.parent.mkdir(parents=True, exist_ok=True)
        mixed = with_bed(job, dub, s.bed_nasheed, s.bed_db, voice_fx=dub_fx, bed_fx=lane_fx("bed"), stem=bed_stem,
                         mute=not on["bed"])
        if mixed != dub:
            dub, dub_fx = mixed, ""          # the dub lane's edits went in with the bed
    else:
        bed_stem.unlink(missing_ok=True)
    music = bg_file.exists() and on["bg"]
    if not on["orig"]:          # no original voice at all: no gap fill either, and the background isn't ducked
        keep_orig, env = False, None
    elif in_run["orig"]:
        env = env_run
    else:                       # left out by the settings, unmuted on the timeline: the original between the lines
        keep_orig, env = False, env_lane
    flex, src_a, bg_a, vin = "", "0:a", "2:a", "0:v"
    if plan:      # retime video, original and background to the dub's timeline
        ins = (["0:a"] if keep_orig or env else []) + (["2:a"] if music else [])
        flex, vin, outs = flex_filters(plan, video_fps(job.source), "0:v", ins)
        src_a, bg_a = outs.get("0:a", src_a), outs.get("2:a", bg_a)
    orig_cut = timeline.cut_gain(lanes["orig"]["cuts"])
    # The dub, plus the separated background (music, room sound) at its own level, so it sounds recorded in the
    # original setting. The original track (the Arabic voice) is mixed in only if asked for: at -60 dB it is left out.
    parts = [f"[1:a]aresample=48000{dub_fx}[fg]"]
    orig_in = src_a
    if keep_orig and env:
        parts.append(f"[{src_a}]asplit=2[origA][origB]")
        src_a, orig_in = "origA", "origB"
    if keep_orig:
        parts.append(f"[{src_a}]aresample=48000,volume={s.original_audio_db}dB{lane_fx('orig')},apad[orig]")
    if env:           # the original, full, where nobody is dubbed
        parts.append(f"[{orig_in}]aresample=48000,volume='{env}':eval=frame{lane_fx('orig')},apad[gapfill]")
    if music:
        # Ducked where the gap fill plays the original (which has the background in it); where the original is cut
        # on the timeline, the background comes back so the cut isn't a silence.
        duck = (f",volume='1-({env})*({orig_cut})':eval=frame" if env and orig_cut
                else f",volume='1-({env})':eval=frame" if env else "")
        parts.append(f"[{bg_a}]aresample=48000,volume={s.background_db}dB{duck}{lane_fx('bg')},apad[mu]")
    labels = "[fg]" + ("[orig]" if keep_orig else "") + ("[gapfill]" if env else "") + ("[mu]" if music else "")
    n = labels.count("[")
    mix = ";".join(parts) + ";" + (f"{labels}amix=inputs={n}:duration=first:normalize=0,alimiter=limit=0.95[a]" if n > 1
                                   else "[fg]alimiter=limit=0.95[a]")
    vf = []
    if tail:
        vf.append(f"tpad=stop_mode=clone:stop_duration={tail:.2f}")
    box = caption_cover(job, s, width, height)
    if box:
        vf.append(f"drawbox=x={box[0]}:y={box[1]}:w={box[2]}:h={box[3]}:color=black:t=fill")
    if burn and not (deen and not ass_target and s.subtitle_languages == "en"):
        vf.append("subtitles=work/subs.ass")       # relative path: avoids escaping Windows drive colons
    first_pic = 2 + (1 if music else 0) + (0 if burn else 2)
    pics, cap_list = caption_track(job, pics, width, height) if pics else ([], None)
    layers = [(f"{first_pic + k}:v", f"{x}:{y}") for k, (p, x, y, t1, t2) in enumerate(pics)]
    if cap_list:      # all captions: one input, full-frame, shown at their times by the list itself
        layers.append((f"{first_pic + len(pics)}:v", "0:0:eof_action=pass"))
    vchain = f";[{vin}]" + (",".join(vf) if vf else "null") + ("[v]" if not layers else "[v0]")
    for k, (src, where) in enumerate(layers):
        vchain += f";[v{k}][{src}]overlay={where}[{'v' if k == len(layers) - 1 else f'v{k + 1}'}]"
    if flex:
        mix = flex + ";" + mix
    name = "dubbed_burned.mp4" if burn else "dubbed.mp4"
    src, tgt = (job.data.get("direction") or "ar-en").split("-")
    out = job.path("output", tgt, name)
    cmd = ["ffmpeg", "-v", "error", "-y", "-i", str(job.source), "-i", str(dub)]
    if music:
        cmd += ["-i", str(bg_file)]
    if not burn:
        cmd += ["-i", str(en_srt), "-i", str(ar_srt)]
    # A long video has hundreds of caption images: with full paths and the filter graph inline the command passed
    # Windows' 32,767-character limit (WinError 206). Images go by their path inside the job folder (ffmpeg runs
    # there) and the graph is read from a file (ffmpeg 7+: -/filter_complex <file>).
    for p, *_ in pics:
        cmd += ["-i", pathlib.Path(p).relative_to(job.dir).as_posix()]
    if cap_list:
        cmd += ["-f", "concat", "-safe", "0", "-i", cap_list.relative_to(job.dir).as_posix()]
    graph = job.path("work", "filter_graph.txt")
    graph.write_text(mix + vchain, encoding="utf-8")
    cmd += ["-/filter_complex", graph.relative_to(job.dir).as_posix(), "-map", "[v]", "-map", "[a]"]
    if not burn:
        first_sub = 3 if music else 2
        cmd += ["-map", str(first_sub), "-map", str(first_sub + 1), "-c:s", "mov_text", "-metadata:s:s:0", f"language={ISO3.get(tgt, tgt)}",
                "-metadata:s:s:1", f"language={ISO3.get(src, src)}"]
    cmd += [*video_codec(s.video_crf), "-c:a", "aac", "-b:a", "192k",
            "-movflags", "+faststart", str(out)]
    subprocess.run(cmd, check=True, cwd=job.dir)
    timeline.write_meta(job, total, bool(plan), in_run, s.bed_nasheed if in_run["bed"] else "")
    if getattr(s, "end_card", False):            # the deendub end card after the dub (Output settings)
        with_end_card(job, s, out, width, height)
    return [out, en_srt, ar_srt]
