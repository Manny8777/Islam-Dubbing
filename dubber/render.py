"""Subtitles (SRT + styled ASS) and the final ffmpeg mux."""
import pathlib
import re
import subprocess
import uuid

from . import timeline
from .checks import spoken
from .languages import LANGUAGES, direction_codes
from .nasheeds import AUDIO_EXTENSIONS

_nvenc = None


def audio_only(job):
    """Audio uploads need no video probe, captions compositor or video encoder."""
    return (job.data.get("media_type") == "audio" or
            pathlib.Path(job.data.get("source") or "").suffix.lower() in AUDIO_EXTENSIONS)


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


def cues_for(units, s, duration, tail, width=None, max_w=None, chunk_chars=None):
    """Caption cues (start, end, english, arabic) on the dub's timeline. With the video width known, each dubbed
    line is split into pieces of at most two caption lines, shown while the voice speaks them: the voiced span is
    shared out by text length, and the last piece stays a moment after the voice stops (not until the next line).
    chunk_chars (the YouTube style): one cue per dubbed line, split only when longer than chunk_chars, timed the same
    way; no caption box or pixel measuring."""
    cues = []
    for k, u in enumerate(units):
        start = u["place"]
        nxt = units[k + 1]["place"] if k + 1 < len(units) else duration + tail
        voice_end = u.get("dub_end") or u["end"]
        en = spoken(u["en"])                      # no [sad] / [sigh] tags on screen
        if u.get("verse_en"):                     # Quran in his own voice: Saheeh International (dubber/verses.py)
            en = u["verse_en"]
        elif u.get("recitation"):                 # a recitation with no verse caption: no subtitle
            continue
        if chunk_chars:
            en_parts = chunks(en, max(1, -(-len(en) // max(20, chunk_chars))))
            end = max(start + 0.5, min(nxt, voice_end + 0.4))
            speak_end = max(start + 0.3, min(voice_end, end))
        elif width:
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
    """Where the subtitles go: the job's own box (detected, or set with the Output tab's sliders), else the default.
    Always centred across the frame, whatever its width (the owner: captions always in the middle, no Left slider)."""
    if job.data.get("caption_box"):
        _x, y, w, h = (int(v) for v in job.data["caption_box"])
        w = max(1, min(w, width))
        return (round((width - w) / 2), y, w, h)
    return default_box(s, width, height)


FINAL_DIR = "final"      # every language's finished files side by side: eng.mp4, eng.mp3, eng.srt, ara.srt, urd.mp4…


def export_final(job, src, tgt, video, en_srt, ar_srt, mp3=None, wav=None, vocals=None):
    """The finished files in one folder of the job, named by language (ISO 639-2: eng, urd, fra…), so nobody has to
    dig through output/<lang>/ subfolders. The video is hard-linked where the disk allows (no second copy)."""
    import os
    import shutil
    d = job.dir / FINAL_DIR
    d.mkdir(exist_ok=True)
    code, src_code = ISO3.get(tgt, tgt), ISO3.get(src, src)
    out = []
    for f, name in [(video, f"{code}.mp4"), (wav, f"{code}.wav"), (mp3, f"{code}.mp3"),
                    (vocals, f"{code}_vocals.wav"),
                    (en_srt, f"{code}.srt"), (ar_srt, f"{src_code}.srt")]:
        if not f or not pathlib.Path(f).exists():
            continue
        dst = d / name
        dst.unlink(missing_ok=True)
        try:
            os.link(f, dst)
        except OSError:
            shutil.copy2(f, dst)
        out.append(dst)
    return out


def backfill_final(job):
    """final/ for languages rendered before it existed: each output/<lang>/ video (the newest, burned or not), an MP3
    of its sound and its subtitles. Languages already in final/ are left alone. Returns the files written."""
    src = direction_codes(job.data.get("direction") or "ar-en")[0]
    out = []
    for d in sorted(p for p in (job.dir / "output").glob("*") if p.is_dir()):
        tgt = d.name
        if (job.dir / FINAL_DIR / f"{ISO3.get(tgt, tgt)}.mp4").exists():
            continue
        candidates = [d / "dubbed_burned.mp4", d / "dubbed.mp4"]
        candidates += list(d.glob("render-*/dubbed*.mp4"))
        videos = sorted((p for p in candidates if p.exists()),
                        key=lambda p: p.stat().st_mtime)
        if not videos:
            continue
        rendered_dir = videos[-1].parent
        mp3 = rendered_dir / "dub.mp3"
        if not mp3.exists():
            subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(videos[-1]), "-vn", "-c:a", "libmp3lame",
                            "-b:a", "192k", str(mp3)], check=True, capture_output=True)
        out += export_final(job, src, tgt, videos[-1], rendered_dir / f"subs_{tgt}.srt", rendered_dir / f"subs_{src}.srt", mp3)
    return out


def iso3_name(code):
    """eng -> English (the language names of the files in final/)."""
    return next((v["name"] for v in LANGUAGES.values() if v.get("iso3") == code), code)


def final_files(job):
    d = job.dir / FINAL_DIR
    return sorted(p for p in d.iterdir() if p.is_file()) if d.is_dir() else []


def caption_cover(job, s, width, height):
    """The black box painted over that area (captions already burned into the source), or None when off.
    Per-job setting wins over the global default."""
    return caption_area(job, s, width, height) if job.data.get("cover", s.cover_caption_box) else None


ISO3 = {code: language["iso3"] for code, language in LANGUAGES.items()}


def subtitle_font(code):
    if code == "ur":
        # Noto Naskh Arabic (bundled, assets/fonts): upright Naskh reads more clearly at caption size than Nastaliq
        # (Mehr Nastaliq was small and slanted on job youtube_com_20261020-171631; owner asked for a clearer font)
        return "Noto Naskh Arabic"
    if code == "zh":
        return "Microsoft YaHei"
    return "Arial"


def target_uses_ass(job):
    # Urdu uses libass/HarfBuzz shaping and Nastaliq positioning, instead of Latin PNG measurements.
    return direction_codes(job.data.get("direction") or "ar-en")[1] == "ur"


def youtube_font_size(s, width, height):
    """YouTube / X caption size: about 4.2% of the frame's short side, times the Caption size setting."""
    return max(12, round(min(width, height) * 0.042 * (s.caption_scale or 1)))


def youtube_chunk_chars(s, width, height):
    """Characters per YouTube-style cue: what fits on two lines at that size across 80% of the frame (Arial Bold
    averages about 0.55 em a character), never more than Characters per subtitle."""
    if not width or not height:
        return s.subtitle_chunk_chars
    per_line = 0.8 * width / (0.55 * youtube_font_size(s, width, height))
    return max(20, min(s.subtitle_chunk_chars, int(2 * per_line)))


def write_subs(job, s, cues, width, height, skip_en=False, output_dir=None):
    srt_en, srt_ar = [], []
    for i, (t1, t2, en, ar) in enumerate(cues, 1):
        srt_en += [str(i), f"{ts(t1)} --> {ts(t2)}", en, ""]
        srt_ar += [str(i), f"{ts(t1)} --> {ts(t2)}", ar, ""]
    src, tgt = direction_codes(job.data.get("direction") or "ar-en")
    output_dir = output_dir or job.path("output", tgt)
    output_dir.mkdir(parents=True, exist_ok=True)
    en_srt, ar_srt = output_dir / f"subs_{tgt}.srt", output_dir / f"subs_{src}.srt"
    en_srt.write_text("\n".join(srt_en), encoding="utf-8")
    ar_srt.write_text("\n".join(srt_ar), encoding="utf-8")
    if width is None or height is None:
        return en_srt, ar_srt, None

    # Burned-in style. With the caption-box cover on, both languages sit inside the box; otherwise
    # English sits low and Arabic above it, each with a translucent background for legibility.
    scale = height / 1024
    en_fs, ar_fs = round(s.en_font_size * scale * s.caption_scale), round(s.ar_font_size * scale * s.caption_scale)
    if tgt == "ur":
        en_fs = round(en_fs * 1.5)  # Arabic-script letters sit small in the em: a little larger reads as large
    youtube = s.subtitle_style == "youtube"
    box = None if youtube else caption_area(job, s, width, height)
    if youtube:
        # YouTube / X: white text on a 75% black box, centred across the frame and wrapped at 80% of its width
        # (the caption box's width is ignored). Its height comes from the box's Top / Height sliders: the caption
        # is centred on the box's middle; with both languages the original sits just above that line, the dub below.
        en_fs = ar_fs = youtube_font_size(s, width, height)
        side = round(width * 0.1)
        en_style = ar_style = (2, side, side, round(height * 0.06))
        border, back = 3, "&H40000000"
        _x, cy_top, _w, cy_h = caption_area(job, s, width, height)
        cy, gap = cy_top + cy_h / 2, round(en_fs * 0.2) + 2
    elif box:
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
    # BorderStyle 3: Outline is the box's padding. YouTube pads its box about a fifth of the text size, all white text.
    pad = max(1, round(en_fs * 0.2)) if youtube else 1
    ar_colour = "&H00FFFFFF" if youtube else "&H00B8F0FF"
    hdr = ["[Script Info]", "ScriptType: v4.00+", f"PlayResX: {width}", f"PlayResY: {height}", "WrapStyle: 0", "",
           "[V4+ Styles]",
           "Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, "
           "Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, "
           "MarginR, MarginV, Encoding",
           f"Style: AR,{subtitle_font(src)},{ar_fs},{ar_colour},{ar_colour},&H00000000,{back},1,0,0,0,100,100,0,0,{border},{pad},0,"
           f"{ar_style[0]},{ar_style[1]},{ar_style[2]},{ar_style[3]},1",
           f"Style: EN,{subtitle_font(tgt)},{en_fs},&H00FFFFFF,&H00FFFFFF,&H00000000,{back},1,0,0,0,100,100,0,0,{border},{pad},0,"
           f"{en_style[0]},{en_style[1]},{en_style[2]},{en_style[3]},1",
           "", "[Events]", "Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text"]
    langs = s.subtitle_languages
    # English alone: centred in the box (both ways), so a bigger caption grows around the same spot instead of
    # being pinned to the box's bottom edge, which is the frame's edge when the box reaches the bottom.
    en_at = (rf"{{\an5\pos({bx + bw / 2:.0f},{by + bh / 2:.0f})}}"
             if box and langs == "en" and tgt != "ur" else "")
    ar_at = ""
    if youtube:
        mid = f"{width / 2:.0f}"
        if langs == "both":
            en_at, ar_at = rf"{{\an8\pos({mid},{cy + gap:.0f})}}", rf"{{\an2\pos({mid},{cy - gap:.0f})}}"
        else:
            en_at = ar_at = rf"{{\an5\pos({mid},{cy:.0f})}}"
    for t1, t2, en, ar in cues:
        ar = str(ar).replace("\r", "").replace("\n", r"\N")
        en = str(en).replace("\r", "").replace("\n", r"\N")
        lines = []
        if langs in ("both", "ar") and ar:
            lines.append(f"Dialogue: 0,{ts(t1, 1)},{ts(t2, 1)},AR,,0,0,0,,{ar_at}{ar}")
        if langs in ("both", "en") and en and not skip_en:      # skip_en: drawn in deendub style instead
            lines.append(f"Dialogue: 0,{ts(t1, 1)},{ts(t2, 1)},EN,,0,0,0,,{en_at}{en}")
        hdr += lines
    ass = job.path("work", "subs.ass")
    ass.write_text("\n".join(hdr), encoding="utf-8-sig")
    return en_srt, ar_srt, ass


def _norm(word):
    return re.sub(r"[^\w']", "", str(word).lower())


def dub_words(job, s, language):
    """Every word Whisper hears in the finished dub track, [(start, end, word)] on the dub's timeline. Cached in
    work/dub_words.json against the track's size and time, so a re-render with the same voices doesn't run it again."""
    import json
    from .backends import SpeechWorker
    track = job.path("work", "dub_track.wav")
    if not track.exists():
        return []
    key = f"{track.stat().st_size}:{int(track.stat().st_mtime)}:{language}"
    cache = job.path("work", "dub_words.json")
    if cache.exists():
        try:
            saved = json.loads(cache.read_text(encoding="utf-8"))
            if saved.get("key") == key:
                return [tuple(w) for w in saved["words"]]
        except (ValueError, KeyError):
            pass
    r = SpeechWorker(s.speech_url).transcribe(track, language=language, beam_size=5, vad=False, word_timestamps=True,
                                              model="large-v3")
    words = [(float(w["start"]), float(w["end"]), str(w["word"]).strip())
             for seg in r.get("segments") or [] for w in seg.get("words") or [] if str(w.get("word", "")).strip()]
    cache.write_text(json.dumps({"key": key, "words": words}, ensure_ascii=False), encoding="utf-8")
    return words


VERSE_CAPTION = re.compile(r"\([^()\d]{1,12} \d+:\d+(?:-\d+)?\)$")   # "(Quran 63:11)", "(Coran 63:11)" ...


def verse_cues(cues):
    """Cue indexes that are pieces of a verse caption: every piece up to and including the one ending "(Quran n:m)"
    that follows straight on from it (a long verse is split into several caption pieces)."""
    out, run = set(), []
    for i, (t1, _t2, en, _ar) in enumerate(cues):
        if run and abs(cues[run[-1]][1] - t1) > 1e-6:
            run = []
        run.append(i)
        if VERSE_CAPTION.search(str(en)):
            out.update(run)
            run = []
    return out


def word_starts(cues, heard):
    """{cue index: [start of each word of its text]}: the caption's own words matched in order to what Whisper heard
    in its time; a word Whisper missed gets a time between its matched neighbours, shared out by length."""
    import difflib
    out, verses = {}, verse_cues(cues)
    for i, (t1, t2, en, _ar) in enumerate(cues):
        words = str(en).split()
        if not words or i in verses:
            continue                                  # a verse caption: the reciter speaks Arabic, nothing to follow
        near = [w for w in heard if t1 - 0.4 <= w[0] < t2 + 0.2]
        times = [None] * len(words)
        sm = difflib.SequenceMatcher(None, [_norm(w) for w in words], [_norm(w[2]) for w in near], autojunk=False)
        for a, b, n in sm.get_matching_blocks():
            for k in range(n):
                times[a + k] = max(t1, near[b + k][0])
        # the gaps between matched words (and the caption's own start / end) are shared out by word length
        known = [(-1, t1)] + [(k, t) for k, t in enumerate(times) if t is not None] + [(len(words), t2)]
        for (ka, ta), (kb, tb) in zip(known, known[1:]):
            if kb - ka < 2:
                continue
            span = list(range(max(ka, 0), kb))
            total = sum(len(words[j]) + 1 for j in span) or 1
            for k in range(ka + 1, kb):
                before = sum(len(words[j]) + 1 for j in range(max(ka, 0), k))
                times[k] = ta + (tb - ta) * before / total
        for k in range(1, len(times)):                     # never backwards
            times[k] = max(times[k], times[k - 1])
        out[i] = [min(max(t, t1), t2) for t in times]
    return out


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
    return sorted(p.name for p in NASHEEDS.glob("*") if p.is_file() and p.suffix.lower() in AUDIO_EXTENSIONS)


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


def new_render_dir(job, target):
    """Never overwrite a render that an existing preview may still be reading."""
    directory = job.path("output", target, "render-" + uuid.uuid4().hex)
    directory.mkdir(exist_ok=False)
    return directory


def room_echo(job, dub):
    """The dub with the original's room echo (work/dub_room.wav); the dub as it is if that fails."""
    from . import room
    try:
        return room.apply(job, dub)
    except Exception as e:  # noqa: BLE001 - an effect: the render goes on without it
        print(f"Match the room skipped: {e}")
        return dub


def render_audio(job, s, output_dir, en_srt, ar_srt, total):
    """Dub the supplied vocal stem, then combine it with the supplied background."""
    vocals, mixed, mp3 = output_dir / "dubbed_vocals.wav", output_dir / "dub.wav", output_dir / "dub.mp3"
    track = room_echo(job, job.path("work", "dub_track.wav")) if getattr(s, "room_echo", False) else job.path("work", "dub_track.wav")
    # dub_track.wav is float and can peak at TRACK_PEAK (1.6) on a sharp line; writing it straight to 16-bit PCM
    # clipped every sample over 1.0 (job 08 Manaf run: 200 samples at 0.999+, peak 1.000, while the mixed dub was
    # clean because it goes through alimiter). squash the overshoot here as well -- acompressor, because this
    # build's alimiter stops at full scale whatever limit= says (measured: limit=0.5 -> peak 1.0000).
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(track),
                    "-af", "acompressor=threshold=0.5:ratio=20:attack=1:release=50",
                    "-vn", "-ar", "48000", "-c:a", "pcm_s16le", "-rf64", "auto", str(vocals)], check=True)
    background = job.data.get("background_source")
    if background:
        import soundfile as sf
        # amix otherwise chooses the first (mono vocal) input's layout and
        # folds the user's stereo background down to mono before exporting.
        layout = f"{sf.info(job.dir / background).channels}c"
        voice_layout = "pan=stereo|c0=c0|c1=c0" if layout == "2c" else f"aformat=channel_layouts={layout}"
        graph = (f"[0:a]aresample=48000,{voice_layout}[vocal];"
                 f"[1:a]aresample=48000,aformat=channel_layouts={layout},apad[background];"
                 "[vocal][background]amix=inputs=2:duration=first:normalize=0,alimiter=limit=0.95:latency=1[a]")
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(vocals), "-i", str(job.dir / background),
                        "-filter_complex", graph, "-map", "[a]", "-vn", "-ar", "48000", "-c:a", "pcm_s16le",
                        "-rf64", "auto", str(mixed)], check=True)
    else:
        import shutil
        shutil.copyfile(vocals, mixed)
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(mixed), "-vn", "-c:a", "libmp3lame",
                    "-b:a", "192k", str(mp3)], check=True)
    timeline.write_meta(job, total, False, {"bg": bool(background), "orig": False, "bed": False}, "")
    src, tgt = direction_codes(job.data.get("direction") or "ar-en")
    try:
        export_final(job, src, tgt, None, en_srt, ar_srt, mp3, wav=mixed, vocals=vocals)
    except OSError as e:
        print(f"final folder not written: {e}")
    return [mixed, vocals, mp3, en_srt, ar_srt]


CAPTION_INPUTS = "caption_units.json"     # in each render folder: what "Burn captions only" re-captions from


def subtitles(job, s, units, duration, tail, width, height, output_dir):
    """The captions of one render: SRT files, the libass script and the deendub PNG overlays. Returns
    (en_srt, ar_srt, pics, burn, deen, ass_target). The lines they were made from are kept in the render folder, so
    "Burn captions only" can draw them again later without rebuilding the sound."""
    import json
    audio = width is None
    try:
        (output_dir / CAPTION_INPUTS).write_text(json.dumps({"units": units, "duration": duration, "tail": tail},
                                                            ensure_ascii=False), encoding="utf-8")
    except (OSError, TypeError, ValueError) as e:
        print(f"caption lines not kept: {e}")
    burn = not audio and s.burn_subtitles and s.subtitle_languages != "none"
    deen = not audio and s.subtitle_style == "deendub"
    ass_target = target_uses_ass(job)
    cb = job.data.get("caption_box")
    deen_w = None
    if deen:
        from .deendub_style import box_text_width
        deen_w = box_text_width(width, cb, s.caption_scale)
    shown = [u for u in units if not u.get("dub_deleted")]      # a line deleted on the timeline loses its subtitle too
    for u in shown:
        u.pop("verse_en", None)
    if (burn or audio) and getattr(s, "verse_captions", True):
        from . import verses
        try:
            verses.attach(job, s, shown, language=direction_codes(job.data.get("direction") or "ar-en")[1])
        except Exception as e:                     # verse captions are a nicety: the render goes on without them
            print(f"verse captions skipped: {e}")
    if not audio and s.subtitle_style == "youtube":     # one cue per line, bottom of the frame: no caption box
        cues = cues_for(shown, s, duration, tail, chunk_chars=youtube_chunk_chars(s, width, height))
    else:
        cues = cues_for(shown, s, duration, tail, None if ass_target and not deen else width, deen_w)
    en_srt, ar_srt, _ass = write_subs(job, s, cues, width, height, skip_en=deen, output_dir=output_dir)
    if audio:
        return en_srt, ar_srt, [], burn, deen, ass_target
    # deendub style: English captions and the logo as PNG overlays (the site's own look); Arabic stays on libass,
    # which shapes Arabic letters. A caption box set on the Output tab places the captions: centred in it, wrapping
    # at its width (Left / Width sliders) and at its height's middle (Top / Height sliders).
    pics = []
    if deen and (burn or s.deendub_logo):
        from . import deendub_style
        # Urdu: shaped by libass (Nastaliq), on the same boxes as every other language
        starts = None
        if burn and getattr(s, "caption_highlight", True) and s.subtitle_languages in ("both", "en"):
            try:
                starts = word_starts(cues, dub_words(job, s, direction_codes(job.data.get("direction") or "ar-en")[1]))
            except Exception:                      # word timing is a nicety: the captions still burn without it
                starts = None
        pics = deendub_style.overlays(job, cues, width, height, captions=burn and s.subtitle_languages in ("both", "en"),
                                      word_starts=starts,
                                      shaped_font=subtitle_font("ur") if ass_target else None,
                                      logo=s.deendub_logo, center_y=(cb[1] + cb[3] / 2) if cb else None,
                                      scale=s.caption_scale, center_x=None,      # always centred across the frame
                                      max_w=deen_w)
    elif s.deendub_logo and not audio and s.subtitle_style == "youtube":
        from . import deendub_style
        pics = deendub_style.overlays(job, [], width, height, captions=False, logo=True)
    return en_srt, ar_srt, pics, burn, deen, ass_target


def video_graph(job, s, vin, width, height, tail, burn, deen, ass_target, pics, first_pic):
    """The video half of the filter graph: the frozen tail, the caption cover, the libass subtitles and the overlay
    PNGs (inputs from first_pic on). Returns (graph text starting with ";", extra ffmpeg input arguments)."""
    vf = []
    if tail:
        vf.append(f"tpad=stop_mode=clone:stop_duration={tail:.2f}")
    box = caption_cover(job, s, width, height)
    if box:
        vf.append(f"drawbox=x={box[0]}:y={box[1]}:w={box[2]}:h={box[3]}:color=black:t=fill")
    if burn and not (deen and not ass_target and s.subtitle_languages == "en"):
        from .deendub_style import bundled_fonts
        bundled_fonts(job.path("work", "fonts"))
        vf.append("subtitles=work/subs.ass:fontsdir=work/fonts")   # relative paths: avoid escaping Windows drive colons
    pics, cap_list = caption_track(job, pics, width, height) if pics else ([], None)
    layers = [(f"{first_pic + k}:v", f"{x}:{y}") for k, (p, x, y, t1, t2) in enumerate(pics)]
    if cap_list:      # all captions: one input, full-frame, shown at their times by the list itself
        layers.append((f"{first_pic + len(pics)}:v", "0:0:eof_action=pass"))
    vchain = f";[{vin}]" + (",".join(vf) if vf else "null") + ("[v]" if not layers else "[v0]")
    for k, (src, where) in enumerate(layers):
        vchain += f";[v{k}][{src}]overlay={where}[{'v' if k == len(layers) - 1 else f'v{k + 1}'}]"
    # A long video has hundreds of caption images: with full paths and the filter graph inline the command passed
    # Windows' 32,767-character limit (WinError 206). Images go by their path inside the job folder (ffmpeg runs
    # there) and the graph is read from a file (ffmpeg 7+: -/filter_complex <file>).
    args = []
    for p, *_ in pics:
        args += ["-i", pathlib.Path(p).relative_to(job.dir).as_posix()]
    if cap_list:
        args += ["-f", "concat", "-safe", "0", "-i", cap_list.relative_to(job.dir).as_posix()]
    return vchain, args


def render(job, s, units, duration, tail):
    audio = audio_only(job)
    width, height = (None, None) if audio else video_size(job.source)
    output_dir = new_render_dir(job, direction_codes(job.data.get("direction") or "ar-en")[1])
    en_srt, ar_srt, pics, burn, deen, ass_target = subtitles(job, s, units, duration, tail, width, height, output_dir)
    if audio:
        return render_audio(job, s, output_dir, en_srt, ar_srt, duration + tail)
    dub = job.path("work", "dub_track.wav")
    bg_file = job.path("work", "background44.wav")
    room = getattr(s, "room_echo", False)
    if room:              # Match the room: the original's echo on the dub (dubber/room.py)
        dub = room_echo(job, dub)
    plan = job.data.get("flex_plan") if s.video_flex and not audio else None
    total = duration + tail
    # What this run's settings put in the mix. The Output timeline shows every lane anyway (one left out, muted), and a
    # lane muted or unmuted there overrides the settings: an unmuted Original is the original between the lines.
    keep_orig = s.original_audio_db > -60
    env_run = gap_envelope(units, total) if s.fill_gaps else None
    in_run = {"bg": bool((s.keep_background or room) and bg_file.exists()), "orig": bool(keep_orig or env_run),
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
    first_pic = 2 + (1 if music else 0) + (0 if burn else 2)
    vchain, pic_args = video_graph(job, s, vin, width, height, tail, burn, deen, ass_target, pics, first_pic)
    if flex:
        mix = flex + ";" + mix
    name = "dubbed_burned.mp4" if burn else "dubbed.mp4"
    src, tgt = (job.data.get("direction") or "ar-en").split("-")
    out = output_dir / name
    cmd = ["ffmpeg", "-v", "error", "-y", "-i", str(job.source), "-i", str(dub)]
    if music:
        cmd += ["-i", str(bg_file)]
    if not burn:
        cmd += ["-i", str(en_srt), "-i", str(ar_srt)]
    cmd += pic_args
    graph = job.path("work", "filter_graph.txt")
    graph.write_text(mix + vchain, encoding="utf-8")
    cmd += ["-/filter_complex", graph.relative_to(job.dir).as_posix(), "-map", "[v]", "-map", "[a]"]
    if not burn:
        first_sub = 3 if music else 2
        cmd += ["-map", str(first_sub), "-map", str(first_sub + 1), "-c:s", "mov_text", "-metadata:s:s:0", f"language={ISO3.get(tgt, tgt)}",
                "-metadata:s:s:1", f"language={ISO3.get(src, src)}"]
    cmd += [*video_codec(s.video_crf), "-c:a", "aac", "-b:a", "192k",
            "-movflags", "+faststart", str(out)]
    # This generation has its own path; an open old output is never removed.
    subprocess.run(cmd, check=True, cwd=job.dir)
    timeline.write_meta(job, total, bool(plan), in_run, s.bed_nasheed if in_run["bed"] else "")
    # the dub's sound as an MP3, before any end card: as long as the original video, so it can go up on YouTube as
    # an extra audio track on the original Arabic upload (with the .srt as its subtitles)
    mp3 = output_dir / "dub.mp3"
    try:
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(out), "-vn", "-c:a", "libmp3lame", "-b:a", "192k",
                        str(mp3)], check=True, capture_output=True)
    except (subprocess.CalledProcessError, OSError) as e:
        print(f"mp3 not written: {e}")
        mp3 = None
    if getattr(s, "end_card", False):            # the deendub end card after the dub (Output settings)
        with_end_card(job, s, out, width, height)
    try:
        export_final(job, src, tgt, out, en_srt, ar_srt, mp3)
    except OSError as e:                          # the copies are a convenience: output/<lang>/ still has everything
        print(f"final folder not written: {e}")
    return [out, en_srt, ar_srt]


def last_video(job):
    """The finished video of this language's latest render, or None."""
    for rel in job.data.get("outputs") or []:
        p = job.dir / rel
        if p.suffix == ".mp4" and p.name.startswith("dubbed") and p.is_file():
            return p
    return None


def caption_inputs(job):
    """(units, duration, tail) the latest render captioned, or None for a render made before they were kept."""
    import json
    video = last_video(job)
    f = video and video.parent / CAPTION_INPUTS
    if not f or not f.is_file():
        return None
    try:
        d = json.loads(f.read_text(encoding="utf-8"))
        return d["units"], float(d["duration"]), float(d["tail"])
    except (OSError, ValueError, KeyError, TypeError):
        return None


def recaption(job, s, units, duration, tail):
    """Burn captions only: the source picture with the current caption settings (style, size, Top / Height, cover,
    languages), and the sound copied as it is from the latest render. No voices, mix or background are rebuilt, so
    it takes the time of one video encode. The new video goes in its own render folder like any render."""
    import shutil
    prev = last_video(job)
    if not prev:
        raise RuntimeError("There is no finished video to re-caption yet: create the video first.")
    width, height = video_size(job.source)
    tgt_code = direction_codes(job.data.get("direction") or "ar-en")[1]
    output_dir = new_render_dir(job, tgt_code)
    en_srt, ar_srt, pics, burn, deen, ass_target = subtitles(job, s, units, duration, tail, width, height, output_dir)
    total = duration + tail
    meta = job.data.get("timeline_meta") or {}
    plan = job.data.get("flex_plan") if meta.get("flex") else None      # retimed exactly as the sound was
    flex, vin = "", "0:v"
    if plan:
        flex, vin, _outs = flex_filters(plan, video_fps(job.source), "0:v", ())
    first_pic = 2 + (0 if burn else 2)
    vchain, pic_args = video_graph(job, s, vin, width, height, tail, burn, deen, ass_target, pics, first_pic)
    src, tgt = (job.data.get("direction") or "ar-en").split("-")
    out = output_dir / ("dubbed_burned.mp4" if burn else "dubbed.mp4")
    cmd = ["ffmpeg", "-v", "error", "-y", "-i", str(job.source), "-i", str(prev)]
    if not burn:
        cmd += ["-i", str(en_srt), "-i", str(ar_srt)]
    cmd += pic_args
    graph = job.path("work", "filter_graph.txt")
    graph.write_text(flex + vchain if flex else vchain[1:], encoding="utf-8")
    # the old video's sound up to where its end card (if any) begins; the card is added again below
    cmd += ["-/filter_complex", graph.relative_to(job.dir).as_posix(), "-map", "[v]", "-map", "1:a:0", "-t", f"{total:.3f}"]
    if not burn:
        cmd += ["-map", "2", "-map", "3", "-c:s", "mov_text", "-metadata:s:s:0", f"language={ISO3.get(tgt, tgt)}",
                "-metadata:s:s:1", f"language={ISO3.get(src, src)}"]
    cmd += [*video_codec(s.video_crf), "-c:a", "copy", "-movflags", "+faststart", str(out)]
    subprocess.run(cmd, check=True, cwd=job.dir)
    mp3 = None
    if (prev.parent / "dub.mp3").is_file():       # same sound: the MP3 of the last render still fits
        mp3 = output_dir / "dub.mp3"
        shutil.copy2(prev.parent / "dub.mp3", mp3)
    if getattr(s, "end_card", False):
        with_end_card(job, s, out, width, height)
    try:
        export_final(job, src, tgt, out, en_srt, ar_srt, mp3)
    except OSError as e:
        print(f"final folder not written: {e}")
    return [out, en_srt, ar_srt]
