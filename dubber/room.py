"""Match the room: give the dub the echo of the room the original was recorded in.

The original's voice (the source minus the MDX background, when there is one) is measured where the speaker stops:
how loud the echo still is 300, 500 and 700 ms after a sentence ends, and its tone there. A hall impulse response is
built from that (noise in the tail's tone, decaying at the measured rate) and mixed under the dub at the level that
gives the dub the same tail. Tested on job youtube_com_20261031-160553 (a ~2.2 s hall): original tail -19/-25/-31 dB,
dub before -41/-66/-84 dB, after -18/-24/-31 dB. Only numpy and soundfile; ffmpeg prepares the voice estimate.
"""
import json
import subprocess

import numpy as np
import soundfile as sf

FRAME_S = 0.01                 # 10 ms frames
MARKS = (30, 50, 70)           # frames after a sentence end where the tail is compared (+300, +500, +700 ms)
MIN_PAUSES = 3                 # fewer sentence ends than this in the original: too little to measure
DRY_TAIL_DB = -35.0            # original tail at +300 ms below this: a dry room, nothing to add
MAX_IR_S = 4.0


def _frame_db(x, sr):
    """Per-10 ms power in dB, smoothed over 20 ms (two frames)."""
    hop = int(sr * FRAME_S)
    n = len(x) // hop
    p = np.mean(x[:n * hop].astype(np.float64).reshape(n, hop) ** 2, axis=1)
    p = np.convolve(p, [0.5, 0.5], "same")
    return 10 * np.log10(p + 1e-12)


def _sentence_ends(e):
    """Frames where loud speech stops and nothing loud follows for 700 ms but its own decay."""
    peak = np.percentile(e, 95)
    out, i = [], 30
    while i < len(e) - 80:
        if np.mean(e[i - 30:i]) > peak - 8 and e[i] > peak - 12 and np.max(e[i + 10:i + 70]) < e[i] - 6:
            out.append(i)
            i += 80
        else:
            i += 1
    return out


def _tail(e, ends):
    """Median level at +300/+500/+700 ms after each sentence end, relative to the 300 ms before it."""
    rows = [[np.mean(e[i + a:i + a + 5]) - np.mean(e[i - 30:i]) for a in MARKS] for i in ends]
    return np.median(np.array(rows), axis=0)


def _voice_estimate(job, sr):
    """The original's voice at sr, mono: the source minus the MDX background when it's there, else the source."""
    out = job.path("work", f"room_voice{sr}.wav")
    bg = job.path("work", "background44.wav")
    if bg.exists():
        graph = (f"[0:a]aformat=channel_layouts=mono,aresample={sr}[a];"
                 f"[1:a]aformat=channel_layouts=mono,aresample={sr}[b];"
                 "[a][b]amix=inputs=2:weights=1 -1:normalize=0:duration=first[v]")
        cmd = ["ffmpeg", "-v", "error", "-y", "-i", str(job.source), "-i", str(bg), "-filter_complex", graph,
               "-map", "[v]", "-c:a", "pcm_f32le", str(out)]
    else:
        cmd = ["ffmpeg", "-v", "error", "-y", "-i", str(job.source), "-vn", "-ac", "1", "-ar", str(sr),
               "-c:a", "pcm_f32le", str(out)]
    subprocess.run(cmd, check=True, capture_output=True)
    return out


def _identity(job):
    parts = []
    for p in (job.source, job.path("work", "background44.wav")):
        try:
            st = p.stat()
            parts.append([str(p), st.st_size, st.st_mtime_ns])
        except OSError:
            parts.append([str(p), None])
    return parts


def measure(job, sr, log=print):
    """The original's room, cached in work/room.json: {"rt60", "tail", "tone": [freqs, power]} or {"dry": reason}."""
    cache = job.path("work", "room.json")
    key = _identity(job)
    try:
        saved = json.loads(cache.read_text(encoding="utf-8"))
        if saved.get("identity") == key and saved.get("sr") == sr:
            return saved
    except (OSError, ValueError):
        pass
    voice_path = _voice_estimate(job, sr)
    try:
        v, _ = sf.read(voice_path, dtype="float32")
    finally:
        voice_path.unlink(missing_ok=True)
    v = v.mean(1) if v.ndim > 1 else v
    e = _frame_db(v, sr)
    ends = _sentence_ends(e)
    result = {"identity": key, "sr": sr, "pauses": len(ends)}
    if len(ends) < MIN_PAUSES:
        result["dry"] = f"only {len(ends)} clear sentence ends to measure"
    else:
        tail = _tail(e, ends)
        result["tail"] = [round(float(t), 2) for t in tail]
        slope = (tail[2] - tail[0]) / ((MARKS[2] - MARKS[0]) * FRAME_S)      # dB per second, negative
        if tail[0] < DRY_TAIL_DB:
            result["dry"] = f"the original is dry (its echo is {tail[0]:.0f} dB 300 ms after a sentence)"
        elif slope >= -1:
            result["dry"] = "the original's pauses don't fade (music or other sound under them), so no echo to measure"
        else:
            result["rt60"] = round(float(min(max(-60 / slope, 0.3), MAX_IR_S)), 3)
            hop, nfft = int(sr * FRAME_S), 1024
            power = np.zeros(nfft // 2 + 1)
            win = np.hanning(nfft)
            for i in ends:
                seg = v[(i + MARKS[0]) * hop:(i + MARKS[2]) * hop]
                for k in range(0, len(seg) - nfft, nfft // 2):
                    power += np.abs(np.fft.rfft(seg[k:k + nfft] * win)) ** 2
            result["tone"] = [np.fft.rfftfreq(nfft, 1 / sr).round(1).tolist(), (power / power.max()).tolist()]
    cache.write_text(json.dumps(result), encoding="utf-8")
    return result


def impulse(room, sr):
    """Noise in the tail's tone, decaying at the room's rate, after a 12 ms pre-delay; unit energy."""
    rt60 = room["rt60"]
    n = int(sr * min(rt60 * 1.3, MAX_IR_S))
    noise = np.fft.rfft(np.random.default_rng(0).standard_normal(n))
    freqs, power = (np.array(a) for a in room["tone"])
    noise *= np.sqrt(np.interp(np.fft.rfftfreq(n, 1 / sr), freqs, power))
    ir = np.fft.irfft(noise, n) * np.exp(-6.91 * np.arange(n) / sr / rt60)
    ir = np.concatenate([np.zeros(int(0.012 * sr)), ir])
    return (ir / np.sqrt(np.sum(ir ** 2))).astype(np.float32)


def convolve(x, ir, block=1 << 18):
    """Overlap-add FFT convolution, trimmed to len(x)."""
    nfft = 1 << int(np.ceil(np.log2(block + len(ir) - 1)))
    H = np.fft.rfft(ir, nfft)
    out = np.zeros(len(x) + nfft, dtype=np.float32)
    for k in range(0, len(x), block):
        seg = x[k:k + block]
        out[k:k + nfft] += np.fft.irfft(np.fft.rfft(seg, nfft) * H, nfft).astype(np.float32)
    return out[:len(x)]


def wet_level(dry, wet, sr, target):
    """The wet gain (dB) whose tail after the dub's own sentence ends comes closest to the original's."""
    hop = int(sr * FRAME_S)
    n = len(dry) // hop
    d, w = dry[:n * hop].reshape(n, hop).astype(np.float64), wet[:n * hop].reshape(n, hop).astype(np.float64)
    pd, pw, pc = (np.mean(a, axis=1) for a in (d * d, w * w, d * w))
    ends = _sentence_ends(_frame_db(dry, sr))
    if not ends:
        return None
    best = None
    for g_db in np.arange(-40.0, 1.0, 1.0):
        g = 10 ** (g_db / 20)
        p = np.convolve(pd + g * g * pw + 2 * g * pc, [0.5, 0.5], "same")
        err = float(np.sum((_tail(10 * np.log10(np.maximum(p, 0) + 1e-12), ends) - np.array(target)) ** 2))
        if best is None or err < best[0]:
            best = (err, g_db)
    return best[1]


def apply(job, dub_path, log=print):
    """work/dub_room.wav: the dub with the original's room echo, at the dub's loudness. Returns the dub unchanged
    when the original has no measurable echo."""
    info = sf.info(str(dub_path))
    room = measure(job, info.samplerate, log)
    if room.get("dry"):
        log(f"  Match the room: {room['dry']}; dub left as it is")
        return dub_path
    dry, sr = sf.read(str(dub_path), dtype="float32")
    dry = dry.mean(1) if dry.ndim > 1 else dry
    wet = convolve(dry, impulse(room, sr))
    g_db = wet_level(dry, wet, sr, room["tail"])
    if g_db is None:
        log("  Match the room: the dub has no pauses to measure; dub left as it is")
        return dub_path
    mix = dry + wet * np.float32(10 ** (g_db / 20))
    mix *= np.float32(np.sqrt(np.mean(dry.astype(np.float64) ** 2) / max(np.mean(mix.astype(np.float64) ** 2), 1e-12)))
    out = job.path("work", "dub_room.wav")
    sf.write(str(out), mix, sr, subtype="FLOAT")
    log(f"  Match the room: {room['rt60']:.1f} s echo at {g_db:.0f} dB (original tail {room['tail']})")
    return out
