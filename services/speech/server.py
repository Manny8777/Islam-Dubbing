"""Speech engine for Islamic Talk Dubbing: faster-whisper ASR, Kokoro stock voices and (optional) SILMA voice cloning.

The dubbing app starts this automatically (see dubber/engines.py). Run it by hand with:  python server.py
API (default http://127.0.0.1:49170; HOST / PORT env vars change it):
  GET  /health                     status, GPU memory, which models are loaded
  POST /asr                        speech -> text with segment + word timings
  POST /tts                        text -> WAV (engine=silma with a reference wav for cloning,
                                   or engine=kokoro with a stock voice such as am_michael)
  POST /v1/audio/transcriptions    OpenAI-compatible ASR
  POST /v1/audio/speech            OpenAI-compatible TTS
  GET  /docs                       interactive API docs

Models load on first use and are released after IDLE_UNLOAD_S seconds without requests (or on POST /unload),
so the GPU is shared with the translation model instead of being held permanently.
SILMA is optional: install it separately (see services/speech/README.md); without it, engine=silma returns an error.
"""
import os
import sys
import site

ROOT = os.path.dirname(os.path.abspath(__file__))
os.environ.setdefault("HF_HOME", os.path.join(ROOT, "cache", "hf"))
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

# faster-whisper (CTranslate2) needs cuBLAS 12 and cuDNN 9 DLLs; they come from NVIDIA's pip wheels.
for sp in site.getsitepackages():
    for sub in ("nvidia/cublas/bin", "nvidia/cudnn/bin", "nvidia/cuda_runtime/bin", "torch/lib"):
        d = os.path.join(sp, sub)
        if os.path.isdir(d) and hasattr(os, "add_dll_directory"):     # Windows only
            os.add_dll_directory(d)
            os.environ["PATH"] = d + os.pathsep + os.environ["PATH"]

import base64
import json
import gc
import io
import re
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Optional

import numpy as np
import soundfile as sf
import torch
import torchaudio


def _sf_load(path, *a, **k):
    """torchaudio 2.9+ reads audio through torchcodec, which needs shared FFmpeg DLLs that most Windows
    installs lack. SILMA only loads plain WAV samples, so read them with soundfile instead."""
    data, sr = sf.read(path, dtype="float32", always_2d=True)
    return torch.from_numpy(data.T.copy()), sr


torchaudio.load = _sf_load

import aligner
import recognisers
from model_runtime import ModelRuntime
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse, PlainTextResponse, Response
from starlette.datastructures import UploadFile
from starlette.concurrency import run_in_threadpool

WHISPER_MODEL = os.environ.get("WHISPER_MODEL", "large-v3")
WHISPER_COMPUTE = os.environ.get("WHISPER_COMPUTE", "int8_float16")
IDLE_UNLOAD_S = int(os.environ.get("IDLE_UNLOAD_S", "600"))
TOKEN = os.environ.get("WORKER_TOKEN", "")

app = FastAPI(title="speech-worker", version="1.0")
runtime = ModelRuntime()
# Keep the former one-model policy on smaller cards; a 16 GB GPU has room for these three analysis models.
PARALLEL_ANALYSIS = (torch.cuda.is_available() and torch.cuda.get_device_properties(0).total_memory >= 14 * 2**30
                     and os.environ.get("SPEECH_PARALLEL_ANALYSIS", "1") != "0")
models = {"whisper": None, "silma": None, "kokoro": {}}
last_used = {"t": time.time()}


# ---------------------------------------------------------------- model loading
WHISPER_CACHE = os.environ.get("WHISPER_CACHE", os.path.join(ROOT, "cache", "whisper"))


def get_whisper(name=None):
    """Load the requested Whisper model (any faster-whisper size or CTranslate2 repo id). One stays loaded at a time."""
    name = name if name and name not in ("whisper-1",) else WHISPER_MODEL
    if models["whisper"] is not None and models["whisper"][0] != name:
        models["whisper"] = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    if models["whisper"] is None:
        from faster_whisper import WhisperModel
        cuda = torch.cuda.is_available()
        models["whisper"] = (name, WhisperModel(name, device="cuda" if cuda else "cpu",
                                                compute_type=WHISPER_COMPUTE if cuda else "int8",
                                                download_root=WHISPER_CACHE))
    return models["whisper"][1]


def get_silma():
    if models["silma"] is None:
        from silma_tts.api import SilmaTTS
        models["silma"] = SilmaTTS()
    return models["silma"]


def get_kokoro(lang_code):
    if lang_code not in models["kokoro"]:
        from kokoro import KPipeline
        models["kokoro"][lang_code] = KPipeline(lang_code=lang_code, repo_id="hexgrad/Kokoro-82M")
    return models["kokoro"][lang_code]


DIAR_REPO = os.environ.get("DIAR_MODEL", "nvidia/Nemotron-3-Diarization")


def get_diarizer():
    """NVIDIA Nemotron 3 Diarization (~100M parameters, ~0.4 GB of VRAM; OpenMDW-1.1): who speaks when, up to 8
    voices. Offline, the forward cuts a whole recording into chunks itself and keeps the voices apart with a speaker
    cache, so any length works."""
    if models.get("diar") is None:
        from transformers import AutoModelForAudioFrameClassification, AutoProcessor
        proc = AutoProcessor.from_pretrained(DIAR_REPO)
        net = AutoModelForAudioFrameClassification.from_pretrained(
            DIAR_REPO, device_map="cuda" if torch.cuda.is_available() else "cpu").eval()
        models["diar"] = (proc, net)
    return models["diar"]


def unload_all():
    recognisers.unload()
    aligner.unload()
    models["diar"] = None
    models["whisper"] = None
    models["silma"] = None
    models["kokoro"] = {}
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def idle_reaper():
    while True:
        time.sleep(30)
        loaded = (models["whisper"] or models["silma"] or models["kokoro"] or models.get("diar")
                  or recognisers._state["runner"] or aligner.loaded())
        if loaded and time.time() - last_used["t"] > IDLE_UNLOAD_S:
            with runtime.exclusive(blocking=False) as acquired:
                if acquired and time.time() - last_used["t"] > IDLE_UNLOAD_S:
                    unload_all()
                    print(f"[idle] unloaded models after {IDLE_UNLOAD_S}s", flush=True)


threading.Thread(target=idle_reaper, daemon=True).start()


# ---------------------------------------------------------------- request helpers
async def read_args(request: Request) -> dict:
    """Merge query params, JSON body and multipart/form fields into one dict."""
    args = dict(request.query_params)
    ctype = request.headers.get("content-type", "")
    if "application/json" in ctype:
        body = await request.json()
        if isinstance(body, dict):
            args.update(body)
    elif "multipart/form-data" in ctype or "application/x-www-form-urlencoded" in ctype:
        form = await request.form()
        for k, v in form.multi_items():
            args[k] = v
    return args


async def audio_bytes(args: dict, *names) -> Optional[bytes]:
    for n in names:
        v = args.get(n)
        if v is None or v == "":
            continue
        if isinstance(v, UploadFile):
            return await v.read()
        if isinstance(v, str):
            if v.startswith("data:"):
                v = v.split(",", 1)[1]
            if os.path.isfile(v):
                with open(v, "rb") as f:
                    return f.read()
            try:
                return base64.b64decode(v, validate=True)
            except Exception:
                raise HTTPException(400, f"'{n}' must be an uploaded file, a base64 string or a local path")
    return None


def to_tempfile(data: bytes, suffix=".wav") -> str:
    os.makedirs(os.path.join(ROOT, "cache"), exist_ok=True)
    fd, path = tempfile.mkstemp(suffix=suffix, dir=os.path.join(ROOT, "cache"))
    with os.fdopen(fd, "wb") as f:
        f.write(data)
    return path


def flag(v, default):
    if v is None or v == "":
        return default
    return str(v).lower() in ("1", "true", "yes", "on")


def check_token(request: Request):
    if TOKEN and request.headers.get("authorization", "") != f"Bearer {TOKEN}":
        raise HTTPException(401, "missing or wrong bearer token")


def wav_response(wav, sr, engine, extra=None):
    buf = io.BytesIO()
    sf.write(buf, np.asarray(wav, dtype=np.float32), sr, format="WAV", subtype="PCM_16")
    headers = {"X-Engine": engine, "X-Sample-Rate": str(sr), "X-Duration": f"{len(wav) / sr:.3f}"}
    headers.update(extra or {})
    return Response(buf.getvalue(), media_type="audio/wav", headers=headers)


# ---------------------------------------------------------------- ASR
def transcribe(path, language=None, task="transcribe", word_timestamps=True, vad=True, beam_size=5,
               initial_prompt=None, model_name=None):
    model = get_whisper(model_name)
    segs, info = model.transcribe(path, language=language or None, task=task, beam_size=beam_size,
                                  word_timestamps=word_timestamps, vad_filter=vad,
                                  initial_prompt=initial_prompt or None)
    out = []
    for s in segs:
        seg = {"id": s.id, "start": round(s.start, 3), "end": round(s.end, 3), "text": s.text.strip()}
        if word_timestamps and s.words:
            seg["words"] = [{"start": round(w.start, 3), "end": round(w.end, 3), "word": w.word,
                             "probability": round(w.probability, 4)} for w in s.words]
        out.append(seg)
    return {"text": " ".join(s["text"] for s in out).strip(), "language": info.language,
            "language_probability": round(info.language_probability, 4),
            "duration": round(info.duration, 3), "segments": out}


def srt(segments, vtt=False):
    def ts(t):
        h, rem = divmod(t, 3600)
        m, s = divmod(rem, 60)
        sep = "." if vtt else ","
        return f"{int(h):02d}:{int(m):02d}:{int(s):02d}{sep}{int(round((s % 1) * 1000)):03d}"
    lines = ["WEBVTT", ""] if vtt else []
    for i, s in enumerate(segments, 1):
        if not vtt:
            lines.append(str(i))
        lines += [f"{ts(s['start'])} --> {ts(s['end'])}", s["text"], ""]
    return "\n".join(lines)


def perform_asr(path, args):
    queued = time.time()
    name = args.get("model")
    addon = recognisers.is_addon(name)
    lane = ("addon" if addon else "whisper") if PARALLEL_ANALYSIS else "analysis"
    with runtime.operation(lane):
        last_used["t"] = time.time()
        started = time.time()
        with runtime.load_lock:
            loading = time.monotonic()
            if addon:
                if not PARALLEL_ANALYSIS:
                    models["whisper"] = None
                was_loaded = recognisers._state["name"] == name
                recognisers.get(name)
            else:
                if not PARALLEL_ANALYSIS:
                    recognisers.unload()
                requested = name if name and name != "whisper-1" else WHISPER_MODEL
                was_loaded = models["whisper"] is not None and models["whisper"][0] == requested
                get_whisper(name)
            load_seconds = time.monotonic() - loading
        inference = time.monotonic()
        if addon:
            result = recognisers.transcribe(path, name, args.get("language") or "ar",
                                            cohere_batch_size=args.get("cohere_batch_size"),
                                            vad=flag(args.get("vad_filter"), True))
            result["model"] = name
        else:
            result = transcribe(path, language=args.get("language"), task=args.get("task", "transcribe"),
                                word_timestamps=flag(args.get("word_timestamps"), True),
                                vad=flag(args.get("vad_filter"), True), beam_size=int(args.get("beam_size", 5)),
                                initial_prompt=args.get("initial_prompt") or args.get("prompt"), model_name=name)
            result["model"] = models["whisper"][0]
        finished = time.time()
        result["processing_seconds"] = round(finished - queued, 2)
        result["timings"] = {"started": started, "ended": finished, "warm": was_loaded,
                             "load_seconds": round(load_seconds, 3),
                             "inference_seconds": round(time.monotonic() - inference, 3)}
        last_used["t"] = finished
        return result


async def run_asr(request: Request):
    check_token(request)
    args = await read_args(request)
    data = await audio_bytes(args, "file", "audio", "audio_file", "audio_b64")
    if not data:
        raise HTTPException(400, "send the audio as multipart field 'file' (or 'audio'), or base64 in 'audio_b64'")
    path = to_tempfile(data, suffix=".audio")
    try:
        result = await run_in_threadpool(perform_asr, path, args)
    finally:
        os.remove(path)
    return result, args


@app.post("/vad")
async def vad(request: Request):
    """Where speech is, from the audio itself (Silero VAD): the pauses between regions are real silences,
    whatever the recogniser says. Fields: file, min_silence_ms (300), max_s (30), pad_ms (80)."""
    check_token(request)
    args = await read_args(request)
    data = await audio_bytes(args, "file", "audio")
    if not data:
        raise HTTPException(400, "missing 'file'")
    path = to_tempfile(data)
    try:
        audio = recognisers.load_audio(path)
        regions = recognisers.vad_chunks(audio, max_s=float(args.get("max_s", 30)),
                                         min_silence_ms=int(args.get("min_silence_ms", 300)),
                                         pad_ms=int(args.get("pad_ms", 80)))
    finally:
        os.remove(path)
    return {"regions": [[round(a, 3), round(b, 3)] for a, b in regions], "duration": round(len(audio) / recognisers.SR, 3)}


def perform_diarize(path):
    audio = recognisers.load_audio(path)
    t0 = time.time()
    with runtime.operation("diarize" if PARALLEL_ANALYSIS else "analysis"):
        last_used["t"] = time.time()
        started = time.time()
        with runtime.load_lock:
            loading = time.monotonic()
            was_loaded = models.get("diar") is not None
            proc, net = get_diarizer()
            load_seconds = time.monotonic() - loading
        inference = time.monotonic()
        rate = proc.feature_extractor.sampling_rate
        batch = proc(audio, sampling_rate=rate).to(net.device, dtype=net.dtype)
        with torch.inference_mode():
            logits = net(**batch).logits
        spans = proc.extract_speaker_dict(logits, batch.attention_mask)[0]
        probs = logits[0].float()
        probs = (probs if float(probs.min()) >= 0 and float(probs.max()) <= 1 else probs.sigmoid()).cpu().numpy()
        finished = time.time()
        inference_seconds = time.monotonic() - inference
        last_used["t"] = finished
    voices = sorted({int(s["Speaker"]) for s in spans})
    step = 4                                     # 10 ms frames, sent every 40 ms
    frame_s = len(audio) / recognisers.SR / max(1, probs.shape[0])
    return {"hop": round(frame_s * step, 5), "voices": voices,
            "probs": [[round(float(x), 3) for x in row[voices]] for row in probs[::step]],
            "segments": [[round(float(s["Start"]), 3), round(float(s["End"]), 3), voices.index(int(s["Speaker"]))]
                         for s in spans],
            "processing_seconds": round(time.time() - t0, 2),
            "timings": {"started": started, "ended": finished, "warm": was_loaded,
                        "load_seconds": round(load_seconds, 3), "inference_seconds": round(inference_seconds, 3)}}


@app.post("/diarize")
async def diarize(request: Request):
    check_token(request)
    args = await read_args(request)
    data = await audio_bytes(args, "file", "audio")
    if not data:
        raise HTTPException(400, "missing 'file'")
    path = to_tempfile(data)
    try:
        return await run_in_threadpool(perform_diarize, path)
    finally:
        os.remove(path)


def perform_analysis(path, args):
    started = time.monotonic()
    word_args = {"model": WHISPER_MODEL, "language": args.get("language") or "ar",
                 "beam_size": 5, "vad_filter": "false", "word_timestamps": "true"}
    with ThreadPoolExecutor(max_workers=3, thread_name_prefix="speech-analysis") as pool:
        primary = pool.submit(perform_asr, path, args)
        words = pool.submit(perform_asr, path, word_args)
        speakers = pool.submit(perform_diarize, path)
        result = {"asr": primary.result(), "warnings": []}
        for name, future in (("words", words), ("diarization", speakers)):
            try:
                result[name] = future.result()
            except Exception as error:
                # Preserve the existing speaker/timing fallback in the app.
                result[name] = None
                result["warnings"].append(f"{name}: {type(error).__name__}: {str(error)[:180]}")
    result["wall_seconds"] = round(time.monotonic() - started, 3)
    return result


@app.post("/analyze")
async def analyze(request: Request):
    check_token(request)
    if not PARALLEL_ANALYSIS:
        raise HTTPException(409, "Parallel analysis is disabled on this worker; use the serial endpoints.")
    args = await read_args(request)
    if not recognisers.is_addon(args.get("model")):
        raise HTTPException(400, "Parallel analysis requires an addon recognizer such as Cohere.")
    data = await audio_bytes(args, "file", "audio")
    if not data:
        raise HTTPException(400, "missing 'file'")
    path = to_tempfile(data)
    try:
        return await run_in_threadpool(perform_analysis, path, args)
    finally:
        os.remove(path)


LANG_MODEL = os.environ.get("LANG_MODEL", "base")
lang_lock = threading.Lock()


@app.post("/lang")
async def lang(request: Request):
    """Which language is spoken in `file`: {"language", "probability", "text", "arabic_share"} (share of Arabic
    letters in what it heard: the overall language guess alone calls accented English with Arabic names "ar"). A small
    Whisper on the CPU, kept
    loaded in RAM, so checking a dubbed take never pushes the GPU recogniser (Cohere, large-v3) out of VRAM."""
    check_token(request)
    args = await read_args(request)
    data = await audio_bytes(args, "file", "audio")
    if not data:
        raise HTTPException(400, "missing 'file'")
    path = to_tempfile(data)
    try:
        with lang_lock:
            if models.get("lang") is None:
                from faster_whisper import WhisperModel
                models["lang"] = WhisperModel(LANG_MODEL, device="cpu", compute_type="int8", download_root=WHISPER_CACHE)
            # language=xx: transcribe as that language (checking a French take says its words), else guess
            # (a Simplified-Chinese prompt: Whisper otherwise writes Mandarin in Traditional characters at random)
            want_words = str(args.get("word_timestamps", "")).lower() == "true"     # where each word is said
            segs, info = models["lang"].transcribe(path, beam_size=1, without_timestamps=not want_words,
                                                   word_timestamps=want_words,
                                                   language=(args.get("language") or None),
                                                   initial_prompt="以下是普通话的句子。" if args.get("language") == "zh" else None)
            segs = list(segs)
            text = " ".join(s.text for s in segs).strip()        # what is actually said, in its own script
            words = [[round(w.start, 2), round(w.end, 2), w.word.strip()] for s in segs for w in (s.words or [])]
    finally:
        os.remove(path)
    arabic = len(re.findall(r"[؀-ۿ]", text))
    latin = len(re.findall(r"[A-Za-z]", text))
    return {"language": info.language, "probability": round(float(info.language_probability), 3), "text": text,
            "words": words,
            "arabic_share": round(arabic / (arabic + latin), 3) if arabic + latin else None}


def perform_align(path, windows, language):
    with runtime.operation("align"):
        last_used["t"] = time.time()
        started = time.monotonic()
        with runtime.load_lock:
            aligner.load(language)
        words = aligner.align(recognisers.load_audio(path), windows, language)
        last_used["t"] = time.time()
        return {"words": words, "model": aligner.MODELS[language], "seconds": round(time.monotonic() - started, 2)}


@app.post("/align")
async def align(request: Request):
    """Forced alignment (aligner.py). Fields: file (the audio), language (ar | en), windows: JSON
    [{"start": s, "end": s, "words": [...]}, ...]. Returns {"words": [[[start, end, score] | null per word] per window]}."""
    check_token(request)
    args = await read_args(request)
    data = await audio_bytes(args, "file", "audio")
    if not data:
        raise HTTPException(400, "missing 'file'")
    language = args.get("language") or "ar"
    if language not in aligner.MODELS:
        raise HTTPException(400, f"no aligner for {language!r}")
    try:
        windows = json.loads(args.get("windows") or "[]")
    except ValueError:
        raise HTTPException(400, "'windows' must be JSON")
    path = to_tempfile(data)
    try:
        return await run_in_threadpool(perform_align, path, windows, language)
    finally:
        os.remove(path)


@app.post("/asr")
async def asr(request: Request):
    r, args = await run_asr(request)
    fmt = args.get("response_format", "json")
    if fmt == "srt":
        return PlainTextResponse(srt(r["segments"]))
    if fmt == "vtt":
        return PlainTextResponse(srt(r["segments"], vtt=True))
    if fmt == "text":
        return PlainTextResponse(r["text"])
    return r


@app.post("/v1/audio/transcriptions")
async def openai_transcriptions(request: Request):
    r, args = await run_asr(request)
    fmt = args.get("response_format", "json")
    if fmt == "verbose_json":
        return r
    if fmt == "srt":
        return PlainTextResponse(srt(r["segments"]))
    if fmt == "vtt":
        return PlainTextResponse(srt(r["segments"], vtt=True))
    if fmt == "text":
        return PlainTextResponse(r["text"])
    return {"text": r["text"]}


# ---------------------------------------------------------------- TTS
DEFAULT_REF = None


def default_reference():
    global DEFAULT_REF
    if DEFAULT_REF is None:
        from importlib.resources import files
        d = files("silma_tts").joinpath("infer/ref_audio_samples")
        wav = next((str(p) for p in d.iterdir() if str(p).endswith("ar.ref.24k.wav")), None)
        DEFAULT_REF = (wav, "ويدقق النظر في القرآن الكريم وسائر الكتب السماوية ويتبع مسالك الرسل العظام عليهم الصلاة والسلام.")
    return DEFAULT_REF


def tts_silma(text, ref_path, ref_text, speed, seed, nfe_step=16, cfg_strength=2.0, sway=-1.0, tashkeel=True):
    if not ref_path:
        ref_path, ref_text = default_reference()
    elif not ref_text:
        # Transcribe the reference with faster-whisper instead of letting SILMA load a second ASR model.
        ref_text = transcribe(ref_path, word_timestamps=False)["text"]
    # nfe_step: more flow-matching steps = cleaner, less smeared speech (slower). cfg_strength: how closely it follows
    # the text (higher = crisper words, too high = harsh). force_tashkeel adds Arabic diacritics: off for English text.
    wav, sr, _ = get_silma().infer(ref_file=ref_path, ref_text=ref_text, gen_text=text, seed=seed, speed=speed,
                                   nfe_step=int(nfe_step), cfg_strength=float(cfg_strength),
                                   sway_sampling_coef=float(sway), force_tashkeel=bool(tashkeel))
    return wav, sr


# Say "Allah" the Arabic way (with shadda: doubled L, stress on the long second syllable), not the anglicized "AL-uh".
# SILMA knows Arabic, and a hyphen splits the doubled L. Kokoro is English-only and can't produce it from any phoneme
# spelling, so for Kokoro lines the word is spoken by SILMA cloning that same Kokoro voice, and spliced in.
ALLAH_RE = re.compile(r"\bAllah(?:['’]s)?\b", re.IGNORECASE)
KOKORO_REF_TEXT = "In the name of God, the Most Gracious, the Most Merciful. Praise be to the Lord of all the worlds."
allah_cache = {}


def arabic_allah(text):
    return ALLAH_RE.sub(lambda m: "Al-lah" + m.group(0)[5:], text)


def kokoro_raw(text, voice, speed):
    lang_code = voice[0] if voice[0] in "abefhijpz" else "a"
    chunks = [a for _, _, a in get_kokoro(lang_code)(text, voice=voice, speed=speed)]
    return np.concatenate([c.cpu().numpy() if hasattr(c, "cpu") else np.asarray(c) for c in chunks]) if chunks else None


def trim_silence(wav, sr, pad=0.03):
    loud = np.flatnonzero(np.abs(wav) > 0.02 * (np.abs(wav).max() or 1))
    if not len(loud):
        return wav
    p = int(pad * sr)
    return wav[max(loud[0] - p, 0):loud[-1] + p]


def rms(x):
    return float(np.sqrt(np.mean(np.square(x)))) if len(x) else 0.0


def silma_allah(word, voice, speed):
    """The word as SILMA says it, in the given Kokoro voice (cached per voice, speed and form)."""
    key = (voice, round(speed, 2), word.lower())
    if key not in allah_cache:
        ref = kokoro_raw(KOKORO_REF_TEXT, voice, 1.0)
        ref_path = to_tempfile(b"")
        sf.write(ref_path, ref, 24000)
        try:
            wav, sr = tts_silma(arabic_allah(word) + ".", ref_path, KOKORO_REF_TEXT, speed, 7, nfe_step=32,
                                tashkeel=False)
        finally:
            os.remove(ref_path)
        wav = np.asarray(wav, dtype=np.float32)
        if sr != 24000:
            wav = torchaudio.functional.resample(torch.from_numpy(wav), sr, 24000).numpy()
        allah_cache[key] = trim_silence(wav, 24000)
    return allah_cache[key]


def tts_kokoro(text, voice, speed):
    voice = voice or "am_michael"
    parts, pos = [], 0
    for m in ALLAH_RE.finditer(text):
        parts += [("kokoro", text[pos:m.start()]), ("silma", m.group(0))]
        pos = m.end()
    parts.append(("kokoro", text[pos:]))
    pieces, gap = [], np.zeros(int(0.04 * 24000), dtype=np.float32)
    for kind, chunk in parts:
        if kind == "silma":
            pieces.append(("silma", silma_allah(chunk, voice, speed)))
        elif any(ch.isalnum() for ch in chunk):
            wav = kokoro_raw(chunk.strip(), voice, speed)
            if wav is not None:
                pieces.append(("kokoro", trim_silence(wav, 24000, pad=0.05)))
    if not pieces:
        raise HTTPException(400, "kokoro produced no audio for this text")
    level = rms(np.concatenate([w for k, w in pieces if k == "kokoro"] or [pieces[0][1]]))
    out = []
    for kind, wav in pieces:
        if kind == "silma" and rms(wav) and level:
            wav = wav * (level / rms(wav))
        out += [wav, gap]
    return np.clip(np.concatenate(out[:-1]), -1, 1).astype(np.float32), 24000


async def run_tts(request: Request, openai=False):
    check_token(request)
    args = await read_args(request)
    text = (args.get("input") if openai else None) or args.get("text") or args.get("input") or args.get("gen_text")
    if not text or not str(text).strip():
        raise HTTPException(400, "missing 'text'")
    engine = str(args.get("engine") or args.get("model") or "silma").lower()
    engine = "kokoro" if "kokoro" in engine else "silma"
    text = str(text) if engine == "kokoro" else arabic_allah(str(text))
    voice = args.get("voice")
    speed = float(args.get("speed", 1.0))
    seed = int(args["seed"]) if str(args.get("seed", "")).lstrip("-").isdigit() else None
    ref_data = await audio_bytes(args, "ref_audio", "reference", "reference_audio", "ref_wav", "speaker_wav",
                                 "ref_audio_b64", "reference_wav")
    ref_path = to_tempfile(ref_data) if ref_data else None
    t0 = time.time()
    try:
        with runtime.exclusive():
            last_used["t"] = time.time()
            if engine == "kokoro":
                wav, sr = tts_kokoro(str(text), voice if voice and voice != "alloy" else None, speed)
            else:
                english = not any("؀" <= ch <= "ۿ" for ch in str(text))
                wav, sr = tts_silma(str(text), ref_path, args.get("ref_text") or args.get("reference_text"), speed, seed,
                                    nfe_step=args.get("nfe_step") or 16, cfg_strength=args.get("cfg_strength") or 2.0,
                                    sway=args.get("sway") or -1.0,
                                    tashkeel=flag(args.get("tashkeel"), not english))
            last_used["t"] = time.time()
    finally:
        if ref_path:
            os.remove(ref_path)
    return wav_response(wav, sr, engine, {"X-Processing-Seconds": f"{time.time() - t0:.2f}"})


@app.post("/tts")
async def tts(request: Request):
    return await run_tts(request)


@app.post("/v1/audio/speech")
async def openai_speech(request: Request):
    return await run_tts(request, openai=True)


# ---------------------------------------------------------------- health
@app.get("/health")
def health():
    gpu = {}
    if torch.cuda.is_available():
        free, total = torch.cuda.mem_get_info()
        gpu = {"name": torch.cuda.get_device_name(0), "vram_free_mb": free // 2**20, "vram_total_mb": total // 2**20}
    return {"status": "ok", "gpu": gpu, "engines": ["silma", "kokoro"],
            "asr_model": WHISPER_MODEL, "asr_compute_type": WHISPER_COMPUTE, "asr_switchable": True,
            "asr_addons": recognisers.available(), "aligner": aligner.languages(),
            "asr_loaded": models["whisper"][0] if models["whisper"] else None,
            "loaded": {"whisper": models["whisper"] is not None, "silma": models["silma"] is not None,
                       "kokoro": sorted(models["kokoro"])},
            "idle_unload_seconds": IDLE_UNLOAD_S, "busy": runtime.busy,
            "parallel_analysis": PARALLEL_ANALYSIS, "cohere_batch_size": int(os.environ.get("COHERE_BATCH_SIZE", "4")),
            "resident_asr": recognisers._state["name"], "diarizer_loaded": models.get("diar") is not None}


@app.post("/unload")
def unload(request: Request):
    check_token(request)
    with runtime.exclusive():
        if flag(request.query_params.get("keep_whisper"), False):
            recognisers.unload()
            models["diar"] = None
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        else:
            unload_all()
    return {"unloaded": True}


@app.exception_handler(Exception)
async def errors(request: Request, exc: Exception):
    if isinstance(exc, HTTPException):
        return JSONResponse({"error": exc.detail}, status_code=exc.status_code)
    return JSONResponse({"error": f"{type(exc).__name__}: {exc}"}, status_code=500)


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host=os.environ.get("HOST", "127.0.0.1"), port=int(os.environ.get("PORT", "49170")))
