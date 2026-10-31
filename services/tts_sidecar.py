"""Expressive voice engines (Chatterbox, IndexTTS-2.5, Breeze TTS 2, OmniVoice), each run in its own Python environment.

They pin different torch / transformers versions than the main speech engine, so each runs as a separate
process with this same file:   <engine python> tts_sidecar.py   with ENGINE=chatterbox, indextts, breeze or omnivoice
(the dubbing app starts them on demand, see dubber/engines.py). OmniVoice (k2-fsa, CC-BY-NC weights) runs in
VoiceStudio's environment with its downloaded snapshot (OMNIVOICE_MODEL).

API (PORT env var, default 49172):
  GET  /health    status and whether the model is loaded
  POST /tts       multipart: text, ref_audio (voice to copy), emo_audio (IndexTTS: how it should sound),
                  emotion (0-1: Chatterbox exaggeration / IndexTTS emotion strength), accent (0-1, Chatterbox:
                  how much of the sample's accent carries over; 0 = neutral English), seed, speed,
                  ref_text + instruction (Breeze: the sample's exact transcript, and how to deliver the line),
                  language (Chatterbox: "ar" etc. uses the Multilingual model; "" / "en" the English one) -> WAV
  POST /vc        (chatterbox only) multipart: audio (speech to convert), ref_audio (voice to turn it into) -> WAV.
                  Keeps the words, pronunciation and delivery; changes only the sound of the voice.
  POST /voice-sim (chatterbox only) multipart: audio, ref_audio -> {"sim": 0-1}, how alike the two voices are.
  POST /unload    free the GPU
"""
import gc
import io
import os
import random
import tempfile
import threading

import numpy as np
import soundfile as sf
import torch
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import JSONResponse, Response

ENGINE = os.environ.get("ENGINE", "chatterbox")
INDEXTTS_DIR = os.environ.get("INDEXTTS_DIR", "")
BREEZE_DIR = os.environ.get("BREEZE_DIR", "")     # holds code/ (breeze-tts repo) and breeze-tts-2/ (weights)
OMNIVOICE_MODEL = os.environ.get("OMNIVOICE_MODEL", "k2-fsa/OmniVoice")   # repo id or a local snapshot folder
app = FastAPI(title=f"tts sidecar ({ENGINE})")
lock = threading.Lock()
state = {"model": None, "vc": None}


def _seed(seed):
    random.seed(seed)
    np.random.seed(seed % 2**32)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def load():
    if state["model"] is None:
        if ENGINE == "chatterbox":
            from chatterbox.tts import ChatterboxTTS
            state["model"] = ChatterboxTTS.from_pretrained(device="cuda")
        elif ENGINE == "breeze":
            import sys
            sys.path.insert(0, os.path.join(BREEZE_DIR, "code"))
            from breeze_infer.runtime import load_runtime, resolve_device, update_generation_config_for_breeze
            from models.fast_streaming import FastBreezeStreamingRuntime, FastStreamingConfig
            import pathlib
            tok, model, audio_tok = load_runtime(pathlib.Path(BREEZE_DIR) / "breeze-tts-2", device=resolve_device(),
                                                 attn_implementation="eager")
            update_generation_config_for_breeze(model)
            cfg = FastStreamingConfig(max_new_tokens=1500, max_seq_len=2048, fast_all=False, repetition_penalty=1.1)
            state["model"] = (tok, model, audio_tok, FastBreezeStreamingRuntime(model, audio_tok, cfg, tokenizer=tok))
        elif ENGINE == "omnivoice":
            from omnivoice.models.omnivoice import OmniVoice
            state["model"] = OmniVoice.from_pretrained(OMNIVOICE_MODEL, device_map="cuda", dtype=torch.float16,
                                                       load_asr=False)
        else:
            from indextts.infer_v2_5 import IndexTTS2
            ck = os.path.join(INDEXTTS_DIR, "checkpoints")
            state["model"] = IndexTTS2(cfg_path=os.path.join(ck, "config.yaml"), model_dir=ck, use_bf16=True)
    return state["model"]


def _tmp(data):
    f = tempfile.NamedTemporaryFile(suffix=".wav", delete=False)
    f.write(data)
    f.close()
    return f.name


def load_mtl():
    """Chatterbox Multilingual (23 languages, Arabic among them), loaded the first time a non-English line comes."""
    if state.get("mtl") is None:
        from chatterbox.mtl_tts import ChatterboxMultilingualTTS
        state["mtl"] = ChatterboxMultilingualTTS.from_pretrained(device="cuda")
    return state["mtl"]


def synth(text, ref, emo, emotion, seed, speed, accent=None, ref_text="", instruction="", language=""):
    if ENGINE == "chatterbox" and language and language != "en":
        m = load_mtl()
        _seed(seed)
        exaggeration = 0.25 + 0.75 * emotion
        cfg = 0.5 if accent is None else max(0.05, 0.5 * accent)
        wav = m.generate(text, language_id=language, audio_prompt_path=ref, exaggeration=exaggeration, cfg_weight=cfg)
        return wav.squeeze(0).cpu().numpy().astype(np.float32), m.sr
    m = load()
    _seed(seed)
    if ENGINE == "omnivoice":
        # VoiceStudio's settings: 16 decoding steps, guidance 2.0, silence trimmed. It clones from the sample and its
        # exact transcript (no transcript would need OmniVoice's own Whisper, which isn't loaded).
        wav = m.generate(text=text, language=language or "en", ref_audio=ref, ref_text=ref_text or None,
                         speed=speed if speed and abs(speed - 1.0) > 0.01 else None,
                         num_step=16, guidance_scale=2.0, postprocess_output=True)[0]
        return wav.squeeze(0).float().cpu().numpy().astype(np.float32), m.sampling_rate
    if ENGINE == "breeze":
        from breeze_infer.runtime import set_all_seeds
        from breeze_infer.templates import get_template, prepare_inputs, select_template_name
        tok, model, audio_tok, runtime = m
        request = {"id": "line", "text": text, "speaker": "S0", "ref_audio_path": ref, "ref_text": ref_text}
        if instruction:
            request["instruction"] = instruction       # Voice Direction: keeps the voice, steers the delivery
        set_all_seeds(seed)
        inputs = prepare_inputs(tok, audio_tok, model, [request], get_template(select_template_name(request)),
                                guidance_scale=4.0 if instruction else 1.0, guidance_scale_ref=None,
                                guidance_scale_ins=None)
        chunks = [c.audio for c in runtime.iter_audio_chunks(inputs, request_id="line", seed=seed)]
        return np.concatenate(chunks).astype(np.float32), runtime.sample_rate
    if ENGINE == "chatterbox":
        # exaggeration: 0.5 is neutral, higher is more dramatic. cfg_weight is how closely it follows the sample's
        # speaking style; Resemble's advice for a sample in another language is 0, so its accent doesn't carry over.
        exaggeration = 0.25 + 0.75 * emotion
        cfg = (0.5 if exaggeration <= 0.6 else 0.35) if accent is None else max(0.05, 0.5 * accent)   # 0 crashes chatterbox
        wav = m.generate(text, audio_prompt_path=ref, exaggeration=exaggeration, cfg_weight=cfg)
        return wav.squeeze(0).cpu().numpy().astype(np.float32), m.sr
    out = _tmp(b"")
    try:
        m.infer(spk_audio_prompt=ref, text=text, output_path=out, lang="EN",
                emo_audio_prompt=emo or None, emo_alpha=float(emotion) if emo else 1.0,
                duration_factor=1.0 / max(0.5, min(2.0, speed)), verbose=False)
        wav, sr = sf.read(out, dtype="float32")
        return wav, sr
    finally:
        os.remove(out)


@app.post("/tts")
async def tts(text: str = Form(...), ref_audio: UploadFile = File(...), emo_audio: UploadFile = File(None),
              emotion: float = Form(0.6), seed: int = Form(11), speed: float = Form(1.0),
              accent: float = Form(None), ref_text: str = Form(""), instruction: str = Form(""),
              language: str = Form("")):
    if not text.strip():
        raise HTTPException(400, "missing text")
    ref = _tmp(await ref_audio.read())
    emo = _tmp(await emo_audio.read()) if emo_audio is not None else None
    try:
        with lock:
            wav, sr = synth(text, ref, emo, max(0.0, min(1.0, emotion)), seed, speed,
                            None if accent is None else max(0.0, min(1.0, accent)), ref_text, instruction, language)
    finally:
        for p in (ref, emo):
            if p:
                os.remove(p)
    buf = io.BytesIO()
    sf.write(buf, wav, sr, format="WAV", subtype="PCM_16")
    return Response(buf.getvalue(), media_type="audio/wav")


@app.post("/vc")
async def convert(audio: UploadFile = File(...), ref_audio: UploadFile = File(...)):
    if ENGINE != "chatterbox":
        raise HTTPException(400, "voice conversion runs on the chatterbox engine")
    src, ref = _tmp(await audio.read()), _tmp(await ref_audio.read())
    try:
        with lock:
            if state["vc"] is None:
                from chatterbox.vc import ChatterboxVC
                state["vc"] = ChatterboxVC.from_pretrained(device="cuda")
            wav = state["vc"].generate(src, target_voice_path=ref)
            wav, sr = wav.squeeze(0).cpu().numpy().astype(np.float32), state["vc"].sr
    finally:
        os.remove(src)
        os.remove(ref)
    buf = io.BytesIO()
    sf.write(buf, wav, sr, format="WAV", subtype="PCM_16")
    return Response(buf.getvalue(), media_type="audio/wav")


def _voice_encoder():
    if state.get("ve") is None:
        from huggingface_hub import hf_hub_download
        from safetensors.torch import load_file
        from chatterbox.models.voice_encoder import VoiceEncoder
        ve = VoiceEncoder()
        ve.load_state_dict(load_file(hf_hub_download("ResembleAI/chatterbox", "ve.safetensors")))
        state["ve"] = ve.eval()
    return state["ve"]


@app.post("/embed-segments")
async def embed_segments(audio: UploadFile = File(...), segments: str = Form(...)):
    """Voice fingerprints (Resemble VoiceEncoder, 256 numbers, unit length) for stretches of one recording:
    segments = JSON [[start, end], ...] in seconds -> {"embeddings": [[...] or null for a stretch under 0.6 s]}.
    CPU only. Used to tell speakers apart by their voice."""
    if ENGINE != "chatterbox":
        raise HTTPException(400, "voice fingerprints run on the chatterbox engine")
    import json as _json
    import librosa
    src = _tmp(await audio.read())
    try:
        y, sr = librosa.load(src, sr=16000, mono=True)
        out = []
        with lock:
            ve = _voice_encoder()
            for a, b in _json.loads(segments):
                clip = y[int(a * sr):int(b * sr)]
                if len(clip) < 0.6 * sr:
                    out.append(None)
                    continue
                e = ve.embeds_from_wavs([clip], sr, as_spk=True)
                out.append([round(float(v), 5) for v in (e / (np.linalg.norm(e) + 1e-9))])
    finally:
        os.remove(src)
    return {"embeddings": out}


@app.post("/voice-sim")
async def voice_sim(audio: UploadFile = File(...), ref_audio: UploadFile = File(...)):
    """How much `audio` sounds like the voice in `ref_audio`: cosine of Resemble's VoiceEncoder speaker embeddings
    (about 0.8-0.9 for a good clone, 0.6s for a take that drifted into another voice). Runs on the CPU, so it needs
    no GPU and doesn't load the TTS model."""
    if ENGINE != "chatterbox":
        raise HTTPException(400, "voice similarity runs on the chatterbox engine")
    import librosa
    src, ref = _tmp(await audio.read()), _tmp(await ref_audio.read())
    try:
        with lock:
            if state.get("ve") is None:
                from huggingface_hub import hf_hub_download
                from safetensors.torch import load_file
                from chatterbox.models.voice_encoder import VoiceEncoder
                ve = VoiceEncoder()
                ve.load_state_dict(load_file(hf_hub_download("ResembleAI/chatterbox", "ve.safetensors")))
                state["ve"] = ve.eval()
            a, b = (state["ve"].embeds_from_wavs([librosa.load(p, sr=16000, mono=True)[0]], 16000, as_spk=True)
                    for p in (src, ref))
    finally:
        os.remove(src)
        os.remove(ref)
    return {"sim": round(float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))), 3)}


@app.get("/health")
def health():
    return {"status": "ok", "engine": ENGINE, "loaded": state["model"] is not None}


@app.post("/unload")
def unload():
    with lock:
        state["model"], state["vc"], state["mtl"] = None, None, None
        gc.collect()
        torch.cuda.empty_cache()
    return {"unloaded": True}


@app.exception_handler(Exception)
async def errors(request, exc):
    if isinstance(exc, HTTPException):
        return JSONResponse({"error": exc.detail}, status_code=exc.status_code)
    return JSONResponse({"error": f"{type(exc).__name__}: {exc}"}, status_code=500)


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=int(os.environ.get("PORT", "49172")))
