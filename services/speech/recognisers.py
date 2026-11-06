"""Non-Whisper Arabic recognisers, each transcribing on its own (no Whisper involved).

Cohere and Seamless don't output timestamps, so audio is first cut at pauses with Silero VAD (shipped with
faster-whisper, MIT) and each speech chunk becomes one segment. EgypTalk (NeMo) gets the same chunks and adds its
own segment timestamps inside each chunk. Every recogniser therefore sees identical audio cuts.

Model names (prefix:repo):
  cohere:CohereLabs/cohere-transcribe-arabic-07-2026   Apache-2.0 (gated: accept the terms on Hugging Face)
  nemo:NAMAA-Space/EgypTalk-ASR-v2                     CC-BY-4.0 (credit NAMAA-Space), Egyptian Arabic
  seamless:facebook/seamless-m4t-v2-large              CC-BY-NC-4.0: non-commercial, testing only
  voxtral:mistralai/Voxtral-Mini-4B-Realtime-Arabic    Apache-2.0, MSA + dialects (Mistral)
  audar:audarai/Audar-ASR-V1-Turbo                     AudarAI Community Licence, #1 Open Universal Arabic ASR
"""
import gc
import os
import tempfile

import numpy as np
import soundfile as sf
import torch

SR = 16000
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
_state = {"name": None, "runner": None}


def load_audio(path):
    a, sr = sf.read(path, dtype="float32")
    if a.ndim > 1:
        a = a.mean(axis=1)
    if sr != SR:
        import librosa
        a = librosa.resample(a, orig_sr=sr, target_sr=SR)
    return a


def vad_chunks(audio, max_s=12.0, min_silence_ms=400, pad_ms=150):
    """Speech regions as (start_s, end_s), split at pauses and capped at max_s."""
    from faster_whisper.vad import VadOptions, get_speech_timestamps
    opts = VadOptions(min_silence_duration_ms=min_silence_ms, max_speech_duration_s=max_s, speech_pad_ms=pad_ms)
    return [(t["start"] / SR, t["end"] / SR) for t in get_speech_timestamps(audio, opts)]


class Cohere:
    def __init__(self, repo):
        from transformers import AutoProcessor, CohereAsrForConditionalGeneration
        self.proc = AutoProcessor.from_pretrained(repo)
        self.model = CohereAsrForConditionalGeneration.from_pretrained(
            repo, dtype=torch.bfloat16 if DEVICE == "cuda" else torch.float32).to(DEVICE).eval()

    @torch.inference_mode()
    def text(self, clip, language):
        return self.batch([clip], language)[0]

    @torch.inference_mode()
    def batch(self, clips, language, batch_size=None):
        """Same VAD cuts and greedy decoding, overlapped in small GPU batches."""
        size = max(1, min(8, int(batch_size or os.environ.get("COHERE_BATCH_SIZE", "4")))) if DEVICE == "cuda" else 1
        texts = []
        for start in range(0, len(clips), size):
            texts.extend(self._batch(clips[start:start + size], language))
        return texts

    def _batch(self, clips, language):
        inputs = self.proc(clips, sampling_rate=SR, return_tensors="pt", language=language or "ar")
        idx = inputs.pop("audio_chunk_index", None)
        inputs = inputs.to(self.model.device, dtype=self.model.dtype)
        ids = self.model.generate(**inputs, max_new_tokens=256)
        kw = {"audio_chunk_index": idx, "language": language or "ar"} if idx is not None else {}
        t = self.proc.decode(ids, skip_special_tokens=True, **kw)
        out = t if isinstance(t, list) else [t]
        if len(out) != len(clips):
            raise RuntimeError("Cohere batch returned a different number of transcripts than audio cuts.")
        return [text.strip() for text in out]


class Seamless:
    def __init__(self, repo):
        from transformers import AutoProcessor, SeamlessM4Tv2ForSpeechToText
        self.proc = AutoProcessor.from_pretrained(repo)
        self.model = SeamlessM4Tv2ForSpeechToText.from_pretrained(
            repo, dtype=torch.float16 if DEVICE == "cuda" else torch.float32).to(DEVICE).eval()

    @torch.inference_mode()
    def text(self, clip, language):
        tgt = {"ar": "arb", "en": "eng"}.get(language or "ar", "arb")
        inputs = self.proc(audio=clip, sampling_rate=SR, return_tensors="pt").to(DEVICE)
        inputs["input_features"] = inputs["input_features"].to(self.model.dtype)
        ids = self.model.generate(**inputs, tgt_lang=tgt)
        return self.proc.decode(ids[0], skip_special_tokens=True).strip()


def _nemo_dir(repo):
    """Download a Hugging Face repo's .nemo archive and unpack it once.

    NeMo's own loader fails here twice over: it expects the archive to be named after the repo (EgypTalk's is
    asr-egyptian-nemo-v2.0.nemo), and it unpacks with tarfile's filter= argument, which Python 3.11.0 lacks."""
    import tarfile
    from huggingface_hub import hf_hub_download, list_repo_files
    name = next(f for f in list_repo_files(repo) if f.endswith(".nemo"))
    archive = hf_hub_download(repo, name)
    out = os.path.splitext(archive)[0] + "_unpacked"
    if not os.path.exists(os.path.join(out, "model_config.yaml")):
        os.makedirs(out, exist_ok=True)
        root = os.path.realpath(out)
        with tarfile.open(archive) as tar:
            for m in tar.getmembers():
                dest = os.path.realpath(os.path.join(out, m.name))
                if (m.isfile() or m.isdir()) and (dest == root or dest.startswith(root + os.sep)):   # no paths outside
                    tar.extract(m, out)
    return archive, out


class Nemo:
    def __init__(self, repo):
        from nemo.collections.asr.models import ASRModel
        from nemo.core.connectors.save_restore_connector import SaveRestoreConnector
        archive, unpacked = _nemo_dir(repo)
        conn = SaveRestoreConnector()
        conn.model_extracted_dir = unpacked
        self.model = ASRModel.restore_from(archive, map_location=DEVICE, save_restore_connector=conn).eval()

    def segments(self, clip, offset, language):
        """Transcribe one chunk; use NeMo's own segment timestamps when it gives them."""
        fd, p = tempfile.mkstemp(suffix=".wav")
        os.close(fd)
        sf.write(p, clip, SR)
        try:
            try:
                res = self.model.transcribe([p], timestamps=True, verbose=False)
            except TypeError:
                res = self.model.transcribe([p], verbose=False)
        finally:
            os.remove(p)
        if isinstance(res, tuple):
            res = res[0]
        h = res[0]
        text = (h.text if hasattr(h, "text") else str(h)).strip()
        ts = getattr(h, "timestamp", None) or {}
        segs = ts.get("segment") if isinstance(ts, dict) else None
        if segs:
            return [{"start": round(offset + s["start"], 3), "end": round(offset + s["end"], 3),
                     "text": str(s.get("segment", "")).strip()} for s in segs if str(s.get("segment", "")).strip()]
        return [{"start": round(offset, 3), "end": round(offset + len(clip) / SR, 3), "text": text}] if text else []


class Voxtral:
    """Mistral Voxtral Mini 4B Realtime Arabic (Apache-2.0): MSA and Arabic dialects. Needs transformers >= 5.2
    and mistral-common[audio]."""

    def __init__(self, repo):
        from transformers import AutoProcessor, VoxtralRealtimeForConditionalGeneration
        self.proc = AutoProcessor.from_pretrained(repo)
        self.model = VoxtralRealtimeForConditionalGeneration.from_pretrained(
            repo, dtype=torch.bfloat16 if DEVICE == "cuda" else torch.float32).to(DEVICE).eval()

    @torch.inference_mode()
    def text(self, clip, language):
        inputs = self.proc(clip, return_tensors="pt").to(self.model.device, dtype=self.model.dtype)
        out = self.model.generate(**inputs, do_sample=False)
        return self.proc.batch_decode(out, skip_special_tokens=True)[0].strip()


AUDAR_PYTHON = os.environ.get("AUDAR_PYTHON", os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "engines", "audar", ".venv", "Scripts", "python.exe"))


class Audar:
    """AudarAI Audar-ASR-V1-Turbo (AudarAI Community Licence): Arabic-first, #1 on the Open Universal Arabic ASR
    leaderboard. Its model code needs transformers 4.57.6, so it runs in its own environment (audar_worker.py),
    all of a video's chunks in one call so the model loads once."""

    def __init__(self, repo):
        if not os.path.exists(AUDAR_PYTHON):
            raise RuntimeError(f"Audar's environment is missing ({AUDAR_PYTHON})")
        self.repo = repo

    def batch(self, clips, language):
        import json
        import subprocess
        with tempfile.TemporaryDirectory() as d:
            paths = []
            for i, c in enumerate(clips):
                paths.append(os.path.join(d, f"{i:04d}.wav"))
                sf.write(paths[-1], c, SR)
            p = subprocess.run([AUDAR_PYTHON, os.path.join(os.path.dirname(os.path.abspath(__file__)), "audar_worker.py")],
                               input=json.dumps({"repo": self.repo, "clips": paths}), capture_output=True, text=True,
                               encoding="utf-8", errors="replace", env=dict(os.environ, PYTHONIOENCODING="utf-8"))
        if p.returncode != 0:
            raise RuntimeError(f"Audar failed: {(p.stderr or p.stdout)[-800:]}")
        return json.loads(p.stdout.strip().splitlines()[-1])

    def text(self, clip, language):
        return self.batch([clip], language)[0]


RUNNERS = {"cohere": Cohere, "seamless": Seamless, "nemo": Nemo, "voxtral": Voxtral, "audar": Audar}


def is_addon(name):
    return bool(name) and name.split(":", 1)[0] in RUNNERS


def get(name):
    if _state["name"] != name:
        unload()
        kind, repo = name.split(":", 1)
        _state["runner"], _state["name"] = RUNNERS[kind](repo), name
    return _state["runner"]


def unload():
    if _state["runner"] is not None:
        _state["runner"], _state["name"] = None, None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def transcribe(path, name, language="ar", cohere_batch_size=None, vad=True):
    """Same output shape as the Whisper path: {"text", "language", "duration", "segments": [...]} (no word timings)."""
    audio = load_audio(path)
    runner = get(name)
    segs = []
    # Recovery crops are already confirmed speech. Running the same VAD again
    # can discard the very voice the caller is trying to recover.
    spans = vad_chunks(audio) if vad else [(s / SR, min(s + 12 * SR, len(audio)) / SR)
                                          for s in range(0, len(audio), 12 * SR)]
    if hasattr(runner, "batch"):         # e.g. Audar: one call for every chunk
        spans = [(s, e) for s, e in spans if int(e * SR) - int(s * SR) >= SR // 5]
        clips = [audio[int(s * SR): int(e * SR)] for s, e in spans]
        texts = (runner.batch(clips, language, batch_size=cohere_batch_size) if isinstance(runner, Cohere)
                 else runner.batch(clips, language)) if spans else []
        segs = [{"start": round(s, 3), "end": round(e, 3), "text": t} for (s, e), t in zip(spans, texts) if t]
        for i, x in enumerate(segs):
            x["id"] = i
        return {"text": " ".join(x["text"] for x in segs), "language": language, "language_probability": 1.0,
                "duration": round(len(audio) / SR, 3), "segments": segs}
    for start, end in spans:
        clip = audio[int(start * SR): int(end * SR)]
        if len(clip) < SR // 5:
            continue
        if hasattr(runner, "segments"):
            segs += runner.segments(clip, start, language)
        else:
            t = runner.text(clip, language)
            if t:
                segs.append({"start": round(start, 3), "end": round(end, 3), "text": t})
    for i, s in enumerate(segs):
        s["id"] = i
    return {"text": " ".join(s["text"] for s in segs), "language": language, "language_probability": 1.0,
            "duration": round(len(audio) / SR, 3), "segments": segs}


def available():
    """Which extra recognisers this environment can run (their libraries are installed)."""
    import importlib.util as u
    out = []
    if u.find_spec("transformers"):
        out += ["cohere", "seamless", "audar"]
        if u.find_spec("mistral_common"):
            out.append("voxtral")
    if u.find_spec("nemo"):
        out.append("nemo")
    return out
