"""Hear how each line is delivered, from the audio itself, with MOSS-Audio-4B (Apache-2.0).

Run with the MOSS-Audio environment's Python:
  python describe_tone.py audio.wav lines.json out.json
lines.json: [[id, start, end], ...]. out.json: {id: "Speak loudly and fast, forceful and insistent."}.

Each answer is written as a direction to a voice actor, about the delivery only (emotion, intensity, loudness, pace,
sighs or laughs), never the voice itself, so the dub keeps its own voice. Runs as its own process: the GPU is free
again when it exits.
"""
import json
import os
import sys

import numpy as np
import soundfile as sf
import torch
from scipy.signal import resample_poly

MOSS_DIR = os.environ.get("MOSS_DIR", os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "engines", "moss-audio"))
sys.path.insert(0, os.path.join(MOSS_DIR, "code"))
from src.modeling_moss_audio import MossAudioModel  # noqa: E402
from src.processing_moss_audio import MossAudioProcessor  # noqa: E402

PROMPT = ("Listen to how this person speaks. Describe only the delivery, not the voice itself: the emotion, how intense "
          "it is, loudness, pace, and any sigh, laugh or crying. Ignore the meaning of the words. Write it as one short "
          "direction to a voice actor, for example: \"Speak loudly and fast, forceful and insistent.\" or "
          "\"Speak softly and slowly, weary and resigned, with a sigh at the start.\"")


def main():
    audio_path, lines_path, out_path = sys.argv[1:4]
    model_dir = os.path.join(MOSS_DIR, "MOSS-Audio-4B-Instruct")
    model = MossAudioModel.from_pretrained(model_dir, trust_remote_code=True, dtype="auto", device_map="cuda:0").eval()
    proc = MossAudioProcessor.from_pretrained(model_dir, trust_remote_code=True, enable_time_marker=True)
    audio, sr = sf.read(audio_path, dtype="float32")
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    if sr != proc.config.mel_sr:
        audio = resample_poly(audio, proc.config.mel_sr, sr).astype(np.float32)
        sr = proc.config.mel_sr
    out = {}
    for line_id, start, end in json.load(open(lines_path, encoding="utf-8")):
        clip = audio[int(start * sr): int(end * sr)]
        if len(clip) < sr // 4:
            continue
        inputs = proc(text=PROMPT, audios=[clip], return_tensors="pt").to(model.device)
        if inputs.get("audio_data") is not None:
            inputs["audio_data"] = inputs["audio_data"].to(model.dtype)
        inputs["audio_input_mask"] = inputs["input_ids"] == proc.audio_token_id
        with torch.no_grad():
            ids = model.generate(**inputs, max_new_tokens=80, do_sample=False, num_beams=1, use_cache=True)
        out[str(line_id)] = proc.decode(ids[0, inputs["input_ids"].shape[1]:], skip_special_tokens=True).strip().strip('"')
        print(f"{line_id}: {out[str(line_id)]}", flush=True)
    json.dump(out, open(out_path, "w", encoding="utf-8"), ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
