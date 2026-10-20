"""Gently separate speech from background music and room noise, for clearer transcription and voice cloning.

Run with the cleaner environment's Python (it has Demucs, MIT licence):
  python clean_audio.py in.wav out.wav [--keep-db -18]

in.wav: 44.1 kHz stereo. Demucs (htdemucs) splits it into a vocal stem and everything else; the rest is mixed
back in quietly (keep-db below the voice) instead of being removed, which avoids the hollow, watery sound of
full separation. Output is 44.1 kHz mono. Runs as its own process so the GPU is freed when it exits.
"""
import argparse

import numpy as np
import soundfile as sf
import torch
from demucs.apply import apply_model
from demucs.pretrained import get_model


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("src")
    ap.add_argument("dst")
    ap.add_argument("--keep-db", type=float, default=-18.0, help="level of the background left in (dB); -60 removes it")
    ap.add_argument("--background", help="also save the separated background (music, room) here, stereo, for the final mix")
    a = ap.parse_args()

    wav, sr = sf.read(a.src, dtype="float32", always_2d=True)
    if wav.shape[1] == 1:
        wav = np.repeat(wav, 2, axis=1)
    model = get_model("htdemucs")
    if sr != model.samplerate:
        raise SystemExit(f"expected {model.samplerate} Hz input, got {sr}")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device).eval()
    x = torch.from_numpy(wav.T.copy())
    ref = x.mean(0)
    mean, std = ref.mean(), ref.std() + 1e-8
    with torch.no_grad():
        stems = apply_model(model, ((x - mean) / std)[None].to(device), split=True, overlap=0.25, progress=False)[0]
    stems = (stems * std + mean).cpu()
    vi = model.sources.index("vocals")
    vocals = stems[vi]
    rest = stems.sum(0) - vocals
    if a.background:
        sf.write(a.background, rest.numpy().T, sr, subtype="PCM_16")
    out = vocals + rest * (10 ** (a.keep_db / 20))
    out = out.mean(0).numpy()
    peak = np.abs(out).max()
    if peak > 0.99:
        out = out * (0.99 / peak)
    sf.write(a.dst, out, sr, subtype="PCM_16")


if __name__ == "__main__":
    main()
