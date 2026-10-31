"""Clean the dubbed voice: Resemble Enhance removes the hiss, room echo and clicks a voice clone copies from its
sample, and restores the voice to full 44.1 kHz quality.

Run with the enhancer environment's Python (F:/tts-engines/enhance: torch 2.1.1 cu121 + resemble-enhance, MIT):
  python enhance_voice.py pairs.json

pairs.json: [[src.wav, dst.wav], ...]. The model loads once for the whole list; each dst is written 44.1 kHz mono,
the same length as its src. Prints "ok <dst>" or "fail <dst> <reason>" per line. Runs as its own process so the
GPU is freed when it exits. Settings (lambd 0.9, tau 0.5, 64 steps) chosen by ear on job x_com_20261027-153957:
echo tails 140 ms -> 40-80 ms, over DeepFilterNet 3 and the denoise-only pass.
"""
import json
import pathlib
import sys

pathlib.PosixPath = pathlib.WindowsPath      # the model's hparams.yaml stores Linux paths

import numpy as np  # noqa: E402
import soundfile as sf  # noqa: E402
import torch  # noqa: E402
from resemble_enhance.enhancer.inference import enhance  # noqa: E402


def main():
    pairs = json.loads(pathlib.Path(sys.argv[1]).read_text(encoding="utf-8"))
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    for src, dst in pairs:
        try:
            wav, sr = sf.read(src, dtype="float32", always_2d=True)
            wav = wav.mean(1)
            out, osr = enhance(torch.from_numpy(wav), sr, dev, nfe=64, solver="midpoint", lambd=0.9, tau=0.5)
            out = out.cpu().float()
            n = round(len(wav) * osr / sr)                     # same length as the take, so its timing holds
            out = torch.nn.functional.pad(out, (0, max(0, n - len(out))))[:n].numpy()
            if not np.isfinite(out).all() or np.abs(out).max() < 1e-4:
                raise RuntimeError("silent or broken output")
            sf.write(dst, out, osr, subtype="FLOAT")
            print("ok", dst, flush=True)
        except Exception as e:  # noqa: BLE001
            print("fail", dst, str(e)[:200].replace("\n", " "), flush=True)


if __name__ == "__main__":
    main()
