"""CPU MDX worker. Same model/parameters as deendub.com, with resumable stereo chunks.

Runs in engines/mdx/.venv, never in the app's or a GPU voice engine's environment.
"""
import argparse
import json
import logging
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dubber.mdx import (MODEL_FILE, MDX_PARAMS, SAMPLE_RATE, CHUNK_SECONDS, PAD_SECONDS,
                        cached, output_stat)

FLAGS = subprocess.CREATE_NO_WINDOW if hasattr(subprocess, "CREATE_NO_WINDOW") else 0


def run(*command):
    subprocess.run([str(value) for value in command], check=True, creationflags=FLAGS)


def load_separator(models, output):
    # Match the online container's four CPU threads and prevent local GPU contention.
    os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
    os.environ["OMP_NUM_THREADS"] = "4"
    os.environ["AUDIO_SEPARATOR_MODEL_DIR"] = str(models)
    import onnxruntime as ort
    options_class = ort.SessionOptions

    def limited_options():
        options = options_class()
        options.intra_op_num_threads = 4
        options.inter_op_num_threads = 1
        return options

    ort.SessionOptions = limited_options
    import torch
    torch.set_num_threads(4)
    from audio_separator.separator import Separator
    separator = Separator(output_dir=str(output), model_file_dir=str(models), output_format="WAV",
                          output_single_stem="Instrumental", log_level=logging.WARNING,
                          mdx_params=dict(MDX_PARAMS))
    separator.load_model(MODEL_FILE)
    return separator


def valid_chunk(path, frames):
    import soundfile as sf
    try:
        info = sf.info(path)
        return info.frames == frames and info.samplerate == SAMPLE_RATE and info.channels == 2
    except (OSError, RuntimeError):
        return False


def separate_part(separator, source, index, count):
    """Keep the app responsive to cancellation and show activity during a long CPU part."""
    stopped = threading.Event()
    started = time.monotonic()

    def heartbeat():
        while not stopped.wait(20):
            print(f"MDX: background part {index + 1}/{count} processing "
                  f"({time.monotonic() - started:.0f}s on this part)", flush=True)

    thread = threading.Thread(target=heartbeat, daemon=True)
    thread.start()
    try:
        return separator.separate(str(source))
    finally:
        stopped.set()
        thread.join()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--models", type=Path, required=True)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--identity", required=True)
    parser.add_argument("--duration", type=float)
    args = parser.parse_args()
    if cached(args.output, args.manifest, args.identity):
        return
    import numpy as np
    import soundfile as sf
    duration = args.duration
    if not duration:
        duration = float(subprocess.check_output(["ffprobe", "-v", "error", "-show_entries", "format=duration",
                                                 "-of", "csv=p=0", str(args.source)], creationflags=FLAGS))
    if not math.isfinite(duration) or duration <= 0:
        raise ValueError("Source duration must be positive.")
    args.cache.mkdir(parents=True, exist_ok=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    frames_total = round(duration * SAMPLE_RATE)
    count = math.ceil(frames_total / (CHUNK_SECONDS * SAMPLE_RATE))
    pieces, separator = [], None
    started = time.monotonic()
    with tempfile.TemporaryDirectory(prefix="mdx-", dir=args.cache) as temporary:
        scratch = Path(temporary)
        for index in range(count):
            first = index * CHUNK_SECONDS * SAMPLE_RATE
            last = min(frames_total, first + CHUNK_SECONDS * SAMPLE_RATE)
            piece = args.cache / f"background-{index:04d}.flac"
            if valid_chunk(piece, last - first):
                print(f"MDX: background part {index + 1}/{count} reused", flush=True)
            else:
                print(f"MDX: separating background part {index + 1}/{count} "
                      f"({first / SAMPLE_RATE:.0f}–{last / SAMPLE_RATE:.0f}s)", flush=True)
                lo = max(0, first - PAD_SECONDS * SAMPLE_RATE)
                hi = min(frames_total, last + PAD_SECONDS * SAMPLE_RATE)
                source = scratch / "input.wav"
                run("ffmpeg", "-v", "error", "-y", "-ss", f"{lo / SAMPLE_RATE:.9f}", "-i", args.source,
                    "-t", f"{(hi - lo) / SAMPLE_RATE:.9f}", "-vn", "-ac", "2", "-ar", SAMPLE_RATE, source)
                if separator is None:
                    print("MDX: loading the website's MDX-Net Inst HQ 4 model on CPU", flush=True)
                    separator = load_separator(args.models, scratch)
                outputs = separate_part(separator, source, index, count)
                made = scratch / Path(outputs[0]).name
                background, sr = sf.read(made, dtype="float32", always_2d=True)
                if sr != SAMPLE_RATE or background.shape[1] != 2:
                    raise ValueError("MDX returned an unexpected sample rate or channel layout.")
                cut = background[first - lo:last - lo]
                if len(cut) < last - first:
                    missing = last - first - len(cut)
                    if missing > SAMPLE_RATE // 10:
                        raise ValueError("MDX returned truncated background audio.")
                    cut = np.pad(cut, ((0, missing), (0, 0)))
                pending = piece.with_suffix(".pending.flac")
                sf.write(pending, np.clip(cut, -1, 1), SAMPLE_RATE, subtype="PCM_16")
                pending.replace(piece)
                print(f"MDX: background part {index + 1}/{count} saved "
                      f"({time.monotonic() - started:.0f}s elapsed)", flush=True)
            pieces.append(piece)
        pending = args.output.with_suffix(".pending.wav")
        with sf.SoundFile(pending, "w", samplerate=SAMPLE_RATE, channels=2, subtype="PCM_16") as output:
            for piece in pieces:
                with sf.SoundFile(piece) as source:
                    for block in source.blocks(blocksize=SAMPLE_RATE * 10, dtype="float32", always_2d=True):
                        output.write(block)
        pending.replace(args.output)
    record = {"model": "mdx-inst-hq4", "model_file": MODEL_FILE, "identity": args.identity,
              "sample_rate": SAMPLE_RATE, "channels": 2, "frames": frames_total,
              "output_stat": output_stat(args.output), "parts": count,
              "seconds": round(time.monotonic() - started, 1)}
    args.manifest.write_text(json.dumps(record, indent=2), encoding="utf-8")
    print(f"MDX: background ready ({duration:.1f}s, stereo)", flush=True)


if __name__ == "__main__":
    main()
