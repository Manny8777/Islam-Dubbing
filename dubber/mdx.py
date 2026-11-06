"""Local background separation with the website's UVR MDX-Net Inst HQ 4 model."""
import hashlib
import json
import os
from pathlib import Path
import subprocess

MODEL_FILE = "UVR-MDX-NET-Inst_HQ_4.onnx"
MDX_PARAMS = {"hop_length": 1024, "segment_size": 256, "overlap": 0.25,
              "batch_size": 1, "enable_denoise": False}
SAMPLE_RATE = 44100
CHUNK_SECONDS = 120
PAD_SECONDS = 8  # the same context padding used by the online separator


def identity(source, models):
    source, model = Path(source).resolve(), Path(models) / MODEL_FILE
    stat = source.stat()
    with model.open("rb") as stream:
        model_hash = hashlib.file_digest(stream, "sha256").hexdigest()
    payload = [str(source), stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns, model_hash,
               MDX_PARAMS, SAMPLE_RATE, CHUNK_SECONDS, PAD_SECONDS, "stereo-mdx-v1"]
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()[:24]


def output_stat(path):
    stat = Path(path).stat()
    return [stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns]


def cached(output, manifest, key):
    try:
        record = json.loads(Path(manifest).read_text(encoding="utf-8"))
        return record.get("identity") == key and record.get("output_stat") == output_stat(output)
    except (OSError, ValueError):
        return False


def separate_background(job, settings, log=print):
    python, models = Path(settings.mdx_python), Path(settings.mdx_model_dir)
    if not python.is_file() or not (models / MODEL_FILE).is_file():
        raise RuntimeError("MDX background separator is not installed. Install the mdx component with setup/install.py, "
                           "or set mdx_python and mdx_model_dir in settings.json.")
    output = job.path("work", "background44.wav")
    manifest = job.path("work", "mdx-background.json")
    key = identity(job.source, models)
    if cached(output, manifest, key):
        return True
    script = Path(__file__).resolve().parents[1] / "services" / "separate_mdx.py"
    cache = job.path("work", "mdx", key)
    command = [str(python), str(script), str(job.source), str(output), "--models", str(models),
               "--cache", str(cache), "--identity", key, "--manifest", str(manifest)]
    if job.data.get("duration"):
        command += ["--duration", str(job.data["duration"])]
    log("Separating the background with MDX-Net Inst HQ 4 (same model as deendub.com, CPU)…")
    flags = subprocess.CREATE_NO_WINDOW if hasattr(subprocess, "CREATE_NO_WINDOW") else 0
    process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                               encoding="utf-8", errors="replace", creationflags=flags,
                               env=dict(os.environ, PYTHONIOENCODING="utf-8", PYTHONUNBUFFERED="1",
                                        CUDA_VISIBLE_DEVICES="-1", AUDIO_SEPARATOR_MODEL_DIR=str(models)))
    recent = []
    try:
        for line in process.stdout:
            line = line.strip()
            if not line:
                continue
            recent = (recent + [line])[-8:]
            if line.startswith("MDX:"):
                log("  " + line)
        if process.wait() != 0 or not cached(output, manifest, key):
            raise RuntimeError("MDX background separation failed: " + " | ".join(recent)[-700:])
    except BaseException:
        if process.poll() is None:
            if os.name == "nt":
                # Windows venv Python launches a child interpreter; stop the whole worker tree.
                subprocess.run(["taskkill", "/PID", str(process.pid), "/T", "/F"],
                               stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, creationflags=flags)
            else:
                process.terminate()
            process.wait()
        raise
    finally:
        process.stdout.close()
    return True
