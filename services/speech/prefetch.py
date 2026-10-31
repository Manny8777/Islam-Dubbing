"""Download the speech models once, so the first dub doesn't stall on a 3 GB download."""
import os
import sys

ROOT = os.path.dirname(os.path.abspath(__file__))
os.environ.setdefault("HF_HOME", os.path.join(ROOT, "cache", "hf"))
sys.path.insert(0, ROOT)

print("Whisper large-v3 (speech recognition)…", flush=True)
from faster_whisper.utils import download_model  # noqa: E402

download_model(os.environ.get("WHISPER_MODEL", "large-v3"), cache_dir=os.path.join(ROOT, "cache", "whisper"))

print("Kokoro voices…", flush=True)
from huggingface_hub import snapshot_download  # noqa: E402

snapshot_download("hexgrad/Kokoro-82M", allow_patterns=["*.json", "*.pth", "voices/b*.pt", "voices/a*.pt"])
print("Nemotron 3 Diarization (who speaks when)…", flush=True)
snapshot_download("nvidia/Nemotron-3-Diarization")
print("Speech models ready.", flush=True)
