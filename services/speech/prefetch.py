"""Download the speech models once, so the first dub doesn't stall: Cohere Transcribe (Arabic, gated: accept its terms
on Hugging Face and log in), Nemotron 3 Diarization (speakers) and Whisper large-v3 (word timings).
PREFETCH_SKIP=cohere,whisper leaves those out (the cloud profile transcribes with Fish Audio).
Exit code 3: Cohere couldn't be downloaded because the Hugging Face login or the model's terms are missing."""
import os
import sys

ROOT = os.path.dirname(os.path.abspath(__file__))
os.environ.setdefault("HF_HOME", os.path.join(ROOT, "cache", "hf"))
sys.path.insert(0, ROOT)

from huggingface_hub import snapshot_download  # noqa: E402

SKIP = set(filter(None, os.environ.get("PREFETCH_SKIP", "").split(",")))

if "cohere" not in SKIP:
    print("Cohere Transcribe Arabic (speech recognition, ~3.9 GB)…", flush=True)
    try:
        snapshot_download("CohereLabs/cohere-transcribe-arabic-07-2026")
    except Exception as e:  # noqa: BLE001
        gated = any(w in str(e).lower() for w in ("gated", "401", "403", "access", "token", "authenticat"))
        print(f"  couldn't download it: {str(e)[:200]}", flush=True)
        sys.exit(3 if gated else 1)

print("Word aligners (Arabic and English wav2vec2, where each word is said)…", flush=True)
for repo in ("jonatasgrosman/wav2vec2-large-xlsr-53-arabic", "facebook/wav2vec2-base-960h"):
    snapshot_download(repo, allow_patterns=["*.json", "*.txt", "*.safetensors", "*.bin"])   # not the Flax / TF copies

print("Nemotron 3 Diarization (who speaks when)…", flush=True)
snapshot_download("nvidia/Nemotron-3-Diarization")

if "whisper" not in SKIP:
    print("Whisper large-v3 (word timings for clips with two or more speakers)…", flush=True)
    from faster_whisper.utils import download_model  # noqa: E402

    download_model(os.environ.get("WHISPER_MODEL", "large-v3"), cache_dir=os.path.join(ROOT, "cache", "whisper"))
print("Speech models ready.", flush=True)
