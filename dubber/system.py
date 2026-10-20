"""System check for the setup wizard: GPU, disk, tools, services, and a recommended setup for this machine."""
import json
import shutil
import subprocess
import urllib.request

from .config import ROOT, Settings

SPEECH_DIR = ROOT / "services" / "speech"
SPEECH_PY = SPEECH_DIR / (".venv/Scripts/python.exe" if (SPEECH_DIR / ".venv/Scripts").exists() else ".venv/bin/python")

# Translation models offered when the user has no translation server yet (Ollama library names, Apache-2.0 Qwen).
OLLAMA_MODELS = [
    {"name": "qwen3:14b", "vram": 12, "size_gb": 9.3, "label": "Qwen3 14B · best on 12–16 GB"},
    {"name": "qwen3:8b", "vram": 8, "size_gb": 5.2, "label": "Qwen3 8B · good on 8–12 GB"},
    {"name": "qwen3:4b", "vram": 5, "size_gb": 2.6, "label": "Qwen3 4B · small GPUs (review carefully)"},
]


def _get(url, timeout=3):
    with urllib.request.urlopen(url, timeout=timeout) as r:
        return json.loads(r.read())


def gpu():
    exe = shutil.which("nvidia-smi")
    if not exe:
        return None
    try:
        out = subprocess.check_output([exe, "--query-gpu=name,memory.total,memory.free,driver_version",
                                       "--format=csv,noheader,nounits"], text=True, timeout=10).strip().splitlines()[0]
        name, total, free, driver = [x.strip() for x in out.split(",")]
        return {"name": name, "vram_gb": round(int(total) / 1024, 1), "free_gb": round(int(free) / 1024, 1),
                "driver": driver}
    except Exception:  # noqa: BLE001
        return None


def ffmpeg_info():
    exe = shutil.which("ffmpeg")
    if not exe:
        return {"ok": False}
    try:
        filters = subprocess.check_output([exe, "-hide_banner", "-filters"], text=True, timeout=10,
                                          stderr=subprocess.DEVNULL)
        return {"ok": True, "libass": " subtitles " in filters}
    except Exception:  # noqa: BLE001
        return {"ok": True, "libass": False}


def ollama():
    try:
        tags = _get("http://127.0.0.1:11434/api/tags")
        return {"running": True, "models": [m["name"] for m in tags.get("models", [])]}
    except Exception:  # noqa: BLE001
        return {"running": False, "installed": bool(shutil.which("ollama")), "models": []}


def recommend(vram_gb, models_available):
    """Pick a setup for this GPU. Prefers models already on the user's server."""
    def find(*pats):
        import re
        for p in pats:
            m = next((n for n in models_available if re.search(p, n, re.I)), None)
            if m:
                return m
        return None
    v = vram_gb or 0
    if v >= 15:
        main = find(r"swift.*27b(?!.*uncensored)", r"27b", r"32b", r"qwen3:14b", r"14b")
        second = find(r"qwen.*9b", r"9b", r"qwen3:8b", r"8b")
        tier = "16 GB+"
    elif v >= 10:
        main = find(r"qwen3:14b", r"14b", r"qwen.*9b", r"9b", r"qwen3:8b", r"8b")
        second, tier = None, "12 GB"
    elif v >= 6:
        main, second, tier = find(r"qwen3:8b", r"8b", r"7b", r"qwen3:4b", r"4b"), None, "8 GB"
    else:
        main, second, tier = find(r"qwen3:4b", r"4b", r"3b"), None, "small GPU / CPU"
    want = next((m for m in OLLAMA_MODELS if v >= m["vram"]), OLLAMA_MODELS[-1])
    return {"tier": tier, "llm_model": main, "second_model": second, "download": None if main else want}


def _speech(s):
    try:
        h = _get(s.speech_url.rstrip("/") + "/health")
        return {"ok": True, "asr_model": h.get("asr_model"), "engines": h.get("engines", [])}
    except Exception as e:  # noqa: BLE001
        return {"ok": False, "error": type(e).__name__}


def _llm(s):
    try:
        from .backends import ChatLLM
        names = ChatLLM.for_settings(s).models()
        return {"ok": True, "models": names, "configured": s.llm_model, "has_configured": s.llm_model in names}
    except Exception as e:  # noqa: BLE001
        return {"ok": False, "error": type(e).__name__, "models": [], "configured": s.llm_model}


def check():
    # Probes run in parallel: on Windows a refused local connection takes ~2 s, so serial checks feel sluggish.
    from concurrent.futures import ThreadPoolExecutor
    s = Settings.load()
    disk = shutil.disk_usage(ROOT)
    with ThreadPoolExecutor(6) as ex:
        f = {k: ex.submit(fn) for k, fn in {"gpu": gpu, "ffmpeg": ffmpeg_info, "ollama": ollama,
                                              "speech": lambda: _speech(s), "llm": lambda: _llm(s)}.items()}
        r = {k: v.result() for k, v in f.items()}
    g = r["gpu"]
    out = {"gpu": g, "disk_free_gb": round(disk.free / 2**30, 1), "ffmpeg": r["ffmpeg"],
           "ytdlp": bool(shutil.which("yt-dlp")), "speech": r["speech"], "llm": r["llm"], "ollama": r["ollama"],
           "bundled_speech": {"installed": SPEECH_PY.exists(), "path": str(SPEECH_DIR)}}
    models = (out["llm"] or {}).get("models") or out["ollama"].get("models") or []
    out["recommended"] = recommend(g["vram_gb"] if g else 0, models)
    out["ollama_models"] = OLLAMA_MODELS
    out["ready"] = bool(out["ffmpeg"]["ok"] and out["speech"]["ok"] and out["llm"]["ok"] and
                        out["llm"].get("has_configured"))
    return out
