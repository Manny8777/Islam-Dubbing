"""Check the studio's setup: what is installed, what is missing, and where each step will run.

    .venv\\Scripts\\python.exe setup\\doctor.py          # readable report
    .venv\\Scripts\\python.exe setup\\doctor.py --json   # for an AI agent
    ... setup\\doctor.py --quick                          # files only, no test imports (seconds instead of a minute)

Exit code 0 when everything the chosen settings need is in place, 1 otherwise. Never prints API keys: only whether
each one is set.
"""
import json
import os
import pathlib
import shutil
import subprocess
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "setup"))
import detect  # noqa: E402
from profiles import KEY_HELP  # noqa: E402

WIN = os.name == "nt"
ENGINES = ROOT / "engines"


def py_of(d):
    return pathlib.Path(d) / ".venv" / ("Scripts/python.exe" if WIN else "bin/python")


def imports(py, modules, quick):
    if not pathlib.Path(py).exists():
        return False, "not installed"
    if quick:
        return True, "installed"
    code = "; ".join(f"import {m}" for m in modules) + "; import torch; print(torch.cuda.is_available())" \
        if "torch" in modules else "; ".join(f"import {m}" for m in modules)
    p = subprocess.run([str(py), "-c", code], capture_output=True, text=True, timeout=300)
    if p.returncode:
        return False, (p.stderr.strip().splitlines() or ["import failed"])[-1][:160]
    return True, "GPU" if p.stdout.strip() == "True" else ("CPU only" if "torch" in modules else "ok")


def settings():
    f = ROOT / "settings.json"
    s = json.loads(f.read_text(encoding="utf-8")) if f.exists() else {}
    sys.path.insert(0, str(ROOT))
    try:
        from dubber.config import Settings
        d = Settings.load()
        return {k: getattr(d, k) for k in vars(d)}, f.exists()
    except Exception:  # noqa: BLE001 - the app's own environment isn't installed yet
        return s, f.exists()


def check(quick=False):
    s, have_settings = settings()
    rows = []                                   # (area, ok, needed, detail)

    def add(area, ok, needed, detail):
        rows.append({"area": area, "ok": bool(ok), "needed": bool(needed), "detail": detail})

    llm, proof = s.get("llm_model", ""), s.get("proof_model") or s.get("llm_model", "")
    asr = s.get("whisper_model", "")
    engines = {(v or {}).get("engine") for v in (s.get("voices") or {}).values()}
    local_llm = any(m and not (m.startswith("claude-") or m.startswith("gemini") or m.startswith("subscription:")) for m in (llm, proof))

    info = detect.detect()
    g = info["gpu"]
    add("GPU", bool(g and g["driver_ok"]), False,
        f"{g['name']} {g['vram_gb']} GB, driver {g['driver']}" if g else "no NVIDIA GPU (the cloud profile works without one)")
    add("Settings", have_settings, True, "settings.json" if have_settings else "missing: run setup/install.py")
    add("App environment", py_of(ROOT).exists(), True, str(py_of(ROOT).relative_to(ROOT)))
    ff = shutil.which("ffmpeg")
    add("ffmpeg", ff, True, ff or "not on PATH (install.py installs it with winget)")
    ok, d = imports(py_of(ROOT), ["yt_dlp", "yt_dlp_ejs"], quick)
    deno = ENGINES / "deno" / ("deno.exe" if WIN else "deno")
    js = "the app's Deno" if deno.exists() else "Deno" if shutil.which("deno") else "Node.js" if shutil.which("node") else ""
    add("Video downloads (yt-dlp)", ok and js, False,
        f"ready, YouTube through {js}" if ok and js else
        "yt-dlp missing: run setup/install.py" if not ok else
        "no JavaScript runtime: YouTube links may fail (setup/install.py installs Deno)")

    ok, d = imports(py_of(ROOT / "services" / "speech"), ["torch", "transformers", "faster_whisper"], quick)
    add("Speech engine", ok, True, d)
    cache = ROOT / "services" / "speech" / "cache" / "hf" / "hub"
    if s.get("speech_cache"):
        cache = pathlib.Path(s["speech_cache"]) / "hf" / "hub"
    if asr.startswith("cohere:"):
        cohere = cache / "models--CohereLabs--cohere-transcribe-arabic-07-2026"
        add("Cohere Transcribe model", cohere.exists(), True,
            "downloaded" if cohere.exists() else "missing: needs a Hugging Face token (install.py --hf-token)")
    nemo = cache / "models--nvidia--Nemotron-3-Diarization"
    add("Nemotron speaker model", nemo.exists(), s.get("guess_speakers", True),
        "downloaded" if nemo.exists() else "downloads on first use")

    if s.get("tts_min_match", 0) or s.get("guess_speakers", True):
        ok, d = imports(s.get("chatterbox_python") or py_of(ENGINES / "chatterbox"), ["chatterbox"], quick)
        add("Chatterbox (voice match)", ok, True, d)
    if s.get("enhance_voice", True):
        ok, d = imports(s.get("enhancer_python") or py_of(ENGINES / "enhance"), ["resemble_enhance"], quick)
        add("Resemble Enhance (voice clean-up)", ok, True, d)
    if s.get("keep_background"):
        ok, d = imports(s.get("mdx_python") or py_of(ENGINES / "mdx"), ["audio_separator.separator", "onnxruntime"], quick)
        model = pathlib.Path(s.get("mdx_model_dir") or ENGINES / "mdx" / "models") / "UVR-MDX-NET-Inst_HQ_4.onnx"
        add("MDX-Net background (CPU)", ok and model.is_file(), True,
            d if not ok else "ready" if model.is_file() else "missing model: setup/install.py --only mdx")
    if s.get("clean_audio") or s.get("clean_reference"):
        ok, d = imports(s.get("cleaner_python") or py_of(ENGINES / "cleaner"), ["demucs"], quick)
        add("Demucs (source/reference cleaning)", ok, True, d)

    if "higgs" in engines:
        a = pathlib.Path(s.get("audiocpp_dir") or ENGINES / "audiocpp")
        exe, model = a / "bin" / "audiocpp_server.exe", a / s.get("higgs_model", "")
        runs = exe.exists() and subprocess.run([str(exe), "--version"], capture_output=True, timeout=60).returncode == 0
        add("Higgs 3 voices", runs and model.exists(), True,
            "ready" if runs and model.exists() else
            "missing audio.cpp" if not exe.exists() else
            "audio.cpp doesn't start (a CUDA DLL is missing: run setup/install.py --only higgs)" if not runs else
            "missing the Higgs model")
    if local_llm:
        sw = ENGINES / "llama-swap" / "config.yaml"
        own = "127.0.0.1:49180" in s.get("llm_url", "")
        detail = f"{llm} via {s.get('llm_url')}"
        if own:
            gemma = list((ROOT / "models").rglob("*.gguf"))
            add("Local translator", sw.exists() and gemma, True, detail if sw.exists() and gemma else "llama-swap or Gemma missing")
        else:
            add("Local translator", True, True, detail + " (your own server)")

    keys = {"anthropic_api_key": "ANTHROPIC_API_KEY", "google_api_key": "GEMINI_API_KEY", "fish_api_key": "FISH_API_KEY"}
    have = {k: bool(s.get(k) or os.environ.get(env)) for k, env in keys.items()}
    if any(m.startswith("claude-") for m in (llm, proof)):
        add("Anthropic API key", have["anthropic_api_key"], True,
            "set" if have["anthropic_api_key"] else f"missing: {KEY_HELP['anthropic_api_key'][1]}")
    if any(m.startswith("gemini") for m in (llm, proof)):
        add("Google API key", have["google_api_key"], True,
            "set" if have["google_api_key"] else f"missing: {KEY_HELP['google_api_key'][1]}")
    if any(m.startswith('subscription:') for m in (llm, proof)):
        from dubber import subscriptions
        connected = subscriptions.status()
        for provider in ('gemini', 'chatgpt'):
            if any((m == 'subscription:gemini' or m.startswith('subscription:gemini/')) if provider == 'gemini' else m.startswith('subscription:chatgpt/') for m in (llm, proof)):
                ok = connected[provider]['connected']
                add(provider.title()+' subscription', ok, True, 'connected' if ok else 'connect in Settings → Services')
    if "fish" in engines or asr.startswith("fish:"):
        add("Fish Audio API key", have["fish_api_key"], True,
            "set" if have["fish_api_key"] else f"missing: {KEY_HELP['fish_api_key'][1]}")

    plan = {"transcribe": asr, "speakers": s.get("speaker_detector", "nemotron") if s.get("guess_speakers", True) else "off",
            "proofread": proof, "translate": llm, "voices": ", ".join(sorted(e for e in engines if e))}
    ready = all(r["ok"] for r in rows if r["needed"])
    return {"ready": ready, "checks": rows, "pipeline": plan, "hardware": info}


def main():
    r = check(quick="--quick" in sys.argv)
    if "--json" in sys.argv:
        print(json.dumps(r, indent=1))
    else:
        for c in r["checks"]:
            mark = "OK " if c["ok"] else ("!! " if c["needed"] else "-- ")
            print(f"{mark} {c['area']:<34} {c['detail']}")
        print("\nWhat runs where:")
        for k, v in r["pipeline"].items():
            print(f"    {k:<11} {v}")
        print("\n" + ("Ready: start the app with run.bat" if r["ready"] else
                      "Not ready: fix the lines marked !! (setup/install.py installs what's missing)"))
    return 0 if r["ready"] else 1


if __name__ == "__main__":
    sys.exit(main())
