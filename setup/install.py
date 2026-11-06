"""Install the dubbing studio's engines and models for one setup profile. Safe to run again: done steps are skipped.

    install.bat                                  # Windows: installs uv, then runs this with the recommended profile
    uv run --python 3.11 setup/install.py --profile auto
    uv run --python 3.11 setup/install.py --profile local8 --yes

Options
    --profile auto|local16|local8|hybrid|cloud   which engines and models (setup/profiles.py); auto = setup/detect.py
    --yes                                         don't ask before large downloads
    --only speech,higgs,...                       just these components (see profiles.py)
    --hf-token <token>                            save a Hugging Face token (Cohere Transcribe is gated)
    --skip-models                                 install the engines but download no models

Everything goes inside this folder: engines/ (one environment per engine), models/, services/speech/.venv and
services/speech/cache. Standard library only, so it runs on any Python 3.10+. Exit codes: 0 done, 1 a step failed,
3 the Hugging Face token / model terms are missing (see the message).
"""
import argparse
import json
import os
import pathlib
import shutil
import subprocess
import sys
import tempfile
import urllib.request
import zipfile

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "setup"))
import detect  # noqa: E402
from profiles import KEY_HELP, PROFILES  # noqa: E402

ENGINES, MODELS = ROOT / "engines", ROOT / "models"
WIN = os.name == "nt"
PY = "3.11"
TORCH_CUDA = "https://download.pytorch.org/whl/cu128"

# Releases the app was tested with
AUDIOCPP = "https://github.com/0xShug0/audio.cpp/releases/download/v0.9.2/audio-v0.9.2-"
AUDIOCPP_ZIP = AUDIOCPP + "bin-windows-x64-cuda12.4.zip"
AUDIOCPP_CUDART = AUDIOCPP + "cudart-windows-x64-cuda12.4.zip"      # cudart, cuBLAS and cuFFT (Higgs needs cuFFT)
LLAMACPP_ZIP = "https://github.com/ggml-org/llama.cpp/releases/download/b10964/llama-b10964-bin-win-cuda-12.4-x64.zip"
CUDART_ZIP = "https://github.com/ggml-org/llama.cpp/releases/download/b10964/cudart-llama-bin-win-cuda-12.4-x64.zip"
LLAMASWAP_ZIP = "https://github.com/mostlygeek/llama-swap/releases/download/v256/llama-swap_256_windows_amd64.zip"
DENO_ZIP = "https://github.com/denoland/deno/releases/latest/download/deno-x86_64-pc-windows-msvc.zip"
HF = "https://huggingface.co"
HIGGS = ("audio-cpp/audio.cpp-gguf", "Higgs-Audio-v3-TTS-4B-GGUF/higgs-audio-v3-tts-4b-q8_0.gguf", 4.75)
GEMMA = ("unsloth/gemma-4-26b-a4b-it-GGUF", "gemma-4-26B-A4B-it-UD-IQ4_XS.gguf", 13.6)
LLAMA_SWAP_PORT = 49180


def say(msg):
    print(msg, flush=True)


def step(title):
    say(f"\n=== {title} ===")


def run(cmd, **kw):
    say("  > " + " ".join(str(c) for c in cmd if not str(c).startswith("hf_")))
    subprocess.run([str(c) for c in cmd], check=True, **kw)


def venv_python(d):
    return d / ".venv" / ("Scripts/python.exe" if WIN else "bin/python")


def uv():
    exe = shutil.which("uv")
    if not exe:
        raise SystemExit("uv is not installed. Run install.bat (it installs uv), or see https://docs.astral.sh/uv/")
    return exe


def make_venv(d, python=PY):
    py = venv_python(d)
    if not py.exists():
        d.mkdir(parents=True, exist_ok=True)
        run([uv(), "venv", d / ".venv", "--python", python])
    return py


def pip(py, *args):
    run([uv(), "pip", "install", "--python", py, *args])


def torch(py, kind, version=None, index=TORCH_CUDA):
    pkgs = [f"torch=={version}", f"torchaudio=={version}"] if version else ["torch", "torchaudio"]
    if kind == "cuda":
        pip(py, *pkgs, "--index-url", index)
    else:
        pip(py, *pkgs)


def has_module(py, module):
    return subprocess.run([str(py), "-c", f"import {module}"], capture_output=True).returncode == 0


def download(url, dest, label, headers=None):
    """Download with a progress line, resuming a partial file."""
    dest = pathlib.Path(dest)
    if dest.exists() and dest.stat().st_size > 0:
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_suffix(dest.suffix + ".part")
    have = part.stat().st_size if part.exists() else 0
    req = urllib.request.Request(url, headers={**(headers or {}), **({"Range": f"bytes={have}-"} if have else {})})
    with urllib.request.urlopen(req, timeout=60) as r, open(part, "ab" if have else "wb") as f:
        total = int(r.headers.get("Content-Length") or 0) + have
        done, last = have, -1
        while chunk := r.read(1 << 20):
            f.write(chunk)
            done += len(chunk)
            pct = int(done * 100 / total) if total else 0
            if pct != last and pct % 5 == 0:
                say(f"  {label}: {pct}% of {total / 2**30:.2f} GB")
                last = pct
    part.replace(dest)
    return dest


def unzip(zpath, into):
    into.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zpath) as z:
        z.extractall(into)


def hf_url(repo, path):
    return f"{HF}/{repo}/resolve/main/{path}"


# ------------------------------------------------------------------ components
def app_env(a):
    step("App (Python environment) + Deno for video downloads")
    py = make_venv(ROOT)
    pip(py, "-r", ROOT / "requirements.txt")
    # yt-dlp needs a JavaScript runtime for YouTube; the app points it at this copy (dubber/engines.ytdlp_js_args)
    deno = ENGINES / "deno" / ("deno.exe" if WIN else "deno")
    if not deno.exists() and WIN:
        z = download(DENO_ZIP, ENGINES / "_downloads" / "deno.zip", "Deno")
        unzip(z, deno.parent)


def ffmpeg(a):
    step("ffmpeg")
    if shutil.which("ffmpeg"):
        say("  found")
        return
    if WIN and shutil.which("winget"):
        run(["winget", "install", "-e", "--id", "Gyan.FFmpeg", "--accept-source-agreements",
             "--accept-package-agreements"])
        say("  installed: open a NEW terminal before starting the app so ffmpeg is on PATH")
    else:
        raise RuntimeError("Install ffmpeg (a full build with libass and NVENC) and put it on PATH")


def speech(a):
    step("Speech engine: Cohere Transcribe, Nemotron 3 Diarization, Whisper word timings")
    d = ROOT / "services" / "speech"
    py = make_venv(d)
    if not has_module(py, "torch"):
        torch(py, a.torch)
    pip(py, "-r", ROOT / "setup" / "requirements" / "speech.txt")


def chatterbox(a):
    step("Chatterbox (voice fingerprints for the voice-match check)")
    py = make_venv(ENGINES / "chatterbox")
    if not has_module(py, "torch"):
        torch(py, a.torch)
    pip(py, "-r", ROOT / "setup" / "requirements" / "chatterbox.txt")


def enhance(a):
    step("Resemble Enhance (cleans the dubbed voice)")
    py = make_venv(ENGINES / "enhance")
    if not has_module(py, "torch"):
        torch(py, a.torch, "2.1.1", "https://download.pytorch.org/whl/cu121")
    pip(py, "-r", ROOT / "setup" / "requirements" / "enhance.txt")
    pip(py, "resemble-enhance==0.0.1", "--no-deps")
    site = subprocess.check_output([str(py), "-c", "import sysconfig; print(sysconfig.get_paths()['purelib'])"],
                                   text=True).strip()
    shutil.copytree(ROOT / "setup" / "stubs" / "deepspeed", pathlib.Path(site) / "deepspeed", dirs_exist_ok=True)


def cleaner(a):
    step("Demucs (optional source and voice-reference cleaning)")
    py = make_venv(ENGINES / "cleaner")
    if not has_module(py, "torch"):
        torch(py, a.torch)
    pip(py, "-r", ROOT / "setup" / "requirements" / "cleaner.txt")


def mdx(a):
    step("MDX-Net Inst HQ 4 (same background separator as deendub.com, CPU)")
    py = make_venv(ENGINES / "mdx")
    if not has_module(py, "torch"):
        pip(py, "torch==2.15.0", "torchaudio==2.15.0", "torchvision==0.29.2",
            "--index-url", "https://download.pytorch.org/whl/cpu")
    pip(py, "-r", ROOT / "setup" / "requirements" / "mdx.txt")
    if not a.skip_models:
        run([py, "-c", "import sys; from audio_separator.separator import Separator; "
             "s=Separator(model_file_dir=sys.argv[1], output_single_stem='Instrumental'); "
             "s.download_model_and_data('UVR-MDX-NET-Inst_HQ_4.onnx')", ENGINES / "mdx" / "models"])


def cudart(into):
    if not (into / "cudart64_12.dll").exists():
        tmp = download(CUDART_ZIP, ENGINES / "_downloads" / pathlib.Path(CUDART_ZIP).name, "CUDA runtime")
        unzip(tmp, into)


def higgs(a):
    step("Higgs Audio 3 voices (audio.cpp)")
    d = ENGINES / "audiocpp"
    if not (d / "bin" / "audiocpp_server.exe").exists():
        z = download(AUDIOCPP_ZIP, ENGINES / "_downloads" / pathlib.Path(AUDIOCPP_ZIP).name, "audio.cpp")
        tmp = pathlib.Path(tempfile.mkdtemp(dir=ENGINES))
        unzip(z, tmp)
        server = next(tmp.rglob("audiocpp_server.exe"))
        shutil.copytree(server.parent, d / "bin", dirs_exist_ok=True)
        shutil.rmtree(tmp, ignore_errors=True)
    if not (d / "bin" / "cufft64_11.dll").exists():
        z = download(AUDIOCPP_CUDART, ENGINES / "_downloads" / pathlib.Path(AUDIOCPP_CUDART).name, "CUDA runtime (audio.cpp)")
        tmp = pathlib.Path(tempfile.mkdtemp(dir=ENGINES))
        unzip(z, tmp)
        for dll in tmp.rglob("*.dll"):
            shutil.copy2(dll, d / "bin" / dll.name)
        shutil.rmtree(tmp, ignore_errors=True)
    if not a.skip_models:
        repo, path, gb = HIGGS
        download(hf_url(repo, path), d / "models" / path, f"Higgs 3 model ({gb} GB)")


def llm(a):
    step("Local translator: llama.cpp + llama-swap + Gemma 4 26B")
    lc, sw = ENGINES / "llama.cpp", ENGINES / "llama-swap"
    if not (lc / "llama-server.exe").exists():
        z = download(LLAMACPP_ZIP, ENGINES / "_downloads" / pathlib.Path(LLAMACPP_ZIP).name, "llama.cpp")
        unzip(z, lc)
    cudart(lc)
    if not (sw / "llama-swap.exe").exists():
        z = download(LLAMASWAP_ZIP, ENGINES / "_downloads" / pathlib.Path(LLAMASWAP_ZIP).name, "llama-swap")
        unzip(z, sw)
    repo, path, gb = GEMMA
    model = MODELS / "gemma-4-26b-a4b" / path
    if not a.skip_models:
        download(hf_url(repo, path), model, f"Gemma 4 26B ({gb} GB)")
    server = (lc / "llama-server.exe").as_posix()
    common = "--host 127.0.0.1 --port ${PORT} --parallel 1 --jinja --slots --ctx-size 8192 --gpu-layers 999 --flash-attn on"
    (sw / "config.yaml").write_text(f"""# Written by setup/install.py. The app starts llama-swap on 127.0.0.1:{LLAMA_SWAP_PORT}.
healthCheckTimeout: 300
globalTTL: 3600
models:
  # Gemma 4 26B-A4B IT (unsloth UD-IQ4_XS, 13.6 GB): fully on a 16 GB card
  Gemma-4-26B-A4B-It-IQ4_XS:
    cmd: {server} {common} --alias Gemma-4-26B-A4B-It-IQ4_XS --model {model.as_posix()}
    proxy: http://127.0.0.1:${{PORT}}
  # The same model for 8-12 GB cards: every expert layer in system RAM (needs 32 GB RAM), ~1.4x slower
  Gemma-4-26B-A4B-It-IQ4_XS-8GB:
    cmd: {server} {common} --cpu-moe --alias Gemma-4-26B-A4B-It-IQ4_XS-8GB --model {model.as_posix()}
    proxy: http://127.0.0.1:${{PORT}}
""", encoding="utf-8")


def speech_models(a):
    step("Speech models (Cohere Transcribe, Nemotron 3 Diarization, Whisper large-v3)")
    py = venv_python(ROOT / "services" / "speech")
    env = dict(os.environ, HF_HOME=str(ROOT / "services" / "speech" / "cache" / "hf"), PYTHONIOENCODING="utf-8")
    if not str(PROFILES[a.profile_name]["settings"].get("whisper_model", "")).startswith("cohere"):
        env["PREFETCH_SKIP"] = "cohere,whisper"      # the cloud profile transcribes with Fish Audio
    if a.hf_token:
        run([py, "-c", "import sys; from huggingface_hub import login; login(token=sys.argv[1], add_to_git_credential=False)",
             a.hf_token], env=env)
    p = subprocess.run([str(py), str(ROOT / "services" / "speech" / "prefetch.py")], env=env)
    if p.returncode == 3:
        name, url = KEY_HELP["hf_token"]
        say(f"\nCohere Transcribe is a gated model. To download it:\n"
            f"  1. Sign in at https://huggingface.co and accept the terms on "
            f"https://huggingface.co/CohereLabs/cohere-transcribe-arabic-07-2026\n"
            f"  2. Create a read token at {url}\n"
            f"  3. Run this installer again with  --hf-token <token>")
        raise SystemExit(3)
    if p.returncode:
        raise RuntimeError("speech model download failed (see above)")


def settings(a, profile):
    """settings.json for this profile: created once; later runs only fill in what the profile needs."""
    step("Settings")
    path = ROOT / "settings.json"
    cur = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    want = dict(PROFILES[profile]["settings"])
    if "llm" in PROFILES[profile]["components"]:
        want["llm_url"] = f"http://127.0.0.1:{LLAMA_SWAP_PORT}/v1"
    new = not path.exists()
    # a first install or --reset-settings sets the profile's values; later runs only add what's missing, so the
    # person's own choices in the app survive re-running the installer
    changed = {k: v for k, v in want.items() if (new or a.reset_settings or k not in cur) and cur.get(k) != v}
    cur.update(changed)
    path.write_text(json.dumps(cur, ensure_ascii=False, indent=2), encoding="utf-8")
    say(f"  {'created' if new else 'checked'} settings.json for profile {profile}"
        + (f"; set {', '.join(changed)}" if changed else ""))
    need = [k for k in PROFILES[profile]["keys"] if not any(cur.get(x) for x in k.split("|"))]
    for k in need:
        names = [KEY_HELP[x] for x in k.split("|")]
        say("  API key needed: " + " or ".join(f"{n} - get one at {u}" for n, u in names)
            + ". Paste it in the app: Settings -> Services.")


COMPONENTS = {"speech": speech, "chatterbox": chatterbox, "enhance": enhance, "cleaner": cleaner,
              "mdx": mdx, "higgs": higgs, "llm": llm}


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--profile", default="auto", choices=["auto", *PROFILES])
    ap.add_argument("--yes", action="store_true")
    ap.add_argument("--only", default="")
    ap.add_argument("--hf-token", default="")
    ap.add_argument("--skip-models", action="store_true")
    ap.add_argument("--reset-settings", action="store_true", help="overwrite the profile's settings even if you changed them")
    a = ap.parse_args()
    if not WIN:
        say("Note: this installer is written for Windows; on Linux/macOS use the 'cloud' profile and see CONTRIBUTING.md.")
    info = detect.detect()
    profile = info["recommended_profile"] if a.profile == "auto" else a.profile
    p = PROFILES[profile]
    a.profile_name = profile
    a.torch = p["torch"] if info["gpu"] else "cpu"
    parts = [x for x in a.only.split(",") if x] or p["components"]
    say(f"Profile: {profile} - {p['summary']}")
    say(f"Components: {', '.join(parts)}   (about {p['disk_gb']} GB of disk; {info['disk_free_gb']} GB free)")
    if not a.yes and not a.only:
        if input("Continue? [y/N] ").strip().lower() not in ("y", "yes"):
            return 1
    ENGINES.mkdir(exist_ok=True)
    try:
        app_env(a)
        ffmpeg(a)
        for c in parts:
            COMPONENTS[c](a)
        if "speech" in parts and not a.skip_models:
            speech_models(a)
        settings(a, profile)
    except subprocess.CalledProcessError as e:
        say(f"\nA step failed (exit {e.returncode}). Fix the error above and run the installer again; finished steps are skipped.")
        return 1
    except RuntimeError as e:
        say(f"\n{e}")
        return 1
    shutil.rmtree(ENGINES / "_downloads", ignore_errors=True)
    say("\nDone. Check everything with:  .venv\\Scripts\\python.exe setup\\doctor.py   then start the app with run.bat")
    return 0


if __name__ == "__main__":
    sys.exit(main())
