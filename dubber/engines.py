"""Start the bundled speech engine when needed, and download translation models through Ollama."""
import json
import os
import pathlib
import subprocess
import threading
import time
import urllib.parse
import urllib.request

from .config import ROOT, Settings
from .system import SPEECH_DIR, SPEECH_PY

_proc = None


def _alive(url, timeout=2):
    try:
        with urllib.request.urlopen(url.rstrip("/") + "/health", timeout=timeout):
            return True
    except Exception:  # noqa: BLE001
        return False


def ensure_speech(s: Settings = None, wait=90):
    """If the speech URL is a local address that isn't answering and the bundled engine is installed, start it."""
    global _proc
    s = s or Settings.load()
    if _alive(s.speech_url):
        return "running"
    u = urllib.parse.urlparse(s.speech_url)
    py = pathlib.Path(s.speech_python) if s.speech_python else SPEECH_PY
    if u.hostname not in ("127.0.0.1", "localhost") or not py.exists():
        return "unavailable"
    if _proc is None or _proc.poll() is not None:
        logs = ROOT / "workspace" / "_logs"
        logs.mkdir(parents=True, exist_ok=True)
        # IDLE_UNLOAD_S: the recogniser stays loaded between videos in a batch; freed after 30 min with nothing to do
        env = dict(os.environ, HOST="127.0.0.1", PORT=str(u.port or 49170), PYTHONIOENCODING="utf-8", IDLE_UNLOAD_S="1800")
        if s.speech_cache:     # reuse an existing model cache instead of downloading again
            env.update(WHISPER_CACHE=os.path.join(s.speech_cache, "whisper"), HF_HOME=os.path.join(s.speech_cache, "hf"))
            # keep using the normal Hugging Face login (needed for gated models such as Cohere's)
            token = pathlib.Path.home() / ".cache" / "huggingface" / "token"
            if token.exists():
                env.setdefault("HF_TOKEN_PATH", str(token))
        flags = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
        _proc = subprocess.Popen([str(py), str(SPEECH_DIR / "server.py")], cwd=SPEECH_DIR, env=env,
                                 stdout=open(logs / "speech.log", "ab"), stderr=subprocess.STDOUT, creationflags=flags)
    t0 = time.time()
    while time.time() - t0 < wait:
        if _alive(s.speech_url):
            return "started"
        if _proc.poll() is not None:
            return "crashed"
        time.sleep(1)
    return "starting"


DENO = ROOT / "engines" / "deno" / ("deno.exe" if os.name == "nt" else "deno")    # setup/install.py


def ytdlp_js_args():
    """yt-dlp needs a JavaScript runtime to read YouTube pages, and looks only for deno on PATH by default: the
    app's own deno (installed by setup/install.py), else deno on PATH, else node."""
    import shutil
    if DENO.exists():
        return ["--js-runtimes", f"deno:{DENO}"]
    if not shutil.which("deno") and shutil.which("node"):
        return ["--js-runtimes", "node"]
    return []


LLAMA_SWAP_DIR = ROOT / "engines" / "llama-swap"     # setup/install.py: llama-swap + llama.cpp + config.yaml
_llm, _llm_seen = None, 0.0


def ensure_llm(s: Settings = None, wait=60):
    """The local translator: if the translation URL is this PC and the app's own llama-swap is installed but not
    answering, start it (it loads each model on first use and swaps between them). Any other server (Ollama,
    LM Studio, a llama-swap of your own) is left alone."""
    global _llm, _llm_seen
    s = s or Settings.load()
    root = s.llm_url.rstrip("/").removesuffix("/v1")
    if time.time() - _llm_seen < 30 or _alive(root):
        _llm_seen = time.time()
        return "running"
    u = urllib.parse.urlparse(root)
    exe = LLAMA_SWAP_DIR / ("llama-swap.exe" if os.name == "nt" else "llama-swap")
    if u.hostname not in ("127.0.0.1", "localhost") or not exe.exists():
        return "unavailable"
    if _llm is None or _llm.poll() is not None:
        logs = ROOT / "workspace" / "_logs"
        logs.mkdir(parents=True, exist_ok=True)
        flags = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
        _llm = subprocess.Popen([str(exe), "-config", str(LLAMA_SWAP_DIR / "config.yaml"),
                                 "-listen", f"127.0.0.1:{u.port or 49180}"], cwd=str(LLAMA_SWAP_DIR),
                                stdout=open(logs / "llama-swap.log", "ab"), stderr=subprocess.STDOUT, creationflags=flags)
    t0 = time.time()
    while time.time() - t0 < wait:
        if _alive(root):
            _llm_seen = time.time()
            return "started"
        if _llm.poll() is not None:
            return "crashed"
        time.sleep(1)
    return "starting"


def stop_speech():
    global _proc
    if _proc and _proc.poll() is None:
        _proc.terminate()
    _proc = None


# Expressive voice engines: each in its own Python environment, started on first use (services/tts_sidecar.py).
SIDECARS = {"chatterbox": 49172, "indextts": 49173, "breeze": 49174, "omnivoice": 49176}
_sidecars = {}


def sidecar_python(engine, s: Settings):
    if engine == "chatterbox":
        return pathlib.Path(s.chatterbox_python) if s.chatterbox_python else None
    if engine == "omnivoice":
        return pathlib.Path(s.omnivoice_python) if s.omnivoice_python else None
    if engine == "breeze":
        return pathlib.Path(s.breeze_dir) / ".venv" / "Scripts" / "python.exe" if s.breeze_dir else None
    return pathlib.Path(s.indextts_dir) / ".venv" / "Scripts" / "python.exe" if s.indextts_dir else None


FISH_URL = "https://api.fish.audio"
_fish = {}                                       # the key and model of the last Settings that asked for Fish


def fish_key(s: Settings):
    """Fish Audio's API key: Settings, else FISH_API_KEY, else fish_audio= in the project's .env."""
    if s.fish_api_key:
        return s.fish_api_key.strip()
    if os.environ.get("FISH_API_KEY"):
        return os.environ["FISH_API_KEY"].strip()
    env = ROOT / ".env"
    if env.exists():
        for line in env.read_text(encoding="utf-8", errors="replace").splitlines():
            k, _, v = line.partition("=")
            if k.strip().lower() in ("fish_audio", "fish_api_key") and v.strip():
                return v.strip().strip("\"'")
    return ""


def fish_config():
    """(key, model) for the Fish requests of the current dub (set by ensure_sidecar)."""
    return _fish.get("key", ""), _fish.get("model") or "drama-3"


def sidecar_installed(engine, s: Settings):
    if engine == "boson":
        from .boson import api_key
        return bool(api_key(s))
    if engine == "higgs":
        return higgs_installed(s)
    if engine == "fish":
        return bool(fish_key(s))
    py = sidecar_python(engine, s)
    if not (py and py.exists()):
        return False
    if engine == "indextts":
        return (pathlib.Path(s.indextts_dir) / "checkpoints" / "config.yaml").exists()
    if engine == "breeze":
        return (pathlib.Path(s.breeze_dir) / "breeze-tts-2" / "config.json").exists()
    if engine == "omnivoice":
        return (pathlib.Path(s.omnivoice_model) / "config.json").exists()
    return True


HIGGS_PORT = 49175


def running(engine):
    """Whether the engine's server is already up (no start needed)."""
    if engine in ("fish", "boson"):
        return True                              # a web API: nothing to start
    port = HIGGS_PORT if engine == "higgs" else SIDECARS.get(engine)
    return bool(port) and _alive(f"http://127.0.0.1:{port}")
_higgs = None


def higgs_installed(s: Settings):
    d = pathlib.Path(s.audiocpp_dir or "")
    return (d / "bin" / "audiocpp_server.exe").exists() and (d / s.higgs_model).exists()


# Engines can be started from the dub and, a step earlier, from the background warm-up (pipeline.warm_voices):
# one start at a time, so the same server is never launched twice.
_start_lock = threading.RLock()


def ensure_higgs(s: Settings, wait=120):
    with _start_lock:
        return _ensure_higgs(s, wait)


def _ensure_higgs(s: Settings, wait=120):
    """Start audio.cpp's server with Higgs Audio 3 (loaded on the first line, kept warm); returns its URL."""
    global _higgs
    url = f"http://127.0.0.1:{HIGGS_PORT}"
    if _alive(url):
        return url
    if not higgs_installed(s):
        raise RuntimeError("Higgs Audio 3 isn't installed (audio.cpp + its GGUF in audiocpp_dir).")
    if _higgs is None or _higgs.poll() is not None:
        d = pathlib.Path(s.audiocpp_dir)
        logs = ROOT / "workspace" / "_logs"
        logs.mkdir(parents=True, exist_ok=True)
        cfg = logs / "higgs_server.json"
        cfg.write_text(json.dumps({
            "host": "127.0.0.1", "port": HIGGS_PORT, "backend": "cuda", "lazy_load": True, "max_loaded_models": 1,
            "models": [{"id": "higgs", "family": "higgs_audio_tts", "path": (d / s.higgs_model).as_posix(),
                        "task": "clon", "mode": "offline",
                        "session_options": {"higgs_audio_tts.reference_prefill_mode": "exact"}}]}, indent=1), encoding="utf-8")
        flags = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
        _higgs = subprocess.Popen([str(d / "bin" / "audiocpp_server.exe"), "--config", str(cfg), "--no-ui", "--log",
                                   "--log-file", str(logs / "higgs.log")], cwd=str(d),
                                  stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, creationflags=flags)
    t0 = time.time()
    while time.time() - t0 < wait:
        if _alive(url):
            return url
        if _higgs.poll() is not None:
            raise RuntimeError("The Higgs voice engine crashed on start; see workspace/_logs/higgs.log")
        time.sleep(1)
    raise RuntimeError(f"The Higgs voice engine didn't start in {wait} s")


def ensure_sidecar(engine, s: Settings, wait=180):
    with _start_lock:
        return _ensure_sidecar(engine, s, wait)


def _ensure_sidecar(engine, s: Settings, wait=180):
    """Start the engine's server if it isn't answering; returns its URL."""
    if engine == "boson":
        from .boson import URL, api_key, BosonError
        if not api_key(s):
            raise BosonError("Boson needs an API key (Settings → Services).")
        return URL
    if engine == "higgs":
        return ensure_higgs(s)
    if engine == "fish":
        key = fish_key(s)
        if not key:
            raise RuntimeError("Fish Audio needs an API key (Settings → Services).")
        _fish.update(key=key, model=s.fish_model or "drama-3")
        return FISH_URL
    url = f"http://127.0.0.1:{SIDECARS[engine]}"
    if _alive(url):
        return url
    if not sidecar_installed(engine, s):
        raise RuntimeError(f"The {engine} voice engine isn't installed (Settings → Services).")
    p = _sidecars.get(engine)
    if p is None or p.poll() is not None:
        logs = ROOT / "workspace" / "_logs"
        logs.mkdir(parents=True, exist_ok=True)
        env = dict(os.environ, ENGINE=engine, PORT=str(SIDECARS[engine]), PYTHONIOENCODING="utf-8",
                   INDEXTTS_DIR=s.indextts_dir or "", BREEZE_DIR=s.breeze_dir or "",
                   OMNIVOICE_MODEL=s.omnivoice_model or "")
        if s.speech_cache:
            env["HF_HOME"] = os.path.join(s.speech_cache, "hf")
        cwd = s.indextts_dir if engine == "indextts" else str(ROOT / "services")
        if engine == "indextts":
            env["PYTHONPATH"] = s.indextts_dir
        flags = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
        _sidecars[engine] = p = subprocess.Popen([str(sidecar_python(engine, s)), str(ROOT / "services" / "tts_sidecar.py")],
                                                 cwd=cwd, env=env, stdout=open(logs / f"{engine}.log", "ab"),
                                                 stderr=subprocess.STDOUT, creationflags=flags)
    t0 = time.time()
    while time.time() - t0 < wait:
        if _alive(url):
            return url
        if p.poll() is not None:
            raise RuntimeError(f"The {engine} voice engine crashed on start; see workspace/_logs/{engine}.log")
        time.sleep(1)
    raise RuntimeError(f"The {engine} voice engine didn't start in {wait} s")


def make_room_for(engine, speech_url=None):
    """Before a dub's voice engine starts: unload every OTHER voice engine from the GPU, and the recogniser unless the
    engine is Higgs. Keeping models loaded between videos is only safe one voice engine at a time: Higgs left in
    VRAM plus IndexTTS overflowed the 16 GB card into system RAM and ran ~100x slower (job 20261020-175627).
    Fish Audio runs on Fish's servers: nothing is unloaded for it."""
    if engine in ("fish", "boson"):
        return
    if engine == "higgs" and speech_url:
        # Three resident analysis models plus local Higgs can overflow a 16 GB card.
        # Keep Whisper for timing checks; cloud voice providers keep all analysis models hot.
        try:
            urllib.request.urlopen(urllib.request.Request(f"{speech_url}/unload?keep_whisper=true", method="POST"), timeout=30)
        except Exception:  # noqa: BLE001 - older/external workers may only offer a full unload
            pass
    for other, port in SIDECARS.items():
        if other != engine:
            try:          # the Chatterbox process stays up for the CPU voice check; only its GPU models go
                urllib.request.urlopen(urllib.request.Request(f"http://127.0.0.1:{port}/unload", method="POST"), timeout=30)
            except Exception:  # noqa: BLE001 - not running
                pass
    if engine != "higgs":
        try:
            urllib.request.urlopen(urllib.request.Request(f"http://127.0.0.1:{HIGGS_PORT}/v1/tasks/unload_all_models",
                                                          data=b"{}", headers={"Content-Type": "application/json"},
                                                          method="POST"), timeout=30)
        except Exception:  # noqa: BLE001
            pass
        if speech_url:   # Higgs + the recogniser fit together (13.7 GB measured); the bigger engines need the room
            try:
                urllib.request.urlopen(urllib.request.Request(f"{speech_url}/unload", method="POST"), timeout=30)
            except Exception:  # noqa: BLE001
                pass


def unload_sidecars():
    for engine, port in SIDECARS.items():
        try:
            urllib.request.urlopen(urllib.request.Request(f"http://127.0.0.1:{port}/unload", method="POST"), timeout=30)
        except Exception:  # noqa: BLE001
            pass
    try:
        urllib.request.urlopen(urllib.request.Request(f"http://127.0.0.1:{HIGGS_PORT}/v1/tasks/unload_all_models",
                                                      data=b"{}", headers={"Content-Type": "application/json"},
                                                      method="POST"), timeout=30)
    except Exception:  # noqa: BLE001
        pass


def ollama_pull(name, on_progress=lambda frac, msg: None):
    """Stream `ollama pull` through its HTTP API so the app can show a progress bar."""
    req = urllib.request.Request("http://127.0.0.1:11434/api/pull", json.dumps({"name": name}).encode(),
                                 {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=24 * 3600) as r:
        for line in r:
            if not line.strip():
                continue
            d = json.loads(line)
            if d.get("error"):
                raise RuntimeError(d["error"])
            total, done = d.get("total"), d.get("completed")
            on_progress((done / total) if total and done else None, d.get("status", ""))
            if d.get("status") == "success":
                return True
    return True


def use_ollama(model):
    """Point the app at Ollama's OpenAI-compatible endpoint with this model."""
    s = Settings.load()
    s.llm_url, s.llm_api_key, s.llm_model = "http://127.0.0.1:11434/v1", "", model
    if s.second_model and s.second_model == model:
        s.second_model = ""
    s.save()
    return s
