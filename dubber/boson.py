"""Hosted Higgs 3, with a studio-wide limit and resumable first-take downloads."""
import base64
from concurrent.futures import ThreadPoolExecutor, TimeoutError
import io
import os
from pathlib import Path
import threading

import requests
import soundfile as sf

URL = "https://api.boson.ai/v1/audio/speech"
MODEL = "higgs-tts-3"
CONCURRENCY = 64
_slots = threading.BoundedSemaphore(CONCURRENCY)


class BosonError(RuntimeError):
    """A service failure must not trigger the local engine's reference fallback."""


def api_key(settings):
    return (settings.boson_api_key or os.environ.get("BOSON_API_KEY", "")).strip()


def speak(key, text, language, reference, reference_text, cancel=None):
    if not key:
        raise BosonError("Boson needs an API key (Settings → Services).")
    if not text.strip() or len(text) > 5000:
        raise BosonError("Boson requires 1–5,000 characters per line. Split this line before retrying.")
    cancel = cancel or threading.Event()
    payload = {"model": MODEL, "input": text, "language": language, "response_format": "wav",
               "normalize": False, "ref_audio": base64.b64encode(Path(reference).read_bytes()).decode("ascii"),
               "ref_text": reference_text}
    for attempt in range(3):
        if cancel.is_set():
            raise BosonError("Boson batch stopped; completed audio is saved for resume.")
        try:
            with _slots:
                if cancel.is_set():
                    raise BosonError("Boson batch stopped; completed audio is saved for resume.")
                response = requests.post(URL, json=payload, headers={"Authorization": f"Bearer {key}"},
                                         timeout=(20, 180), allow_redirects=False)
        except requests.RequestException:
            # A lost response can still have been billed: leave an explicit retry to the user.
            raise BosonError("Boson connection interrupted. Resume to retry missing audio; completed takes are saved.") from None
        if response.status_code == 200:
            try:
                info = sf.info(io.BytesIO(response.content))
                if info.format != "WAV" or info.frames <= 0:
                    raise ValueError("empty or unexpected audio")
            except Exception:
                raise BosonError("Boson returned invalid audio. Retry this line.") from None
            return response.content
        try:
            detail = response.json().get("error", {})
            error_type = (detail.get("type", ""), detail.get("code", "")) if isinstance(detail, dict) else ()
        except (ValueError, AttributeError):
            error_type = ()
        if response.status_code in (401, 403):
            raise BosonError("Boson refused the API key. Check it in Settings → Services.")
        if response.status_code == 402 or "insufficient_quota" in error_type:
            raise BosonError("Boson credit is exhausted. Add credit to your Boson account, then resume.")
        transient = response.status_code == 429 or 500 <= response.status_code < 600
        if transient and attempt < 2:
            try:
                delay = max(1., min(30., float(response.headers.get("Retry-After", 2 ** (attempt + 1)))))
            except (ValueError, TypeError):
                delay = 2 ** (attempt + 1)
            if cancel.wait(delay):
                raise BosonError("Boson batch stopped; completed audio is saved for resume.")
            continue
        if response.status_code == 429:
            raise BosonError("Boson is rate limiting requests after three attempts. Completed audio is saved; resume shortly.")
        raise BosonError(f"Boson could not generate this line (HTTP {response.status_code}). Completed audio is saved.")


class Batch:
    """Only network requests run in parallel; references and postprocessing stay on the coordinator.

    Download each successful raw take immediately, even if an earlier line fails or
    the user cancels. Resume can process these files without paying for them again.
    """
    def __init__(self, key, specs, heartbeat=lambda: None):
        self.key = key
        self.cancel = threading.Event()
        self.heartbeat = heartbeat
        self.failure = None
        self.failure_lock = threading.Lock()
        self.pool = ThreadPoolExecutor(max_workers=CONCURRENCY, thread_name_prefix="boson")
        self.futures = {spec["id"]: self.pool.submit(self._download, spec) for spec in specs}

    def _download(self, spec):
        path = spec["path"]
        if path.exists():
            return path.read_bytes()
        try:
            audio = speak(self.key, spec["text"], spec["language"], spec["reference"], spec["reference_text"], self.cancel)
            pending = path.with_suffix(".part")
            pending.write_bytes(audio)
            pending.replace(path)
            return audio
        except Exception as error:
            with self.failure_lock:
                if self.failure is None:
                    self.failure = error
            self.cancel.set()
            raise

    def take(self, uid):
        future = self.futures.pop(uid, None)
        if future is None:
            return None
        while True:
            self.heartbeat()
            try:
                return future.result(timeout=.25)
            except TimeoutError:
                continue
            except Exception:
                raise self.failure or BosonError("Boson batch stopped; completed audio is saved.")

    def close(self):
        self.cancel.set()
        self.pool.shutdown(wait=True, cancel_futures=True)
