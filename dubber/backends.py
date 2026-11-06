"""Thin clients for the local services: speech worker (ASR + TTS) and an OpenAI-compatible chat endpoint."""
import os
import pathlib
import time

import requests


class SpeechWorker:
    """faster-whisper ASR and SILMA / Kokoro TTS behind one HTTP API (see README, 'Services')."""

    def __init__(self, url):
        self.url = url.rstrip("/")

    def health(self):
        return requests.get(f"{self.url}/health", timeout=10).json()

    def transcribe(self, audio_path, language=None, beam_size=5, vad=True, word_timestamps=True, prompt="", model=""):
        data = {"beam_size": beam_size, "vad_filter": str(vad).lower(),
                "word_timestamps": str(word_timestamps).lower()}
        if model:
            data["model"] = model
        if language:
            data["language"] = language
        if prompt:
            data["initial_prompt"] = prompt
        with open(audio_path, "rb") as f:
            r = requests.post(f"{self.url}/asr", data=data, files={"file": f}, timeout=3600)
        r.raise_for_status()
        return r.json()

    def align(self, audio_path, windows, language="ar"):
        """Forced alignment (services/speech/aligner.py): for each window {"start", "end", "words"}, where each word
        is said: [start, end, score] or None per word."""
        import json
        with open(audio_path, "rb") as f:
            r = requests.post(f"{self.url}/align", data={"language": language, "windows": json.dumps(windows)},
                              files={"file": f}, timeout=3600)
        r.raise_for_status()
        return r.json()["words"]

    def vad(self, audio_path, min_silence_ms=300):
        """Speech regions [[start, end], …] found in the audio itself; the gaps between them are pauses."""
        with open(audio_path, "rb") as f:
            r = requests.post(f"{self.url}/vad", data={"min_silence_ms": min_silence_ms}, files={"file": f}, timeout=600)
        r.raise_for_status()
        return r.json()["regions"]

    def diarize(self, audio_path):
        """Who speaks when (Nemotron 3 Diarization): {"hop", "voices", "probs" [[activity per voice] per frame],
        "segments" [[start, end, voice]]}."""
        with open(audio_path, "rb") as f:
            r = requests.post(f"{self.url}/diarize", files={"file": f}, timeout=3600)
        r.raise_for_status()
        return r.json()

    def analyze(self, audio_path, model, language="ar", beam_size=5, vad=True, prompt=""):
        """Cohere transcript, Whisper word times and Nemotron activity from one shared audio upload."""
        data = {"model": model, "language": language, "beam_size": beam_size,
                "vad_filter": str(vad).lower(), "initial_prompt": prompt}
        with open(audio_path, "rb") as audio:
            response = requests.post(f"{self.url}/analyze", data=data, files={"file": audio}, timeout=3600)
        response.raise_for_status()
        return response.json()

    def language(self, audio_path):
        """(language code, probability, share of Arabic letters heard) from the engine's small CPU Whisper (/lang),
        or None on an older engine."""
        with open(audio_path, "rb") as f:
            r = requests.post(f"{self.url}/lang", files={"file": f}, timeout=120)
        if r.status_code == 404:
            return None
        r.raise_for_status()
        d = r.json()
        return d["language"], d["probability"], d.get("arabic_share")

    def heard_as(self, audio_path, language):
        """What the engine's small CPU Whisper hears, transcribed as `language` (e.g. "fr")."""
        with open(audio_path, "rb") as f:
            r = requests.post(f"{self.url}/lang", data={"language": language}, files={"file": f}, timeout=120)
        r.raise_for_status()
        return r.json().get("text") or ""

    def heard_words(self, audio_path, language):
        """[(start, end, word)] the engine's small CPU Whisper hears, transcribed as `language`."""
        with open(audio_path, "rb") as f:
            r = requests.post(f"{self.url}/lang", data={"language": language, "word_timestamps": "true"},
                              files={"file": f}, timeout=120)
        r.raise_for_status()
        return [tuple(w) for w in r.json().get("words") or []]

    def transcribe_text(self, audio_path, language="en"):
        with open(audio_path, "rb") as f:
            r = requests.post(f"{self.url}/asr", data={"language": language, "response_format": "text",
                                                       "word_timestamps": "false"}, files={"file": f}, timeout=600)
        r.raise_for_status()
        return r.text.strip()

    def tts(self, text, engine="kokoro", voice=None, speed=1.0, seed=None, ref_audio=None, ref_text=None, extra=None):
        data = {"text": text, "engine": engine, "speed": speed, **(extra or {})}
        if voice:
            data["voice"] = voice
        if seed is not None:
            data["seed"] = seed
        if ref_text:
            data["ref_text"] = ref_text
        files = {}
        if ref_audio:
            files["ref_audio"] = open(ref_audio, "rb")
        try:
            r = requests.post(f"{self.url}/tts", data=data, files=files or None, timeout=900)
        finally:
            for f in files.values():
                f.close()
        r.raise_for_status()
        return r.content

    def unload(self):
        try:
            requests.post(f"{self.url}/unload", timeout=30)
        except requests.RequestException:
            pass


GOOGLE_URL = "https://generativelanguage.googleapis.com/v1beta/openai"
_GOOGLE_SKIP = ("embedding", "tts", "image", "audio", "live", "veo", "imagen", "aqa", "robotics", "computer-use",
                "banana", "omni", "transcribe", "customtools", "argon", "nano")
_google_cache = {}  # key -> (time, [model ids]); the health badge polls models() often
CLAUDE_MODELS = ["claude-sonnet-5-5", "claude-opus-5-5", "claude-haiku-5-5"]   # listed once an Anthropic key is set


class ChatLLM:
    """Any OpenAI-compatible /v1 endpoint: llama-swap, llama.cpp server, Ollama, LM Studio, vLLM.
    With a Google API key, "gemini-*" models go to Google's OpenAI-compatible endpoint instead."""

    def __init__(self, url, api_key="", google_key="", anthropic_key=""):
        self.url = url.rstrip("/")
        self.headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
        self.google_key = google_key or os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY") or ""
        self.anthropic_key = anthropic_key or os.environ.get("ANTHROPIC_API_KEY") or ""

    @classmethod
    def for_settings(cls, s):
        from . import engines         # the app's own llama-swap starts on first use (setup/install.py installs it)
        if not all(cls.is_cloud(m) for m in (s.llm_model, s.proof_model or s.llm_model)):
            engines.ensure_llm(s)
        return cls(s.llm_url, s.llm_api_key, s.google_api_key, s.anthropic_api_key)

    @staticmethod
    def is_cloud(model):
        return ChatLLM.is_google(model) or ChatLLM.is_claude(model) or (model or '').startswith('subscription:')

    @staticmethod
    def is_google(model):
        return (model or "").startswith("gemini")

    @staticmethod
    def is_claude(model):
        return (model or "").startswith("claude-")

    def _claude(self, model, system, user, max_tokens):
        """Claude through the official Anthropic SDK. No temperature: current Claude models reject it.
        Sonnet / Opus get server-side fallbacks: if a safety classifier declines, the request is re-run on a
        fallback model in the same call instead of failing."""
        import anthropic
        if not self.anthropic_key:
            raise RuntimeError(f"{model} needs an Anthropic API key (Settings → Services)")
        client = anthropic.Anthropic(api_key=self.anthropic_key, max_retries=4)
        extra = ({"betas": ["server-side-fallback-2026-07-01"], "fallbacks": "default"}
                 if model in ("claude-sonnet-5-5", "claude-opus-5-5") else {})
        try:
            msg = client.beta.messages.create(model=model, max_tokens=max(max_tokens, 16000), system=system,
                                              messages=[{"role": "user", "content": user}], **extra)
        except anthropic.AuthenticationError:
            raise RuntimeError("Claude: the Anthropic API key was rejected (Settings → Services)")
        except anthropic.APIStatusError as e:
            raise RuntimeError(f"{model}: HTTP {e.status_code} {str(e.message)[:300]}")
        except anthropic.APIConnectionError:
            raise RuntimeError(f"{model}: couldn't reach api.anthropic.com")
        if msg.stop_reason == "refusal":
            cat = getattr(msg.stop_details, "category", None) if msg.stop_details else None
            raise RuntimeError(f"{model} declined this request" + (f" ({cat})" if cat else ""))
        text = "".join(b.text for b in msg.content if b.type == "text")
        if not text:
            raise RuntimeError(f"{model} returned no text (stop reason: {msg.stop_reason})")
        return text

    def models(self):
        from . import subscriptions
        connected = subscriptions.catalog()
        try:
            r = requests.get(f"{self.url}/models", headers=self.headers, timeout=10)
            r.raise_for_status()
            local = [m["id"] for m in r.json().get("data", [])]
        except requests.RequestException:
            if not (self.google_key or self.anthropic_key or connected):
                raise
            local = []
        return local + self.google_models() + (CLAUDE_MODELS if self.anthropic_key else []) + list(connected)

    def google_models(self):
        if not self.google_key:
            return []
        hit = _google_cache.get(self.google_key)
        if hit and time.time() - hit[0] < 600:
            return hit[1]
        try:
            r = requests.get(f"{GOOGLE_URL}/models", headers={"Authorization": f"Bearer {self.google_key}"}, timeout=10)
            r.raise_for_status()
            ids = [m["id"].removeprefix("models/") for m in r.json().get("data", [])]
            ids = sorted((i for i in ids if i.startswith("gemini") and not any(w in i for w in _GOOGLE_SKIP)),
                         key=lambda i: (not i.endswith("-latest"), "pro" not in i, i))
        except requests.RequestException:
            ids = []
        _google_cache[self.google_key] = (time.time(), ids)
        return ids

    def chat(self, model, system, user, temperature=None, max_tokens=8000):
        if (model or '').startswith('subscription:'):
            from . import subscriptions
            return subscriptions.chat(model, system, user)
        if self.is_claude(model):
            return self._claude(model, system, user, max_tokens)
        messages = [{"role": "system", "content": system}, {"role": "user", "content": user}]
        if self.is_google(model):
            if not self.google_key:
                raise RuntimeError(f"{model} needs a Google API key (Settings → Services)")
            # Gemini counts its thinking against max_tokens, so leave it plenty of room. No temperature: Google
            # advises its own default for Gemini 3, and lowering it can make the model loop or reason worse.
            body = {"model": model, "max_tokens": max(max_tokens, 32000), "messages": messages}
            url, headers = GOOGLE_URL, {"Authorization": f"Bearer {self.google_key}"}
        else:
            body = {"model": model, "max_tokens": max_tokens,
                    "chat_template_kwargs": {"enable_thinking": False}, "messages": messages}
            if temperature not in (None, ""):      # unset: the model's own default temperature
                body["temperature"] = float(temperature)
            url, headers = self.url, self.headers
        for attempt in range(6):
            r = requests.post(f"{url}/chat/completions", json=body, headers=headers, timeout=3600)
            if r.status_code == 429 and "limit: 0" in r.text:  # a quota of zero never clears by waiting
                raise RuntimeError(f"{model}: your Google key has no quota for this model (free tier). "
                                   "Turn on billing for the key's project in AI Studio, or pick another model.")
            if r.status_code in (429, 500, 502, 503, 504) and attempt < 5:
                time.sleep(min(60, 5 * 2 ** attempt))  # cloud rate limits / overload: back off and retry
                continue
            if r.status_code >= 400:
                raise RuntimeError(f"{model}: HTTP {r.status_code} {r.text[:300]}")
            content = r.json()["choices"][0]["message"].get("content")
            if content is None:
                raise RuntimeError(f"{model} returned no text (blocked or out of tokens): {r.text[:300]}")
            return content

    def unload(self):
        """llama-swap exposes GET /unload at the server root; other servers simply ignore this."""
        root = self.url[:-3] if self.url.endswith("/v1") else self.url
        try:
            requests.get(f"{root}/unload", headers=self.headers, timeout=30)
        except requests.RequestException:
            pass


def save_bytes(path, data):
    p = pathlib.Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(data)
    return p
