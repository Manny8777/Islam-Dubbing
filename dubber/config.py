"""All user-adjustable settings, with defaults. Saved to settings.json in the project folder."""
import json
import os
import pathlib
from dataclasses import asdict, dataclass, field

ROOT = pathlib.Path(__file__).resolve().parent.parent
SETTINGS_FILE = ROOT / "settings.json"
WORKSPACE = ROOT / "workspace"
ENGINES = ROOT / "engines"          # setup/install.py puts every engine here, each with its own environment


def _engine(*parts):
    return (ENGINES.joinpath(*parts)).as_posix()


def _venv_python(name):
    return _engine(name, ".venv", *(("Scripts", "python.exe") if os.name == "nt" else ("bin", "python")))


VOICE_ENGINES = ("higgs", "boson", "indextts", "chatterbox", "omnivoice", "fish")   # Breeze removed: old dubs move to Higgs


def normalize_voices(voices):
    """SILMA and Kokoro no longer voice dubs: older settings and runs move to IndexTTS. A Kokoro stock voice
    stays as the voice IndexTTS copies; a SILMA clone becomes an IndexTTS clone of the speaker."""
    out = {}
    for sp, v in (voices or {}).items():
        v = dict(v or {})
        if v.get("engine") == "breeze":
            v["engine"] = "higgs"
        if v.get("engine") not in VOICE_ENGINES:
            if v.get("engine") == "silma":
                v["voice"] = "clone"
            v["engine"] = "indextts"
            v.setdefault("emotion", 0.7)
        if not v.get("voice"):
            v["voice"] = "bm_lewis"
        v.setdefault("accent", 0.2)        # Chatterbox: a light touch of the sample's accent (0 = neutral English)
        out[sp] = v
    # One voice setting for every speaker the detection finds (S1, S2, S3…): each is still cloned from their own
    # voice, with the same engine and choices. Older settings with a row per speaker keep S1's.
    return {"S1": out.get("S1") or next(iter(out.values()))} if out else out


@dataclass
class Settings:
    # Services
    speech_url: str = "http://127.0.0.1:49170"      # speech worker: /asr, /tts, /unload
    llm_url: str = "http://127.0.0.1:49180/v1"      # the app's own llama-swap (engines/llama-swap); any OpenAI-compatible endpoint works
    llm_api_key: str = ""
    google_api_key: str = ""                        # Gemini via Google; "" = GEMINI_API_KEY / GOOGLE_API_KEY env variable
    anthropic_api_key: str = ""                     # Claude via Anthropic; "" = ANTHROPIC_API_KEY env variable
    boson_api_key: str = ""                         # hosted Higgs 3; "" = BOSON_API_KEY environment variable
    fish_api_key: str = ""                          # Fish Audio (paid voices); "" = FISH_API_KEY env / fish_audio= in .env
    fish_model: str = "drama-3"                     # Fish Audio voice model: drama-3 (directed) or s2.1-pro
    free_vram_between_stages: bool = False      # off: the recogniser and Higgs stay loaded; a local LLM still frees the GPU first
    speech_python: str = ""                         # Python to run the bundled speech engine with ("" = its own .venv)
    speech_cache: str = ""                          # folder with whisper/ and hf/ model caches ("" = engine's own)
    chatterbox_python: str = _venv_python("chatterbox")   # voice fingerprints / voice-match check (MIT)
    breeze_dir: str = _engine("breeze")             # optional: Breeze TTS 2: code/, breeze-tts-2/ weights and its .venv
    indextts_dir: str = _engine("index-tts")        # optional: IndexTTS-2.5 checkout with checkpoints/ and its uv .venv
    audiocpp_dir: str = _engine("audiocpp")         # audio.cpp release (bin/audiocpp_server.exe) + models/
    higgs_model: str = "models/Higgs-Audio-v3-TTS-4B-GGUF/higgs-audio-v3-tts-4b-q8_0.gguf"   # inside audiocpp_dir
    # OmniVoice (k2-fsa, CC-BY-NC weights): runs in VoiceStudio's environment with the snapshot it downloaded
    omnivoice_python: str = _venv_python("omnivoice")     # optional
    omnivoice_model: str = _engine("omnivoice", "model")

    # Transcription
    source_language: str = "ar"
    clean_audio: bool = False                       # turn background music / noise down before Whisper and cloning
    clean_background_db: float = -18.0              # how far down (-60 = remove fully; gentler keeps fewer artefacts)
    cleaner_python: str = _venv_python("cleaner")   # Python with Demucs installed
    # Same CPU separator/model as deendub.com. Demucs remains optional for source/reference voice cleaning.
    mdx_python: str = _venv_python("mdx")
    mdx_model_dir: str = _engine("mdx", "models")
    whisper_model: str = "cohere:CohereLabs/cohere-transcribe-arabic-07-2026" # speech recogniser: a Whisper size, or cohere:/nemo:/seamless:<repo>
    beam_size: int = 10
    vad_filter: bool = True
    initial_prompt: str = ""
    max_line_seconds: float = 10.0                  # longest line before we split
    pause_ms: int = 300                             # a silence this long counts as a pause (marked "." in the Arabic)
    tone_from_audio: bool = False                   # MOSS-Audio hears each line's delivery; Breeze is directed by it
    moss_dir: str = _engine("moss-audio")           # optional: MOSS-Audio: code/, MOSS-Audio-4B-Instruct/ and its .venv
    smart_blocks: bool = True                       # the proofread step groups the pauses into sentence blocks
    min_pause_split: float = 0.6                    # a pause this long ends a line
    guess_speakers: bool = False                    # tell speakers apart by voice (S1 speaks most), text guess as fallback
    speaker_detector: str = "nemotron"              # "nemotron" (NVIDIA Nemotron 3 Diarization) or "voice" (fingerprint windows)
    auto_fix: bool = True                           # the model settles disagreements itself (Arabic and English)
    keep_dhikr: bool = False                        # translate step: dhikr / tasbeeh stay in the speaker's own Arabic voice
    keep_honorifics: bool = True                    # ... and so do honorifics (تعالى, صلى الله عليه وسلم, رضي الله عنه…)
    tashkeel: bool = True                           # proofread step: add diacritics (tashkeel) to the Arabic
    proofread_arabic: bool = True                   # proofread step: correct words that were clearly misheard
    proof_model: str = "subscription:gemini/gemini-4-hydrogen-medium"        # proofread step's model; "" = the translation model
    proof_batch: int = 5                            # lines per proofreading request (small models skip lines on long lists)
    proof_prompt: str = ""                          # proofread prompt; "" = the built-in one (pipeline.PROOF_PROMPT)
    asr_second_pass: bool = True                   # Cohere: compare Whisper large-v3 in proofreading; Whisper: strict repeat pass

    # Translation
    llm_model: str = "subscription:gemini/gemini-4-hydrogen-medium"            # the Setup page recommends one for your GPU
    temperature: object = None                      # not sent: each model keeps its own default (no setting)
    translation_prompt: str = ""                    # the translation prompt; "" = the built-in one (pipeline.PROMPT)
    lines_per_request: int = 30
    second_model: str = ""                          # 2nd-opinion translation model, "" = off; flags lines that differ
    style_notes: str = ""                           # extra instructions for the translation model

    # Voices: speaker label -> voice. engine "higgs" (Higgs Audio 3, the default), "indextts" (follows the
    # original's delivery), "chatterbox" or "breeze"; voice is a stock voice to copy (clear English) or "clone"
    # (the speaker's own voice from the video). One entry ("S1") serves every detected speaker (normalize_voices).
    voices: dict = field(default_factory=lambda: {
        "S1": {"engine": "higgs", "voice": "clone", "speed": 1.0, "emotion": 0.7, "accent": 0.2, "follow_line": True},
    })
    tts_max_tries: int = 6
    silma_steps: int = 32                           # clone quality: sampling steps (16 = fast, 32 = clean, 64 = cleanest)
    silma_cfg: float = 2.0                          # clone: how tightly speech follows the text (1.5–3)
    silma_split: bool = True                        # clone: voice long lines sentence by sentence (less stutter)
    clean_reference: bool = False                   # clone: denoise the speaker sample first (can blur words; test per video)
    tts_min_match: float = 0.9
    check_takes: bool = False                        # check each take (language, words, whine, voice match); off = first take is kept
    video_flex: bool = False                         # HeyGen-style: the video slows / tightens around natural-paced English
    max_video_stretch: float = 1.15                  # a segment may play up to this much slower
    video_shrink: bool = False                      # legacy saved runs; the video is never sped up (build_flex_track)
    max_video_shrink: float = 1.5                   # ... up to this much faster
    squeeze_pauses: bool = False                    # cut pauses inside each voiced line to the Arabic's longest
    fast_retake: bool = True                        # voice an overrunning line again, faster (up to max_natural_speed)
    max_natural_speed: float = 1.35                 # an overrunning line is voiced again up to this much faster
    max_speedup: float = 1.5                        # last resort: a line still too long after rewording plays this much faster
    comfortable_speed: float = 1.1                  # fit_lengths rewords any line that would need more than this speed-up,
                                                    # so the English keeps a natural pace into kept Arabic (job
                                                    # youtube_com_20261105-223406: 20 of 24 lines at 1.35-1.5x sat next to
                                                    # a verse, the English rushed and then the Arabic came at its own pace)
    fit_lengths: bool = True                        # video_flex off: rewrite lines too long / too short for the speaker's time, re-voice
    follow_pauses: bool = True                      # the English pauses where the speaker pauses (silence only)
    stop_at: str = ""                               # where Redo everything stops for review: "transcript" (before the
                                                    # translation model), "translation" (before voicing) or "" (run through)
    auto_dub: bool = False                          # True: new videos start dubbing at once; False: wait for Start all
    fit_to_video: bool = True                       # shorten English that overflows its slot so the dub keeps the original length

    # Output
    burn_subtitles: bool = True
    subtitle_languages: str = "en"                  # both | en | ar | none
    subtitle_style: str = "deendub"                 # youtube (each line at the bottom, render.write_subs) | deendub (as on deendub.com, dubber/deendub_style.py) | classic
    deendub_logo: bool = False                       # deendub.com logo bottom-right, as on the site
    settle_flags: bool = True                        # flagged lines go back to the translation model to be fixed or
                                                     # confirmed (dubber/settle.py), instead of waiting for a person
    verse_captions: bool = False                     # Quran kept in the original audio gets its verses as its caption,
                                                     # in the dub language's translation (quran.VERSE_TEXTS, Tanzil)
    caption_highlight: bool = True                   # deendub captions: the word being spoken in orange (word times
                                                     # from Whisper on the finished dub track, render.dub_words)
    ar_voice_engine: str = "chatterbox"              # legacy saved runs; shared voices now choose every target's engine
    bed_nasheed: str = ""                          # a background nasheed (assets/nasheeds) looped under the dub; "" = none
    bed_db: float = -22.0                           # its level, in dB below the dubbed voice
    end_card: bool = False                          # the deendub end card (assets/endcard) after the dub
    pop_filter: bool = False                        # tame plosive thumps ("p", "b") in the dubbed voice (pipeline.depop)
    enhance_voice: bool = False                     # clean the dubbed voice: echo, hiss, clicks (Resemble Enhance, pipeline.enhance_takes)
    enhancer_python: str = _venv_python("enhance")  # Python with resemble-enhance installed
    fill_gaps: bool = False                          # where nobody is dubbed, the original audio plays (athan, nasheed…)
    fr_voice_engine: str = "higgs"                 # legacy saved runs; ignored by shared project presets
    es_voice_engine: str = "higgs"                 # legacy saved runs; ignored by shared project presets
    ur_voice_engine: str = "higgs"                 # legacy saved runs; Urdu still requires Higgs in shared voices
    pt_voice_engine: str = "higgs"                 # legacy saved runs; ignored by shared project presets
    caption_scale: float = 0.7                      # burned caption size: 1.0 = deendub.com's (5.8% of the width)
    cover_caption_box: bool = False                 # opt in to painting over captions already burned into the source
    # default subtitle area as fractions of the frame [x, y, w, h] (fits any video size); set from job 121118
    caption_frac: list = field(default_factory=lambda: [0.0033, 0.8593, 0.9918, 0.1389])
    box_x: int = 34
    box_y: int = 662
    box_w: int = 512
    box_h: int = 274
    en_font_size: int = 29
    ar_font_size: int = 31
    subtitle_chunk_chars: int = 85
    original_audio_db: float = -60.0                # the original track under the dub; -60 = left out (dub + background only)
    keep_background: bool = False                    # put the separated music / room sound back at full level under the dub
    timeline_lanes: bool = True                     # legacy setting; timeline previews never trigger background separation
    background_db: float = -2.0                      # its level: 0 = as in the original
    room_echo: bool = False                          # give the dub the original's room echo, and the room sound under
                                                     # it (dubber/room.py; needs the MDX background)
    video_crf: int = 20

    @classmethod
    def load(cls):
        s = cls()
        if SETTINGS_FILE.exists():
            data = json.loads(SETTINGS_FILE.read_text(encoding="utf-8"))
            for k, v in data.items():
                if hasattr(s, k):
                    setattr(s, k, v)
        s.voices = normalize_voices(s.voices)
        s.temperature = None      # every model at its own default: the setting was removed (owner, 2026-11-03)
        s.tone_from_audio = False  # only Breeze used it, and Breeze is gone
        return s

    def save(self):
        SETTINGS_FILE.write_text(json.dumps(asdict(self), ensure_ascii=False, indent=1), encoding="utf-8")

    def to_dict(self):
        return asdict(self)


# Settings fields bound to UI components, in this order (see settings_from / SV).
UI_FIELDS = ["speech_url", "llm_url", "llm_api_key", "free_vram_between_stages", "beam_size", "vad_filter",
             "initial_prompt", "max_line_seconds", "min_pause_split", "asr_second_pass", "guess_speakers", "proofread_arabic", "llm_model", "second_model",
             "temperature", "style_notes", "voices", "tts_max_tries", "max_speedup", "burn_subtitles",
             "subtitle_languages", "cover_caption_box", "box_x", "box_y", "box_w", "box_h", "en_font_size",
             "ar_font_size", "original_audio_db"]
