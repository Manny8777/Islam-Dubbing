"""Shared language metadata; intentionally no model, GPU, network or filesystem imports.

Voice choices describe the adapters installed in this studio, not every model's
theoretical capabilities. Higgs TTS 3 supports Urdu; Chatterbox does not.
"""

LANGUAGES = {
    "ar": {"name": "Arabic", "native_name": "العربية", "rtl": True, "iso3": "ara", "locale": "ar",
           "voice_engines": ["higgs", "chatterbox", "omnivoice"], "default_engine": "chatterbox"},
    "en": {"name": "English", "native_name": "English", "rtl": False, "iso3": "eng", "locale": "en",
           "voice_engines": ["higgs", "indextts", "chatterbox", "omnivoice", "fish"], "default_engine": "higgs"},
    "fr": {"name": "French", "native_name": "Français", "rtl": False, "iso3": "fra", "locale": "fr",
           "voice_engines": ["higgs", "chatterbox", "omnivoice"], "default_engine": "higgs"},
    "es": {"name": "Spanish", "native_name": "Español", "rtl": False, "iso3": "spa", "locale": "es",
           "voice_engines": ["higgs", "chatterbox", "omnivoice"], "default_engine": "higgs"},
    "ur": {"name": "Urdu", "native_name": "اردو", "rtl": True, "iso3": "urd", "locale": "ur",
           "voice_engines": ["higgs", "omnivoice"], "default_engine": "higgs"},
    "pt": {"name": "Portuguese", "native_name": "Português", "rtl": False, "iso3": "por", "locale": "pt-BR",
           "voice_engines": ["higgs", "chatterbox", "omnivoice"], "default_engine": "higgs"},
    "de": {"name": "German", "native_name": "Deutsch", "rtl": False, "iso3": "deu", "locale": "de",
           "voice_engines": ["higgs", "chatterbox", "omnivoice"], "default_engine": "higgs"},
    "zh": {"name": "Chinese", "native_name": "中文", "rtl": False, "iso3": "zho", "locale": "zh-CN",
           "voice_engines": ["higgs", "chatterbox", "omnivoice"], "default_engine": "higgs"},
    # Chatterbox Multilingual has no Bosnian
    "bs": {"name": "Bosnian", "native_name": "Bosanski", "rtl": False, "iso3": "bos", "locale": "bs",
           "voice_engines": ["higgs", "omnivoice"], "default_engine": "higgs"},
}

# Higgs 3's published language list covers these targets.
for code, name, native, iso3, locale, rtl in (
    ("bn", "Bangla", "বাংলা", "ben", "bn-BD", False),
    ("hi", "Hindi", "हिन्दी", "hin", "hi-IN", False),
    ("id", "Indonesian", "Bahasa Indonesia", "ind", "id-ID", False),
    ("it", "Italian", "Italiano", "ita", "it-IT", False),
    ("ja", "Japanese", "日本語", "jpn", "ja-JP", False),
    ("ko", "Korean", "한국어", "kor", "ko-KR", False),
    ("ms", "Malay", "Bahasa Melayu", "msa", "ms-MY", False),
    ("no", "Norwegian", "Norsk", "nor", "nb-NO", False),
    ("fa", "Persian", "فارسی", "fas", "fa-IR", True),
    ("ru", "Russian", "Русский", "rus", "ru-RU", False),
    ("sw", "Swahili", "Kiswahili", "swa", "sw-TZ", False),
    ("th", "Thai", "ไทย", "tha", "th-TH", False),
    ("tr", "Turkish", "Türkçe", "tur", "tr-TR", False),
):
    LANGUAGES[code] = {"name": name, "native_name": native, "rtl": rtl, "iso3": iso3, "locale": locale,
                       "voice_engines": ["higgs", "omnivoice"], "default_engine": "higgs"}

# Boson's hosted Higgs 3 uses the same language coverage as local Higgs.
for info in LANGUAGES.values():
    if "higgs" in info["voice_engines"]:
        info["voice_engines"].insert(1, "boson")

DIRECTIONS = {f"ar-{code}": ("Arabic", info["name"]) for code, info in LANGUAGES.items() if code != "ar"}
DIRECTIONS["en-ar"] = ("English", "Arabic")


def direction_codes(value):
    if value not in DIRECTIONS:
        raise ValueError("Unknown dub direction")
    return tuple(value.split("-"))


def target_language(value):
    return direction_codes(value)[1]


def direction_info(value):
    source, target = direction_codes(value)
    return {"direction": value, "source": source, "target": target,
            "source_name": LANGUAGES[source]["name"], "target_name": LANGUAGES[target]["name"],
            "source_rtl": LANGUAGES[source]["rtl"], "target_rtl": LANGUAGES[target]["rtl"],
            "locale": LANGUAGES[target]["locale"],
            "voice_engines": list(LANGUAGES[target]["voice_engines"]),
            "default_engine": LANGUAGES[target]["default_engine"]}


def voice_engine(target, configured=None):
    language = LANGUAGES[target]
    engine = configured or language["default_engine"]
    if engine not in language["voice_engines"]:
        choices = " or ".join(language["voice_engines"])
        raise ValueError(f"{language['name']} dubbing requires {choices}; {engine} cannot voice this language here.")
    return engine


def shared_voice_engines(directions):
    """Engines that can voice every selected target using the same preset."""
    selected = list(directions or [])
    if not selected:
        raise ValueError("Choose at least one dub language.")
    targets = [target_language(direction) for direction in selected]
    return [engine for engine in LANGUAGES[targets[0]]["voice_engines"]
            if all(engine in LANGUAGES[target]["voice_engines"] for target in targets)]


def validate_shared_voices(voices, directions):
    """Reject an incompatible shared engine before any language starts generating."""
    selected = list(directions or [])
    choices = shared_voice_engines(selected)
    if not voices:
        raise ValueError("Choose at least one speaker voice for this project.")
    for speaker, voice in voices.items():
        engine = (voice or {}).get("engine")
        for direction in selected:
            target = target_language(direction)
            if engine not in LANGUAGES[target]["voice_engines"]:
                supported = " or ".join(choices)
                raise ValueError(f"{speaker}: {LANGUAGES[target]['name']} cannot use {engine or 'an unset engine'} "
                                 f"here. Choose {supported} for the shared preset.")
    return choices
