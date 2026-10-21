"""Shared language metadata; intentionally no model, GPU, network or filesystem imports.

Voice choices describe the adapters installed in this studio, not every model's
theoretical capabilities. Higgs TTS 3 supports Urdu; Chatterbox does not.
"""

LANGUAGES = {
    "ar": {"name": "Arabic", "native_name": "العربية", "rtl": True, "iso3": "ara", "locale": "ar",
           "voice_engines": ["higgs", "chatterbox"], "default_engine": "chatterbox"},
    "en": {"name": "English", "native_name": "English", "rtl": False, "iso3": "eng", "locale": "en",
           "voice_engines": ["higgs", "indextts", "chatterbox", "breeze"], "default_engine": "higgs"},
    "fr": {"name": "French", "native_name": "Français", "rtl": False, "iso3": "fra", "locale": "fr",
           "voice_engines": ["higgs", "chatterbox"], "default_engine": "higgs"},
    "es": {"name": "Spanish", "native_name": "Español", "rtl": False, "iso3": "spa", "locale": "es",
           "voice_engines": ["higgs", "chatterbox"], "default_engine": "higgs"},
    "ur": {"name": "Urdu", "native_name": "اردو", "rtl": True, "iso3": "urd", "locale": "ur",
           "voice_engines": ["higgs"], "default_engine": "higgs"},
    "pt": {"name": "Portuguese", "native_name": "Português", "rtl": False, "iso3": "por", "locale": "pt-BR",
           "voice_engines": ["higgs", "chatterbox"], "default_engine": "higgs"},
}

DIRECTIONS = {f"ar-{code}": ("Arabic", LANGUAGES[code]["name"]) for code in ("en", "fr", "es", "ur", "pt")}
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
