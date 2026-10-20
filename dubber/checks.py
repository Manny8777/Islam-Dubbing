"""Automatic warnings for the review table. They point the reviewer at likely errors; they never change text."""
import json
import pathlib
import re

GLOSSARY_FILE = pathlib.Path(__file__).with_name("glossary.json")

# Negation / prohibition particles. «ما» is only counted when it isn't a question («ما معنى…», «ما هو…»).
AR_NEG = re.compile(r"(?:^|\s)(?:لا|فلا|ولا|لم|ولم|لن|ولن|ليس|ليست|إياك|فإياك|وإياك|ما(?!\s+(?:معنى|هو|هي|هذا|هذه|الذي|التي|ذا)))(?=\s|$|[،,.؟?!])")
EN_NEG = re.compile(r"\b(?:not|no|never|don't|doesn't|didn't|won't|cannot|can't|nor|none|nothing|beware|neither|impossible|isn't|aren't|wasn't)\b", re.I)
CHARS_PER_SECOND = 17   # comfortable English speech rate for TTS, before speed-up
TAG_RE = re.compile(r"\[[^\]]{1,24}\]\s*")     # delivery tags from the translator: [sad], [sigh], [laugh] …


# Dhikr kept in Arabic: the translator writes {{<the Arabic as said>|<its English meaning>}} in the English. The dub
# plays the speaker's own Arabic there; subtitles show the meaning.
DHIKR_RE = re.compile(r"\{\{([^{}|]+)\|([^{}]*)\}\}")


def spoken(en):
    """The English without delivery tags, kept-Arabic dhikr shown as its meaning: what subtitles show."""
    en = DHIKR_RE.sub(lambda m: m.group(2).strip(), en or "")
    return re.sub(r"\s{2,}", " ", TAG_RE.sub("", en)).strip()


def dhikr_parts(en):
    """[(kind, text, meaning)]: kind "en" for English to voice, "ar" for Arabic dhikr to play from the original."""
    parts, pos = [], 0
    for m in DHIKR_RE.finditer(en or ""):
        if m.start() > pos:
            parts.append(("en", en[pos:m.start()], ""))
        parts.append(("ar", m.group(1).strip(), m.group(2).strip()))
        pos = m.end()
    if pos < len(en or ""):
        parts.append(("en", en[pos:], ""))
    return parts


def load_glossary(text=None):
    data = json.loads(text) if text else json.loads(GLOSSARY_FILE.read_text(encoding="utf-8"))
    return data.get("terms", data) if isinstance(data, dict) else data


def check_line(u, glossary, low_conf_threshold=0.5):
    warn = []
    # match on the bare letters: tashkeel (diacritics) must not hide a negation or a glossary term
    ar, en = re.sub(r"[ً-ْٰـ]", "", u.get("ar", "")), u.get("en", "")
    if not en.strip():
        return ["no English"]
    na, ne = len(AR_NEG.findall(ar)), len(EN_NEG.findall(en))
    if na and not ne:
        warn.append(f"NEGATION LOST: Arabic has {na} negation(s), English has none")
    elif na > ne:
        warn.append(f"negation count: Arabic {na}, English {ne}")
    elif ne and not na:
        warn.append("English has a negation but the Arabic shows none: check the Arabic (Whisper may have misheard «لا»)")
    # «إياك أن تفعل» is a warning AGAINST doing it. "beware that you demand…" reads as an instruction to do it.
    if re.search(r"إياك|إياكم", ar) and not re.search(r"beware of|never|do not|don't|avoid|careful not|must not", en, re.I):
        warn.append("«إياك أن…» means 'beware of / never …'; the English may read as an instruction to do it")
    for t in glossary:
        if t["ar"] in ar and not any(e.lower() in en.lower() for e in t["en"]):
            warn.append(f"term «{t['ar']}» should be: {' / '.join(t['en'])}")
    dur = max(0.5, u["end"] - u["start"])
    if len(en) / dur > CHARS_PER_SECOND * 1.3:
        warn.append(f"English long for {dur:.1f}s ({len(en)} chars), will be sped up or run late")
    for sug in u.get("ar_suggest") or []:
        if sug["heard"] in ar:
            warn.append(f"Possible mishearing (listen): «{sug['heard']}» → «{sug['likely']}»?")
    for d in u.get("asr_diff") or []:
        warn.append(f"Whisper passes differ: {d} (listen)")
    from .crosscheck import translation_disagreements
    if not u.get("en_auto"):          # already judged by the model: its pick is shown on the line instead
        warn += translation_disagreements(en, u.get("en_alt", ""))
    low = u.get("low_conf") or []
    if low:
        warn.append("Whisper unsure: " + " ".join(low))
    return warn


def check_all(units, glossary):
    for u in units:
        u["warnings"] = check_line(u, glossary)
    return units
