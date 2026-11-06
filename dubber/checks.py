"""Automatic warnings for the review table. They point the reviewer at likely errors; they never change text."""
import json
import pathlib
import re
from .languages import LANGUAGES

GLOSSARY_FILE = pathlib.Path(__file__).with_name("glossary.json")

# Negation / prohibition particles. «ما» is only counted when it isn't a question («ما معنى…», «ما هو…»).
AR_NEG = re.compile(r"(?:^|\s)(?:لا|فلا|ولا|لم|ولم|لن|ولن|ليس|ليست|إياك|فإياك|وإياك|ما(?!\s+(?:معنى|هو|هي|هذا|هذه|الذي|التي|ذا)))(?=\s|$|[،,.؟?!])")
EN_NEG = re.compile(r"\b(?:not|no|never|don't|doesn't|didn't|won't|cannot|can't|nor|none|nothing|beware|neither|impossible|isn't|aren't|wasn't|pas|jamais|rien|aucun|aucune|ni|sans|non|gardez-vous|gare)\b", re.I)
NEGATIONS = {
    "ar": AR_NEG, "en": EN_NEG, "fr": EN_NEG,
    "es": re.compile(r"\b(?:no|nunca|jamás|ni|ningún|ninguno|ninguna|nadie|nada|sin|evita|eviten)\b", re.I),
    "pt": re.compile(r"\b(?:não|nunca|jamais|nem|nenhum|nenhuma|ninguém|nada|sem|evite|evitem)\b", re.I),
    "ur": re.compile(r"(?:^|\s)(?:نہیں|نہ|مت|ہرگز)(?=\s|$|[،,.؟?!۔])"),
    "de": re.compile(r"\b(?:nicht|nie|niemals|kein|keine|keinen|keinem|keiner|keines|nichts|niemand|weder|ohne|hüte|hütet)\b", re.I),
    "bs": re.compile(r"\b(?:ne|nije|nisu|nisam|nema|nemoj|nemojte|nikad|nikada|niko|nitko|ništa|nijedan|nijedna|"
                     r"nikakav|nikakva|ni|bez|čuvaj|čuvajte)\b", re.I),
    # 不 / 没 except where they make "but", "not only", "regardless", "constantly"
    "zh": re.compile(r"(?:不(?!过|仅|但|论|管|断|久|少|同|如)|没有|没|别|勿|莫|切勿|绝不|未)"),
}
WARNINGS = {
    "en": r"beware of|never|do not|don't|avoid|careful not|must not|gardez-vous|jamais|ne pas|évitez|prenez garde",
    "fr": r"gardez-vous|jamais|ne pas|évitez|prenez garde",
    "es": r"cuidado|evita|no\b|nunca|jamás",
    "pt": r"cuidado|evit|não|nunca|jamais",
    "ur": r"خبردار|بچ|احتیاط|نہیں|نہ|مت|ہرگز",
    "de": r"hüte|hütet|vermeide|niemals|nicht|nie|vorsicht",
    "zh": r"切勿|千万不要|不要|别|小心|谨防|绝不",
    "bs": r"čuvaj|pazi|nemoj|nikad|nikada|izbjegava|ne smi",
    "ar": r"إياك|إياكم|لا|احذر|تجنب",
}
CHARS_PER_SECOND = 17   # comfortable English speech rate for TTS, before speed-up
RATE = {"zh": 6.5}      # characters per second where a character is a syllable (Chinese)
TAG_RE = re.compile(r"\[[^\]]{1,24}\]\s*")     # delivery tags from the translator: [sad], [sigh], [laugh] …


# Dhikr kept in Arabic: the translator writes {{<the Arabic as said>|<its English meaning>}} in the English. The dub
# plays the speaker's own Arabic there; subtitles show the meaning.
DHIKR_RE = re.compile(r"\{\{([^{}|]+)\|([^{}]*)\}\}")


def spoken(en):
    """The English without delivery tags, kept-Arabic dhikr shown as its meaning: what subtitles show."""
    en = DHIKR_RE.sub(lambda m: m.group(2).strip(), en or "")
    return re.sub(r"\s{2,}", " ", TAG_RE.sub("", en)).strip()


# Narration the translator sometimes puts inside the braces with the formula ("من قال في يوم مائة مرة: لا إله إلا
# الله…"): a short lead-in ending in a colon, with a saying verb or a count in it. Job tiktok_com_20261029-232347.
NARRATION_RE = re.compile(r"(?:^|\s)[وف]?(?:قال|قالت|قالوا|يقول|تقول|يقولون|نقول|مرة|مرات|مئة|مائة)(?=\s|$|[:،,])")


def split_lead_in(ar, meaning):
    """(lead_ar, lead_en, ar, meaning): narration before a colon taken out of a dhikr mark, when both the Arabic and
    its meaning have the colon; otherwise lead_* are empty and the mark is as it was."""
    a, m = re.split(r"[:：]", ar, 1), re.split(r":", meaning, 1)
    if len(a) == 2 and len(m) == 2 and a[1].strip() and m[1].strip() and len(a[0].split()) <= 10 \
            and NARRATION_RE.search(re.sub(r"[ً-ْٰـ]", "", a[0])):
        return a[0].strip(), m[0].strip() + ": ", a[1].strip(), m[1].strip()
    return "", "", ar, meaning


def dhikr_parts(en):
    """[(kind, text, meaning)]: kind "en" for English to voice, "ar" for Arabic dhikr to play from the original."""
    parts, pos = [], 0
    for m in DHIKR_RE.finditer(en or ""):
        if m.start() > pos:
            parts.append(("en", en[pos:m.start()], ""))
        _, lead_en, ar, meaning = split_lead_in(m.group(1).strip(), m.group(2).strip())
        if lead_en:                                     # "Whoever says one hundred times in a day: " is voiced
            parts.append(("en", " " + lead_en, ""))
        parts.append(("ar", ar, meaning))
        pos = m.end()
    if pos < len(en or ""):
        parts.append(("en", en[pos:], ""))
    return parts


def load_glossary(text=None):
    data = json.loads(text) if text else json.loads(GLOSSARY_FILE.read_text(encoding="utf-8"))
    return data.get("terms", data) if isinstance(data, dict) else data


def check_line(u, glossary, low_conf_threshold=0.5, source_language=None, target_language=None):
    warn = []
    source = source_language or u.get("source_language") or "ar"
    target = target_language or u.get("target_language") or "en"
    source_name = LANGUAGES.get(source, {}).get("name", source)
    target_name = LANGUAGES.get(target, {}).get("name", target)
    # match on the bare letters: tashkeel (diacritics) must not hide a negation or a glossary term
    ar, en = re.sub(r"[ً-ْٰـ]", "", u.get("ar", "")), u.get("en", "")
    if not en.strip():
        return [f"no {target_name}"]
    source_neg, target_neg = NEGATIONS.get(source), NEGATIONS.get(target)
    na = len(source_neg.findall(ar)) if source_neg else 0
    ne = len(target_neg.findall(en)) if target_neg else 0
    if source_neg and target_neg and na and not ne:
        warn.append(f"NEGATION LOST: {source_name} has {na} negation(s), {target_name} has none")
    elif source_neg and target_neg and na > ne:
        warn.append(f"negation count: {source_name} {na}, {target_name} {ne}")
    elif source_neg and target_neg and ne and not na:
        warn.append(f"{target_name} has a negation but the {source_name} shows none: check the {source_name}"
                    + (" (Whisper may have misheard «لا»)" if source == "ar" else " transcript"))
    # «إياك أن تفعل» is a warning AGAINST doing it. "beware that you demand…" reads as an instruction to do it.
    if source == "ar" and re.search(r"إياك|إياكم", ar) and (target not in WARNINGS or not re.search(WARNINGS[target], en, re.I)):
        warn.append(f"«إياك أن…» means 'beware of / never …'; the {target_name} may read as an instruction to do it")
    for t in glossary if target == "en" else []:
        if t["ar"] in ar and not any(e.lower() in en.lower() for e in t["en"]):
            warn.append(f"term «{t['ar']}» should be: {' / '.join(t['en'])}")
    dur = max(0.5, u["end"] - u["start"])
    if len(en) / dur > RATE.get(target, CHARS_PER_SECOND) * 1.3:
        warn.append(f"{target_name} long for {dur:.1f}s ({len(en)} chars), will be sped up or run late")
    for sug in u.get("ar_suggest") or []:
        if sug["heard"] in ar:
            warn.append(f"Possible mishearing (listen): «{sug['heard']}» → «{sug['likely']}»?")
    for d in u.get("asr_diff") or []:
        warn.append(f"Whisper passes differ: {d} (listen)")
    from .crosscheck import translation_disagreements
    if not u.get("en_auto"):
        if target in ("en", "fr"):
            warn += translation_disagreements(en, u.get("en_alt", ""))
        elif u.get("en_alt") and target_neg:
            second = len(target_neg.findall(u["en_alt"]))
            if (ne == 0) != (second == 0) or abs(ne - second) >= 2:
                warn.append(f"second model has {second} negation(s), main has {ne}")
    low = u.get("low_conf") or []
    if low:
        warn.append("Whisper unsure: " + " ".join(low))
    return warn


def check_all(units, glossary, source_language=None, target_language=None):
    for u in units:
        u["warnings"] = check_line(u, glossary, source_language=source_language, target_language=target_language)
    return units
