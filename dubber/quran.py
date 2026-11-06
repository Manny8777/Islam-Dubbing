"""Quran recitation found in a transcript by matching it against the Quran text, with no AI and no cost.

The text is Tanzil's Simple Clean edition (dubber/quran-simple-clean.txt, verbatim with its copyright block:
Tanzil Project, https://tanzil.net, CC BY 3.0). Words are compared without tashkeel and with the letter shapes
recognisers mix up (أ إ آ ٱ -> ا, ى -> ي, ة -> ه) folded, as runs of three words in a row (shingles): a misheard
word breaks at most three shingles, so a recitation still matches with a recogniser's usual errors."""
import functools
import pathlib
import re

TEXT = pathlib.Path(__file__).with_name("quran-simple-clean.txt")
SHINGLE = 3
_MARKS = re.compile(r"[ؐ-ًؚ-ٰٟۖ-ۭـ]")     # tashkeel, Quranic marks, tatweel
_FOLD = str.maketrans({"أ": "ا", "إ": "ا", "آ": "ا", "ٱ": "ا", "ى": "ي", "ة": "ه", "ؤ": "و", "ئ": "ي"})


def key(word):
    """A word as compared: Arabic letters only, without marks, common letter variants folded."""
    return re.sub(r"[^ء-ي]", "", _MARKS.sub("", word or "").translate(_FOLD))


def keys(text):
    return [k for k in map(key, (text or "").split()) if k]


@functools.lru_cache(maxsize=1)
def _index():
    """{(w1, w2, w3): "sura:aya"} for every run of three words in the Quran (the first verse holding it). Each sura
    is one stream of words, so a run across the end of one verse and the start of the next matches too: a reciter
    goes straight on."""
    out, streams = {}, {}
    for line in TEXT.read_text(encoding="utf-8").splitlines():
        if line.startswith("#") or line.count("|") < 2:
            continue
        sura, aya, text = line.split("|", 2)
        streams.setdefault(sura, []).extend((w, f"{sura}:{aya}") for w in keys(text))
    for stream in streams.values():
        for i in range(len(stream) - SHINGLE + 1):
            out.setdefault(tuple(w for w, _ in stream[i:i + SHINGLE]), stream[i][1])
    return out


def covered(words):
    """For each word key: (in a run of words that is in the Quran, the verse it matched or None)."""
    idx, n = _index(), len(words)
    hit = [None] * n
    for i in range(n - SHINGLE + 1):
        ref = idx.get(tuple(words[i:i + SHINGLE]))
        if ref:
            for k in range(i, i + SHINGLE):
                hit[k] = hit[k] or ref
    return hit


SAHIH = pathlib.Path(__file__).with_name("quran-en-sahih.txt")     # Saheeh International, from Tanzil (en.sahih)
# The verses' text shown in each dub language's captions, all from Tanzil (tanzil.net/trans, files kept verbatim):
# (file, translation's name, the word for "Quran" in its reference). Arabic captions show the Quran's own text.
VERSE_TEXTS = {
    "en": ("quran-en-sahih.txt", "Saheeh International", "Quran"),
    "fr": ("quran-fr-hamidullah.txt", "Hamidullah", "Coran"),
    "es": ("quran-es-cortes.txt", "Cortés", "Corán"),
    "pt": ("quran-pt-elhayek.txt", "El-Hayek", "Alcorão"),
    "de": ("quran-de-bubenheim.txt", "Bubenheim & Elyas", "Koran"),
    "ur": ("quran-ur-jalandhry.txt", "Jalandhry", "قرآن"),
    "zh": ("quran-zh-jian.txt", "Ma Jian", "古兰经"),
    "bs": ("quran-bs-korkut.txt", "Korkut", "Kur'an"),
    "ar": ("quran-simple.txt", "the Quran's Arabic text (Tanzil Simple)", "القرآن"),
    "bn": ("quran-bn-bengali.txt", "Muhiuddin Khan", "কুরআন"),
    "hi": ("quran-hi-hindi.txt", "Suhel Farooq Khan and Saifur Rahman Nadwi", "क़ुरआन"),
    "id": ("quran-id-indonesian.txt", "Indonesian Ministry of Religious Affairs", "Al-Qur'an"),
    "it": ("quran-it-piccardo.txt", "Hamza Roberto Piccardo", "Corano"),
    "ja": ("quran-ja-japanese.txt", "Tanzil Japanese translation", "クルアーン"),
    "ko": ("quran-ko-korean.txt", "Tanzil Korean translation", "꾸란"),
    "ms": ("quran-ms-basmeih.txt", "Abdullah Muhammad Basmeih", "Al-Quran"),
    "no": ("quran-no-berg.txt", "Einar Berg", "Koranen"),
    "fa": ("quran-fa-fooladvand.txt", "Mohammad Mahdi Fooladvand", "قرآن"),
    "ru": ("quran-ru-kuliev.txt", "Elmir Kuliev", "Коран"),
    "sw": ("quran-sw-barwani.txt", "Ali Muhsin Al-Barwani", "Qur'ani"),
    "th": ("quran-th-thai.txt", "King Fahad Quran Complex", "อัลกุรอาน"),
    "tr": ("quran-tr-diyanet.txt", "Diyanet Isleri", "Kur'an"),
}


@functools.lru_cache(maxsize=None)
def _verse_texts(language):
    if language not in VERSE_TEXTS:
        return {}
    name = VERSE_TEXTS[language][0]
    out = {}
    for line in pathlib.Path(__file__).with_name(name).read_text(encoding="utf-8").splitlines():
        if line.startswith("#") or line.count("|") < 2:
            continue
        sura, aya, text = line.split("|", 2)
        out[(int(sura), int(aya))] = text.strip()
    return out


def verse_text(found, language="en"):
    """The verses' text in the dub language's translation (the Quran's own Arabic for an Arabic dub)."""
    sura, a, b = found
    return " ".join(_verse_texts(language).get((sura, n), "") for n in range(a, b + 1)).strip()


def label(found, language="en"):
    """"(Quran 63:11)", "(Coran 63:11)" ..."""
    return f"({VERSE_TEXTS.get(language, VERSE_TEXTS['en'])[2]} {reference(found)})"


@functools.lru_cache(maxsize=1)
def _streams():
    """{sura: [(word key, aya)]} and {shingle: [(sura, position)]}: every place each run of three words occurs."""
    streams, where = {}, {}
    for line in TEXT.read_text(encoding="utf-8").splitlines():
        if line.startswith("#") or line.count("|") < 2:
            continue
        sura, aya, text = line.split("|", 2)
        streams.setdefault(int(sura), []).extend((w, int(aya)) for w in keys(text))
    for sura, stream in streams.items():
        for i in range(len(stream) - SHINGLE + 1):
            where.setdefault(tuple(w for w, _ in stream[i:i + SHINGLE]), []).append((sura, i))
    return streams, where


def locate(text):
    """(sura, first aya, last aya) the recited words come from, or None. Every shingle votes for where the recitation
    would start in each sura; the most-voted place wins, so a phrase that opens several verses («ما لكم لا» opens
    37:25 and 71:13) is placed by the words after it. _index() keeps only the first verse holding the opening words,
    which labelled Nuh 71:13 as 37:25 (job youtube_com_20261020-171631)."""
    ws = keys(text)
    if len(ws) < SHINGLE:
        return None
    streams, where = _streams()
    votes = {}
    for i in range(len(ws) - SHINGLE + 1):
        for sura, pos in where.get(tuple(ws[i:i + SHINGLE]), ()):
            votes[(sura, pos - i)] = votes.get((sura, pos - i), 0) + 1
    if not votes:
        return None
    (sura, start), _n = max(votes.items(), key=lambda kv: (kv[1], -kv[0][0]))
    stream = streams[sura]
    lo, hi = max(0, start), min(len(stream), start + len(ws)) - 1
    return sura, stream[lo][1], stream[max(lo, hi)][1]


def candidates(text):
    """Every (sura, first aya, last aya) the recited words fit equally well, best first: «والله خبير بما تعملون» fits
    seven verses (3:153 ... 63:11), and only the talk around it can say which (dubber/verses.py)."""
    ws = keys(text)
    if len(ws) < SHINGLE:
        return []
    streams, where = _streams()
    votes = {}
    for i in range(len(ws) - SHINGLE + 1):
        for sura, pos in where.get(tuple(ws[i:i + SHINGLE]), ()):
            votes[(sura, pos - i)] = votes.get((sura, pos - i), 0) + 1
    if not votes:
        return []
    best = max(votes.values())
    out = []
    for (sura, start), n in sorted(votes.items()):
        if n < best:
            continue
        stream = streams[sura]
        lo, hi = max(0, start), min(len(stream), start + len(ws)) - 1
        found = (sura, stream[lo][1], stream[max(lo, hi)][1])
        if found not in out:
            out.append(found)
    return out


@functools.lru_cache(maxsize=1)
def _arabic():
    out = {}
    for line in TEXT.read_text(encoding="utf-8").splitlines():
        if line.startswith("#") or line.count("|") < 2:
            continue
        sura, aya, text = line.split("|", 2)
        out[(int(sura), int(aya))] = text.strip()
    return out


def arabic_text(found):
    sura, a, b = found
    return " ".join(_arabic().get((sura, n), "") for n in range(a, b + 1)).strip()


@functools.lru_cache(maxsize=1)
def _sahih():
    out = {}
    for line in SAHIH.read_text(encoding="utf-8").splitlines():
        if line.startswith("#") or line.count("|") < 2:
            continue
        sura, aya, text = line.split("|", 2)
        out[(int(sura), int(aya))] = text.strip()
    return out


def reference(found):
    sura, a, b = found
    return f"{sura}:{a}" if a == b else f"{sura}:{a}-{b}"


def translation(text):
    """Saheeh International for the verses a recitation comes from, with its reference, or None:
    "What is [the matter] with you that you do not attribute to Allah [due] grandeur (Quran 71:13)"."""
    found = locate(text)
    if not found:
        return None
    sura, a, b = found
    verses = [_sahih().get((sura, n), "") for n in range(a, b + 1)]
    body = " ".join(v for v in verses if v).strip()
    return f"{body} (Quran {reference(found)})" if body else None


MIN_WORDS = 4         # fewer words than this are a phrase anyone says (إن شاء الله, سبحان الله), not a recitation
WHOLE_SHARE = 0.75    # a piece is all recitation when at least this share of its words is Quran (0.6 took narration
                      # with it: «فقلت قال: فقلت الله لا إله إلا هو الحي القيوم», «من صفات عباد الرحمن انه بيخاف من النار ...»)
MIN_RUN = 5           # inside a piece, a run of at least this many Quran words is cut out as a recitation


def share(text):
    """(share of the words that are Quran, first verse matched). (0, None) under MIN_WORDS words."""
    ws = keys(text)
    if len(ws) < MIN_WORDS:
        return 0.0, None
    hit = covered(ws)
    found = [h for h in hit if h]
    return len(found) / len(ws), (found[0] if found else None)


def runs(words, min_run=MIN_RUN):
    """[(i, j, verse)]: word positions i..j-1 of `words` (raw words) that run through the Quran, min_run or more."""
    ks = [key(w) for w in words]
    pos = [i for i, k in enumerate(ks) if k]
    hit = covered([ks[i] for i in pos])
    out, start = [], None
    for n, h in enumerate(hit + [None]):
        if h and start is None:
            start = n
        elif not h and start is not None:
            if n - start >= min_run:
                out.append((pos[start], pos[n - 1] + 1, hit[start]))
            start = None
    return out
