"""Second opinions, all local: a second Whisper pass and a second translation model.

Neither changes any text. Where the two disagree, the line gets a warning so the reviewer listens or reads closely.
On the test clip, the one word that inverted the talk («لا الكمالية» heard as «للكمالية») is exactly the kind of
span a disagreement check surfaces.
"""
import difflib
import re

from . import checks

_AR_DIACRITICS = re.compile(r"[ً-ْـ]")


def norm_ar(text):
    t = _AR_DIACRITICS.sub("", text)
    t = re.sub(r"[إأآ]", "ا", t).replace("ة", "ه").replace("ى", "ي")
    return re.findall(r"[ء-ي]+", t)


def words_in(segments, start, end):
    out = []
    for s in segments:
        for w in s.get("words") or []:
            mid = (w["start"] + w["end"]) / 2
            if start - 0.05 <= mid <= end + 0.05:
                out.append(w["word"])
    if not out:  # no word timings: fall back to whole segments that overlap
        out = [s["text"] for s in segments if s["start"] < end and s["end"] > start]
    return " ".join(out)


def _same_word(xs, ys):
    """Ignore article/ending variants such as «دنيا» vs «الدنيا» or «مرتاح» vs «مرتاحا»."""
    return [_stem(w) for w in xs] == [_stem(w) for w in ys]


def _stem(w):
    return re.sub(r"^(وال|فال|بال|لل|ال|و|ف)|(ا|ه)$", "", w)


def asr_disagreements(unit, segments_b, previous_text=""):
    """Spans where pass A (the unit's text) and pass B differ, ignoring spelling variants and stutters."""
    a = norm_ar(unit["ar_asr"])
    before = " " + " ".join(_stem(w) for w in norm_ar(previous_text)) + " "
    b = norm_ar(words_in(segments_b, unit["start"], unit["end"]))
    if not b:
        return []
    sm = difflib.SequenceMatcher(a=a, b=b, autojunk=False)
    spans = []
    for tag, i1, i2, j1, j2 in sm.get_opcodes():
        if tag == "equal":
            continue
        sa, sb = " ".join(a[i1:i2]), " ".join(b[j1:j2])
        if tag == "insert" and len(b[j1:j2]) <= 1 and j1 > 0 and b[j1] == b[j1 - 1]:
            continue   # pass B kept a repeated word
        if tag in ("insert", "delete") and (i1 == 0 or i2 == len(a)):
            continue   # words at the line edges: the two passes cut segments at different times
        if tag == "replace" and _same_word(a[i1:i2], b[j1:j2]):
            continue
        if tag == "insert" and f" {' '.join(_stem(w) for w in b[j1:j2])} " in before:
            continue   # pass B repeated a phrase from the previous line (a known no-VAD hallucination)
        spans.append(f"«{sa or '—'}» vs «{sb or '—'}»")
    return spans


CONTENT = re.compile(r"[a-z']{4,}")
STOP = {"that", "this", "with", "have", "from", "they", "their", "there", "which", "will", "your", "what", "when",
        "then", "them", "were", "been", "into", "also", "only", "some", "more", "like", "just", "very", "does"}


def translation_disagreements(en, en_alt):
    """Coarse meaning check between two translations of the same line."""
    if not en_alt:
        return []
    out = []
    n1, n2 = len(checks.EN_NEG.findall(en)), len(checks.EN_NEG.findall(en_alt))
    if (n1 == 0) != (n2 == 0) or abs(n1 - n2) >= 2:
        out.append(f"second model has {n2} negation(s), main has {n1}")
    a = {w for w in CONTENT.findall(en.lower()) if w not in STOP}
    b = {w for w in CONTENT.findall(en_alt.lower()) if w not in STOP}
    if a and b and len(a & b) / len(a | b) < 0.2:
        out.append("second model's translation differs a lot")
    return out
