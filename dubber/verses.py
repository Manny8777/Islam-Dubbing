"""Captions for Quran kept in the speaker's own voice: the verse in the dub language's translation (Saheeh
International for English, Hamidullah for French ...: quran.VERSE_TEXTS, all from Tanzil; the Quran's own Arabic for an
Arabic dub), cut to the part he recited.

Code finds every verse the recited words could come from (dubber/quran.py candidates). The translation model then
chooses, from the talk around it, which of those verses he means and which part of Saheeh's English matches the words
he recited. Its answer is only used if the verse is one of the candidates and the English is a continuous piece of
that verse's own Saheeh text, so the caption is never the model's wording. Otherwise: one candidate gives its whole
verse; several give no verse caption (the line keeps its translated caption). Owner's design, 2026-11-02.

Job youtube_com_20261020-171631: «ولن يؤخر الله نفساً» (part of 63:11) showed all of 63:11 in 3.5 s, and «والله خبير
بما تعملون» at 0:43 is in seven verses (3:153 ... 63:11); the talk around it is about 63:11.
"""
import hashlib
import json
import re

from . import quran

MAX_CANDIDATES = 8
PROMPT = """You place Quran quotes from an Islamic talk. The speaker recited some Arabic in his own voice. You get the
Arabic he recited, the talk around it, and the verses those words could come from, each with its Arabic and its text in
{name}.

Return a JSON array with one object: {{"verse": "<sura:aya or sura:aya-aya, exactly as listed>", "english": "<text>"}}.
- verse: the listed verse he is reciting, chosen from the talk around it. Use "" if you cannot tell.
- english: the part of that verse's {name} text that renders the words he actually recited. Copy it EXACTLY, character
  for character, as one continuous piece of the given text (keep its brackets and punctuation). Never reword, shorten
  inside, join pieces, translate or add words. If he recited the whole verse, return the whole text.
Return only the JSON array."""


def _norm(text):
    return re.sub(r"\s+", " ", str(text or "")).strip()


def sahih_text(found, language="en"):
    return quran.verse_text(found, language)


def caption_from(found, english, language="en"):
    """The caption for `english` (a piece of the verse's text in the dub language): "…" where it is cut, then the
    reference."""
    full = sahih_text(found, language)
    piece = _norm(english).strip()
    at = _norm(full).find(piece)
    if not piece or at < 0:
        return None
    start_cut, end_cut = at > 0, at + len(piece) < len(_norm(full).rstrip())
    body = ("…" if start_cut else "") + (piece.rstrip(" ,;:-.") + "…" if end_cut else piece)
    return f"{body} {quran.label(found, language)}"


def is_quran(u):
    """A line the dub keeps in the speaker's own voice and whose words are Quran: a detected recitation, or a quote
    the translation step kept in Arabic (dhikr such as «الحمد لله» is too short to count)."""
    if u.get("recitation"):
        return True
    if not (u.get("tts") or {}).get("original"):
        return False
    share, _verse = quran.share(u.get("ar") or "")
    return share >= quran.WHOLE_SHARE


def ask(job, s, arabic, cands, context, log=print, language="en"):
    """The model's (found, text) or None."""
    from .pipeline import ChatLLM, _ask_json
    name = quran.VERSE_TEXTS.get(language, quran.VERSE_TEXTS["en"])[1]
    listed = "\n\n".join(f"{quran.reference(c)}\nArabic: {quran.arabic_text(c)}\n{name}: {sahih_text(c, language)}"
                         for c in cands)
    user = (f"Talk around the quote:\n{context}\n\nThe speaker recited:\n{arabic}\n\nVerses it could come from:\n{listed}")
    llm = ChatLLM.for_settings(s)
    arr = _ask_json(llm, s.llm_model, PROMPT.format(name=name), user, job, s)
    answer = arr[0] if arr and isinstance(arr[0], dict) else {}
    pick = next((c for c in cands if quran.reference(c) == str(answer.get("verse", "")).strip()), None)
    if pick and caption_from(pick, answer.get("english", ""), language):
        return pick, _norm(answer["english"])
    log(f"  verse caption: {s.llm_model} answered {json.dumps(answer, ensure_ascii=False)[:160]}, not a listed verse "
        f"and a piece of its {name} text")
    return None


def attach(job, s, units, log=print, language="en"):
    """Set u["verse_en"] on every shown unit that is Quran in the speaker's voice. Answers are cached in
    job.data["verse_captions"] by the Arabic, its candidates, its context and the model, so a re-render asks nothing."""
    if language not in quran.VERSE_TEXTS:
        # Never substitute English for a language without a bundled verified text.
        for u in units:
            u.pop("verse_en", None)
        return
    cache = job.data.setdefault("verse_captions", {})
    changed = False
    for k, u in enumerate(units):
        u.pop("verse_en", None)
        if not is_quran(u):
            continue
        arabic = u.get("ar") or u.get("text") or ""
        cands = quran.candidates(arabic)[:MAX_CANDIDATES]
        if not cands:
            continue
        around = [x.get("ar") or x.get("text") or "" for x in units[max(0, k - 2):k] + units[k + 1:k + 3]]
        context = "\n".join(t for t in around if t)
        key = hashlib.sha1(json.dumps([arabic, [quran.reference(c) for c in cands], context, s.llm_model]
                                      + ([language] if language != "en" else []),
                                      ensure_ascii=False).encode("utf-8")).hexdigest()[:16]
        if key not in cache:
            try:
                got = ask(job, s, arabic, cands, context, log, language)
            except Exception as e:  # noqa: BLE001 - a caption nicety must not stop a render
                log(f"  verse caption: {e}")
                got = None
            cache[key] = {"verse": quran.reference(got[0]), "english": got[1]} if got else None
            changed = True
        hit = cache[key]
        found = next((c for c in cands if hit and quran.reference(c) == hit["verse"]), None)
        if found:
            u["verse_en"] = caption_from(found, hit["english"], language)
        elif len(cands) == 1:
            u["verse_en"] = f"{sahih_text(cands[0], language)} {quran.label(cands[0], language)}"
    if changed:
        job.save()
