"""Flagged lines are settled by the translation model, not left for a person (owner, 2026-11-03).

The checks (dubber/checks.py) flag lines where the meaning may have flipped: a negation lost or added, «إياك أن»,
a glossary term, a possible mishearing, two transcriptions or two translations that disagree. After translating,
each flagged line goes back to the translation model with its neighbours, the Arabic, the translation and the flags.
The model fixes the line or confirms it is right, with a short note. The flags it has answered are recorded on the
line ("settled") and no longer count as needing attention, as long as the text stays as settled.

Length flags ("English long for 5.5s…") are not sent: the fitting step settles those when the line is voiced, and
they are never a reason for a person to check the words."""
import json
import re

from .backends import ChatLLM
from .arabic_terms import ARABIC_TERMS_TASK
from .cloud_requests import ordered_requests

LENGTH = re.compile(r"^\w+ long for ")

SYSTEM = """You check one line of a dubbed Islamic talk, translated from {src} into {tgt}. Automatic checks flagged
the line; each flag points at a possible error that could change the meaning (a lost or added negation, a warning
read as an instruction, a term, a misheard word, two transcriptions or translations that disagree). Decide each flag
yourself, using the lines around it for context.

- If the translation is wrong, correct it: faithful to the {src}, natural {tgt}, about the same length.
- If the {src} transcript itself was misheard and the context makes the right words certain, correct the {src} too.
- If the flag is a false alarm, keep the text exactly as it is.
- Keep any {{{{arabic|meaning}}}} markup exactly as it is: it marks words kept in the speaker's own Arabic voice.
- Never add rulings, hadith or verses that are not in the {src}.

Answer with JSON only: {{"tgt": "<the {tgt} line, corrected or unchanged>", "src": "<the {src} line, corrected or
unchanged>", "note": "<one short sentence in English: what you changed and why, or why the flags are false alarms>"}}"""


def needs_settling(u):
    return [w for w in u.get("warnings") or [] if not LENGTH.match(w)
            and w not in (u.get("settled") or {}).get("warnings", [])]


def open_warnings(u):
    """The warnings still needing attention: not length (the fit settles those), not settled for this text."""
    st = u.get("settled") or {}
    done = set(st.get("warnings", [])) if st.get("en") == u.get("en") and st.get("ar") == u.get("ar") else set()
    return [w for w in u.get("warnings") or [] if not LENGTH.match(w) and w not in done]


def _settled_now(u):
    st = u.get("settled") or {}
    return st if st.get("en") == u.get("en") and st.get("ar") == u.get("ar") else {}


def shown_warnings(u):
    """The Review tab's warnings: all but those the model settled for this text (length ones stay, for Shorten)."""
    done = set(_settled_now(u).get("warnings", []))
    return [w for w in u.get("warnings") or [] if w not in done]


def note(u):
    st = _settled_now(u)
    return f"Checked by {st.get('model')}: {st.get('note')}" if st.get("warnings") else ""


def _answer(text):
    m = re.search(r"\{.*\}", re.sub(r"<think>.*?</think>", "", text, flags=re.S), flags=re.S)
    return json.loads(m.group(0)) if m else None


def settle(job, s, src_name, tgt_name, recheck, log=print, llm=None):
    """Send every line with open flags to s.llm_model; apply its answer, re-run the checks (recheck(u) -> warnings)
    and mark the flags it answered as settled. Returns the number of lines settled."""
    units = job.units
    todo = [u for u in units if open_warnings(u)]
    if not todo:
        return 0
    llm = llm or ChatLLM.for_settings(s)
    system = SYSTEM.format(src=src_name, tgt=tgt_name) + ARABIC_TERMS_TASK
    log(f"Settling {len(todo)} flagged line(s) with {s.llm_model}")
    requests = []
    for u in todo:
        i = units.index(u)
        around = units[max(0, i - 2):i] + units[i + 1:i + 3]
        context = "\n".join(f"- {x.get('ar', '')}  =>  {x.get('en', '')}" for x in around)
        user = (f"Lines around it, for context:\n{context}\n\nThe line:\n{src_name}: {u.get('ar', '')}\n"
                f"{tgt_name}: {u.get('en', '')}\n\nFlags:\n" + "\n".join(f"- {w}" for w in open_warnings(u)))
        requests.append(user)

    def ask(user):
        try:
            return _answer(llm.chat(s.llm_model, system, user, s.temperature)), None
        except Exception as e:  # noqa: BLE001 - an unsettled line keeps its flags for a person
            return None, str(e)[:120]

    replies = ordered_requests(ask, requests, s.llm_model, log, "wording check")
    log("Wording checks finished; applying replies in source order…")
    n = 0
    for u, (a, error) in zip(todo, replies):
        if error:
            log(f"  line {u['id']}: couldn't settle ({error})")
            continue
        if not a or not str(a.get("tgt") or "").strip():
            log(f"  line {u['id']}: no usable answer; its flags stay")
            continue
        flags = open_warnings(u)
        new_en, new_ar = str(a["tgt"]).strip(), str(a.get("src") or u.get("ar", "")).strip()
        if new_en != u.get("en"):
            u["en_before_settle"] = u.get("en")
            u["en"] = new_en
        if new_ar != u.get("ar"):
            u["ar_before_settle"] = u.get("ar")
            u["ar"] = new_ar
        u["warnings"] = recheck(u)
        # the flags the model answered; a new flag raised by its own correction stays open
        u["settled"] = {"warnings": flags, "en": u["en"], "ar": u["ar"],
                        "note": str(a.get("note") or "").strip()[:300], "model": s.llm_model}
        log(f"  line {u['id']}: {u['settled']['note'] or 'checked'}")
        n += 1
    job.save()
    return n
