"""One project per video, one track per dub language.

The video, its transcript and the proofread source lines are shared. Each target language (English, French, …) has
its own lines (translation, voices), outputs (output/<lang>/), active run and share text. The open language's track
lives in job.data as always (units, outputs, …), so the rest of the app is unchanged; the others wait in
job.data["tracks"][direction]. Switching saves the open track there and loads the other one. A new language starts
from the shared source lines (job.data["base_units"], saved after Transcribe and Proofread)."""
import copy
from .languages import DIRECTIONS

# What belongs to one language. panel_config and selected_languages are project
# settings: never pack them into a track or restore them when opening a language.
TRACK_KEYS = ("units", "outputs", "active_run", "translation_model", "flex_plan", "share", "stage", "lanes",
              "timeline_meta")
LANG_STEPS = ("translate", "voice")          # job.data["steps"] entries that belong to a language
# per-line fields made by Translate and Dub; the rest (Arabic, timing, speaker, tone) is shared
TRANSLATION_FIELDS = ("en", "en_alt", "say", "say_for", "ar_translated", "en_before_shorten", "en_auto", "tts",
                      "place", "dub_end", "speedup", "keep_original", "warnings", "target_language", "source_language",
                      "clip", "place_raw", "dub_end_raw", "dub_deleted")


def target(direction):
    return (direction or "ar-en").split("-")[1]


def source_lines(units):
    """The lines without anything Translate or Dub added: where a new language starts."""
    out = []
    for u in units or []:
        v = {k: copy.deepcopy(x) for k, x in u.items() if k not in TRANSLATION_FIELDS}
        v["en"] = ""
        out.append(v)
    return out


def remember_source(job):
    """After Transcribe or Proofread: these lines are where any language's translation starts."""
    job.data["base_units"] = source_lines(job.data.get("units"))


def _pack(job):
    t = {k: copy.deepcopy(job.data.get(k)) for k in TRACK_KEYS}
    t["steps"] = {k: v for k, v in (job.data.get("steps") or {}).items() if k in LANG_STEPS}
    return t


def languages(job):
    """Directions this video has a track for, the open one first."""
    cur = job.data.get("direction") or "ar-en"
    return [cur] + [d for d in (job.data.get("tracks") or {}) if d != cur]


def switch(job, new):
    """Open another language's track (creating it from the source lines the first time). Returns True if it is new."""
    cur = job.data.get("direction") or "ar-en"
    if new not in DIRECTIONS:
        raise ValueError("Unknown dub direction")
    if new == cur:
        return False
    tracks = job.data.setdefault("tracks", {})
    if job.data.get("units") is not None:
        tracks[cur] = _pack(job)
    steps = {k: v for k, v in (job.data.get("steps") or {}).items() if k not in LANG_STEPS}
    fresh = new not in tracks
    if fresh:
        units = job.data.get("base_units") or source_lines(job.data.get("units"))
        t = {"units": copy.deepcopy(units), "outputs": [], "active_run": None, "translation_model": None,
             "flex_plan": None, "share": None, "stage": "review" if units else job.data.get("stage"), "steps": {}}
    else:
        t = tracks.pop(new)
    for k in TRACK_KEYS:
        if t.get(k) is None:
            job.data.pop(k, None)
        else:
            job.data[k] = t[k]
    job.data.setdefault("units", [])
    job.data.setdefault("outputs", [])
    steps.update(t.get("steps") or {})
    job.data["steps"] = steps
    job.data["direction"] = new
    job.save()
    return fresh
