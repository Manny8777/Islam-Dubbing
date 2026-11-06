"""Where each word of a line is said: its own text forced-aligned to the voice (the speech engine's /align).

Every line gets u["words"] = [[start, end, word, score], ...] for the words of u["ar"] (start/end None for a word the
aligner has no letters for) and u["words_for"], the text they were aligned for: a line whose text changes (proofread,
an edit, a split or join) is aligned again the next time. The line's start/end are set from its first and last word,
inside the free space around it (up to its neighbours and any recitation), so a line whose recorded edges were wrong is
put right: job youtube_com_20261105-223406 had a line ending at 10:56.1 whose words ran to 11:05.5, and its English
was written and fitted for 1.5 s.

Everything that needs to know where a word is said reads these: the cut of kept Arabic (pipeline.dhikr_span), the
speaker's time on a line (pipeline.speech_time), the edges of recitations (clamp_recitations).
"""
from . import pipeline as P

EDGE_MARGIN_S = 0.5   # a line's words are looked for this far past its recorded edges (never past a neighbour) ...
SHORT_SPAN = 0.6      # ... and further, up to REACH_S, only when its recorded span is under this share of the time its
                      # text needs at the speaker's own pace (median letters a second over the video's lines): then its
                      # edges are wrong. Reaching further for every line put «السلام عليكم» 5 s early, into an intro
                      # with no line, and let two neighbours claim the same speech (job youtube_com_20261105-223406)
REACH_S = 15.0
EDGE_PAD_S = 0.05     # a retimed line starts / ends this far outside its first / last word
MIN_SCORE = 0.3       # mean letter probability under which an alignment isn't trusted (its text isn't in the window)
GUARD_S = 0.02        # a recitation stops this far short of the narration's first / last word ...
CLAMP_MAX_S = 0.5     # ... moved by at most this much, and only on words aligned with confidence: a bigger clash means
                      # the line's alignment is in doubt, not the verse
SURE_SCORE = 0.6


def words_key(text):
    return " ".join(k for k in (P._ar_key(w).lower() for w in (text or "").split()) if k)


def has_words(u):
    return bool(u.get("words")) and u.get("words_for") == words_key(u.get("ar"))


def timed(u):
    """The words of a line that have times, in order."""
    return [w for w in (u.get("words") or []) if w[0] is not None] if has_words(u) else []


def set_words(u, words):
    """Give a line (a piece cut from a line, or lines joined) the aligned words it holds, its text made of them."""
    if words and all(len(w) == 4 for w in words):
        u["words"] = [list(w) for w in words]
        u["words_for"] = words_key(u.get("ar"))
    else:
        u.pop("words", None)
        u.pop("words_for", None)


def drop_words(u):
    u.pop("words", None)
    u.pop("words_for", None)


def available(job, s):
    """The speech engine can align this video's source language (an older engine has no /align)."""
    lang = P.direction_codes(P.direction(job))[0]
    try:
        return lang in (P.SpeechWorker(s.speech_url).health().get("aligner") or [])
    except Exception:  # noqa: BLE001 - no engine: the old word timings stay in use
        return False


def align_lines(job, s, log=print, units=None):
    """Align every line (of `units`, default job.units) whose words aren't aligned for its current text. Returns how
    many lines were aligned."""
    units = job.units if units is None else units
    todo = [u for u in units if (u.get("ar") or "").strip() and not u.get("keep_original") and not has_words(u)]
    audio = job.path("work", "audio16k.wav")
    if not todo or not audio.exists() or not available(job, s):
        return 0
    lang = P.direction_codes(P.direction(job))[0]
    duration = job.data.get("duration") or P.duration_of(job.source)
    ordered = sorted(units, key=lambda u: u["start"])
    recitations = job.data.get("recitations") or []
    pace = speaker_pace(ordered)

    def window(u, back, ahead):
        """u's words looked for from `back` s before its recorded start to `ahead` s after its end, never past a
        neighbouring line or into a recitation."""
        i = next(k for k, x in enumerate(ordered) if x is u)
        prev = ordered[i - 1] if i else None
        nxt = ordered[i + 1] if i + 1 < len(ordered) else None
        # a recitation is a wall, also one that starts (or ends) inside the line's recorded span: the window never
        # reaches over a verse (a line's «تعالى» was found 1.2 s inside the verse after it, then the verse lost 2.7 s)
        lo = max([u["start"] - back, 0.0] + ([prev["end"]] if prev else [])
                 + [min(r["end"], u["start"]) for r in recitations if r["end"] <= u["end"]])
        hi = min([u["end"] + ahead, duration] + ([nxt["start"]] if nxt else [])
                 + [max(r["start"], u["end"]) for r in recitations if r["start"] >= u["start"]])
        return {"start": round(min(lo, u["start"]), 3), "end": round(max(hi, u["end"]), 3), "words": u["ar"].split()}

    windows = []
    for u in todo:
        span = u["end"] - u["start"]
        need = letters(u["ar"]) / pace if pace else span
        reach = EDGE_MARGIN_S + (min(REACH_S, 2 * need) if span < SHORT_SPAN * need else 0.0)
        windows.append(window(u, reach, reach))
    worker = P.SpeechWorker(s.speech_url)
    try:
        results = worker.align(audio, windows, lang)
    except Exception as e:  # noqa: BLE001 - the old word timings stay in use
        log(f"Word alignment unavailable ({str(e)[:120]}); keeping the recogniser's word times")
        return 0
    found = {id(u): (w, r) for u, w, r in zip(todo, windows, results) if _trusted(r)}
    # A line whose first / last word didn't fit its window: its edge is wrong whatever the pace said. Looked for
    # again on that side as far as its neighbour.
    retry = [u for u in todo if id(u) in found and (_edge_missing(*found[id(u)], "start") or _edge_missing(*found[id(u)], "end"))]
    if retry:
        wider = [window(u, REACH_S if _edge_missing(*found[id(u)], "start") else EDGE_MARGIN_S,
                        REACH_S if _edge_missing(*found[id(u)], "end") else EDGE_MARGIN_S) for u in retry]
        try:
            again = worker.align(audio, wider, lang)
        except Exception:  # noqa: BLE001
            again = [None] * len(wider)
        for u, w, r in zip(retry, wider, again):
            if r and _trusted(r) and sum(x is None for x in r) <= sum(x is None for x in found[id(u)][1]):
                found[id(u)] = (w, r)
    # Two neighbours whose words got mixed up: both claiming the same stretch, or one's first / last word left
    # without a time while the other's window holds it. Aligned again together, each word goes to its own line
    # (CTC keeps the words in order: A's «الأرض» before B's).
    pairs = []
    for a, b in zip(ordered, ordered[1:]):
        if id(a) not in found or id(b) not in found:
            continue
        (wa, ra), (wb, rb) = found[id(a)], found[id(b)]
        touching = wb["start"] - wa["end"] <= EDGE_MARGIN_S
        if _span(ra)[1] > _span(rb)[0] or (touching and (_edge_missing(wa, ra, "end") or _edge_missing(wb, rb, "start"))):
            pairs.append((a, b))
    if pairs:
        joint = [{"start": found[id(a)][0]["start"], "end": found[id(b)][0]["end"],
                  "words": found[id(a)][0]["words"] + found[id(b)][0]["words"]} for a, b in pairs]
        try:
            again = worker.align(audio, joint, lang)
        except Exception:  # noqa: BLE001
            again = [None] * len(joint)
        for (a, b), window, result in zip(pairs, joint, again):
            if result and _trusted(result):
                n = len(found[id(a)][0]["words"])
                found[id(a)] = (dict(found[id(a)][0], end=window["end"]), result[:n])
                found[id(b)] = (dict(found[id(b)][0], start=window["start"]), result[n:])
    aligned, moved = 0, []
    for u in todo:
        if id(u) not in found:
            continue
        window, result = found[id(u)]
        got = [r for r in result if r]
        u["words"] = [[r[0], r[1], w, r[2]] if r else [None, None, w, 0.0] for w, r in zip(window["words"], result)]
        u["words_for"] = words_key(u["ar"])
        start = round(max(window["start"], got[0][0] - EDGE_PAD_S), 3)
        end = round(min(window["end"], got[-1][1] + EDGE_PAD_S), 3)
        if abs(start - u["start"]) > 0.3 or abs(end - u["end"]) > 0.3:
            moved.append((u, start - u["start"], end - u["end"]))
        u["start"], u["end"] = start, max(end, start + 0.1)
        aligned += 1
    clamped = clamp_recitations(job, units)
    log(f"Aligned {aligned} line(s) to the voice, word by word"
        + (f"; {len(moved)} line edge(s) corrected, the largest by "
           f"{max(abs(x) for _, a, b in moved for x in (a, b)):.1f}s" if moved else "")
        + (f"; {clamped} recitation edge(s) kept off the narration" if clamped else ""))
    return aligned


def _trusted(result):
    got = [r for r in result or [] if r]
    return bool(got) and sum(r[2] for r in got) / len(got) >= MIN_SCORE


def _span(result):
    got = [r for r in result if r]
    return got[0][0], got[-1][1]


def _edge_missing(window, result, side):
    """The line's first / last word (one with letters) got no time: it didn't fit the line's window."""
    spoken_words = [k for k, w in enumerate(window["words"]) if letters(w)]
    if not spoken_words:
        return False
    return result[spoken_words[-1] if side == "end" else spoken_words[0]] is None


def letters(text):
    """Letters in a text (no tashkeel, digits or punctuation): how much there is to say."""
    return len(P.re.sub(r"[\W\d_\u0610-\u061A\u064B-\u065F\u0670\u0640]", "", text or ""))


def speaker_pace(units):
    """The speaker's own pace on this video, letters a second: the median over lines long enough to measure."""
    rates = sorted(letters(u.get("ar")) / (u["end"] - u["start"]) for u in units
                   if not u.get("keep_original") and u["end"] - u["start"] >= 1.0 and letters(u.get("ar")) >= 10)
    return rates[len(rates) // 2] if rates else None


def clamp_recitations(job, units=None):
    """A recitation never runs into the narration beside it: its start comes after the last word said before it, its
    end before the first word after (a verse found with «ما», the first word of the speaker's next sentence, played
    that word in Arabic before the English said it). The finder's own times are kept in found_start / found_end."""
    units = job.units if units is None else units
    lines = sorted((u for u in units if timed(u)), key=lambda u: u["start"])
    changed = 0
    for r in job.data.get("recitations") or []:
        before = [u for u in lines if u["start"] < r["start"]]
        after = [u for u in lines if u["start"] >= r["start"] - 0.05]
        start, end = r["start"], r["end"]
        if before:
            sure = [w[1] for w in timed(before[-1]) if w[3] >= SURE_SCORE]
            last = max(sure) if sure else None
            if last is not None and start < last <= start + CLAMP_MAX_S:
                start = round(last + GUARD_S, 3)
        if after:
            sure = [w[0] for w in timed(after[0]) if w[3] >= SURE_SCORE]
            first = min(sure) if sure else None
            if first is not None and end - CLAMP_MAX_S <= first < end:
                end = round(first - GUARD_S, 3)
        if (start, end) != (r["start"], r["end"]) and end - start >= 0.3:
            r.setdefault("found_start", r["start"])
            r.setdefault("found_end", r["end"])
            r["start"], r["end"] = start, end
            r.pop("place", None)
            r.pop("dub_end", None)
            changed += 1
    return changed


def formula_span(u, arabic, after=0.0):
    """(start, end, before, after) of `arabic` in line u from its aligned words: where its first word starts and its
    last ends, and how far a cut may move (to the end of the word said before it / the start of the word after).
    None without aligned words or when the words aren't found."""
    if not has_words(u):
        return None
    want = [k for k in map(P._ar_key, arabic.split()) if k]
    words = u["words"]
    keys = [P._ar_key(w[2]) for w in words]
    if not want:
        return None
    best = None
    for i in range(len(words)):
        if words[i][0] is not None and words[i][0] < after - 0.05:
            continue
        if not keys[i] or not P._same_word(keys[i], want[0], initial=True):
            continue
        j, hit, last = i, 0, None
        for wi, k in enumerate(want):
            for jj in range(j, min(len(words), j + 3)):
                if keys[jj] and P._same_word(keys[jj], k, initial=wi == 0):
                    hit, last, j = hit + 1, jj, jj + 1
                    break
        if last is not None and (best is None or hit > best[0]):
            best = (hit, i, last)
    if not best or best[0] < max(1, 0.7 * len(want)):
        return None
    _, i, last = best
    inside = [w for w in words[i:last + 1] if w[0] is not None]
    if not inside:
        return None
    start, end = inside[0][0], inside[-1][1]
    prev = next((w for w in reversed(words[:i]) if w[0] is not None), None)
    nxt = next((w for w in words[last + 1:] if w[0] is not None), None)
    before = min(prev[1], start) if prev else start - P.SNAP_REACH_S
    later = max(nxt[0], end) if nxt else end + P.SNAP_REACH_S
    return start, end, before, later


def words_between(units, a, b, speaker=None):
    """The aligned words of `units` said in a..b (by their middle), in order: the exact text of a piece cut there."""
    out = []
    for u in units:
        if speaker is not None and u.get("speaker", "S1") != speaker:
            continue
        out += [w for w in timed(u) if a <= (w[0] + w[1]) / 2 < b]
    return sorted(out, key=lambda w: w[0])


def speech_time(u):
    """Seconds the speaker talks in u from its aligned words, pauses counted up to PAUSE_CAP_S; None without them."""
    words = timed(u)
    if not words:
        return None
    talk = sum(max(0.0, e - s) for s, e, *_ in words)
    talk += sum(min(P.PAUSE_CAP_S, max(0.0, n[0] - p[1])) for p, n in zip(words, words[1:]))
    return talk
