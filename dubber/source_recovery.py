"""Prepare independent transcript evidence for proofreading, and check doubtful speaker turns."""
import json

import numpy as np


def missing_speech(job, pieces, labels, fine, words, settings, log):
    from . import pipeline as p
    coverage = [w for piece in pieces for w in piece.get("words", [])]
    timing = job.path("work", "asr_words.json")
    if not timing.exists():
        return pieces, labels
    timed = json.loads(timing.read_text(encoding="utf-8"))
    omitted = [w for seg in timed.get("segments", []) for w in seg.get("words") or []
               if w["word"].strip() and not any(min(w["end"], v["end"])-max(w["start"], v["start"]) > .005 for v in coverage)
               and not any(r["start"] < w["end"] and r["end"] > w["start"] for r in job.data.get("recitations") or [])]
    runs = []
    for w in sorted(omitted, key=lambda w: (w["start"], w["end"])):
        if runs and w["start"]-runs[-1][-1]["end"] < .35:
            runs[-1].append(w)
        else:
            runs.append([w])
    # A long continuous omission is still speech, not a reason to discard it.
    # Keep recognizer crops short and split on timed words, leaving at least
    # three words in the final crop rather than losing a small trailing phrase.
    groups = []
    for run in runs:
        group = []
        for index, w in enumerate(run):
            if group and w["end"]-group[0]["start"] > 8 and len(group) >= 3 and len(run)-index >= 3:
                groups.append(group)
                group = []
            group.append(w)
        groups.append(group)
    out = list(zip(pieces, labels))
    recovered = 0
    for group in groups:
        a, b = group[0]["start"], group[-1]["end"]
        if b <= a:
            continue
        label = "S1"
        if fine is not None:
            activity = fine["sim"][(fine["t"] >= a) & (fine["t"] <= b)]
            if activity.size:
                label = fine["names"][int(activity.mean(0).argmax())]
        # This is a provisional span so the existing proofreading request sees
        # words present in only one transcript. No recognizer wins here.
        text = " ".join(w["word"].strip() for w in group)
        if not text:
            continue
        piece = {"start": a, "end": b, "text": text,
                 "asr_gap_evidence": {"whisper": " ".join(w["word"].strip() for w in group),
                                      "primary_transcription": "", "recognizer": settings.whisper_model,
                                      "status": "provisional_for_proofreading"}}
        piece["words"] = p._align_words(piece, words)
        out.append((piece, label))
        recovered += 1
    out.sort(key=lambda item: (item[0]["start"], item[0]["end"]))
    for i, (piece, _) in enumerate(out, 1):
        piece["id"] = i
    if recovered:
        log(f"  included {recovered} provisional transcription span(s) for the proofreading model to settle")
    return [piece for piece, _ in out], [label for _, label in out]


def short_speaker_switches(job, pieces, labels, fine, settings, log):
    from . import engines, pipeline as p
    import requests
    if fine is None or fine.get("source") != "nemotron" or len(fine["names"]) < 2:
        return pieces, labels
    candidates = [i for i in range(1, len(pieces)-1)
                  if labels[i-1] == labels[i+1] != labels[i] and .25 <= pieces[i]["end"]-pieces[i]["start"] <= 2.5]
    if not candidates:
        return pieces, labels
    names, activity, times = fine["names"], fine["sim"], fine["t"]
    hop = float(np.median(np.diff(times)))
    anchors = []
    for voice in range(len(names)):
        mask = activity[:, voice] >= .95
        if voice == 0:
            mask &= np.max(np.delete(activity, voice, axis=1), axis=1) < .2
        edges = np.flatnonzero(np.diff(np.r_[False, mask, False]))
        spans = [(a*hop, b*hop) for a, b in zip(edges[::2], edges[1::2]) if (b-a)*hop >= 1.2]
        if not spans:
            return pieces, labels  # no stable independent sample for this voice
        a, b = max(spans, key=lambda span: span[1]-span[0])
        anchors.append([a, min(b, a+8)])
    clips = []
    for i in candidates:
        piece = pieces[i]
        mid = (piece["start"]+piece["end"])/2
        clips.append([max(0, min(piece["start"]-.06, mid-.32)), max(piece["end"]+.06, mid+.32)])
    try:
        url = engines.ensure_sidecar("chatterbox", settings)
        with job.path("work", "audio16k.wav").open("rb") as audio:
            response = requests.post(f"{url}/embed-segments", files={"audio": audio},
                                     data={"segments": json.dumps(anchors+clips)}, timeout=180)
        response.raise_for_status()
        embeddings = response.json()["embeddings"]
    except Exception as error:
        log(f"  independent speaker check unavailable: {type(error).__name__}; keeping Nemotron")
        return pieces, labels
    eligible = {}
    for k, i in enumerate(candidates):
        vector = embeddings[len(anchors)+k]
        if vector is None or any(e is None for e in embeddings[:len(anchors)]):
            continue
        scores = {name: float(np.dot(vector, e)) for name, e in zip(names, embeddings[:len(anchors)])}
        proposed = labels[i-1]
        if scores[proposed]-scores[labels[i]] >= p.FINE_MARGIN:
            eligible[i+1] = {"piece": i+1, "detected": labels[i], "proposed": proposed, "voice_similarity": scores}
    if not eligible:
        return pieces, labels
    system = """Check only the listed doubtful short speaker fragments in this Arabic conversation.
Each sits between two pieces assigned to the same other voice. Independent voice similarity also supports that
neighbouring voice. Scores are acoustic similarities, not probabilities. Correct the fragment only when the
conversation also supports continuing that speaker's sentence. Emphasis, recitation, quotation and a pitch change
do not by themselves make a new speaker. A genuine brief reply or interjection must keep its own speaker.
Do not change words, times, any other label, or assume that a speaker label implies a conversational role.
Return only a JSON array of clear corrections: [{"piece": 1, "speaker": "S1", "reason": "brief reason"}].
Return [] when unsure."""
    user = "Conversation:\n" + "\n".join(f"{i+1}. [{label}] {piece['text']}" for i, (piece, label) in enumerate(zip(pieces, labels)))
    user += "\nDoubtful fragments:\n" + json.dumps(list(eligible.values()), ensure_ascii=False)
    try:
        model = p.proof_model(settings)
        reply = p._ask_json(p.ChatLLM.for_settings(settings), model, system, user, job, settings)
    except RuntimeError:
        return pieces, labels
    labels = list(labels)
    corrected = 0
    for item in reply:
        number = str(item.get("piece", ""))
        allowed = eligible.get(int(number)) if number.isdigit() else None
        if allowed and item.get("speaker") == allowed["proposed"]:
            i = int(number)-1
            pieces[i]["speaker_verification"] = dict(allowed, reason=str(item.get("reason") or ""))
            labels[i] = allowed["proposed"]
            corrected += 1
    log(f"  independent voice and context check corrected {corrected} short speaker switch(es)")
    return pieces, labels
