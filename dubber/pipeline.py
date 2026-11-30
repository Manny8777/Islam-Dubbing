"""The dubbing pipeline, split into resumable stages. Each job lives in workspace/<name>/ with a job.json."""
import copy
import datetime
import difflib
import hashlib
import io
import json
import os
import pathlib
import re
import shutil
import subprocess
import sys

import numpy as np
import soundfile as sf

from . import checks, crosscheck
from .checks import DHIKR_RE, TAG_RE, dhikr_parts, spoken
from .backends import ChatLLM, SpeechWorker
from .arabic_terms import ARABIC_TERMS_TASK
from .cloud_requests import ordered_requests
from .config import WORKSPACE, Settings
from .languages import DIRECTIONS, LANGUAGES, direction_codes, target_language, voice_engine, validate_shared_voices
from . import render, timeline

SR = 24000


# ------------------------------------------------------------------ job state
class Job:
    def __init__(self, folder):
        self.dir = pathlib.Path(folder)
        self.file = self.dir / "job.json"
        self.data = json.loads(self.file.read_text(encoding="utf-8")) if self.file.exists() else {}

    @classmethod
    def create(cls, video_path):
        src = pathlib.Path(video_path)
        stamp = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
        folder = WORKSPACE / f"{re.sub(r'[^A-Za-z0-9_-]+', '_', src.stem)[:40]}_{stamp}"
        folder.mkdir(parents=True)
        dst = folder / ("source" + src.suffix.lower())
        shutil.copy2(src, dst)
        job = cls(folder)
        job.data = {"source": dst.name, "original_name": src.name, "created": stamp, "stage": "new", "units": []}
        job.data["media_type"] = "audio" if render.audio_only(job) else "video"
        job.save()
        return job

    @staticmethod
    def list_all():
        if not WORKSPACE.exists():
            return []
        return sorted((p.name for p in WORKSPACE.iterdir() if (p / "job.json").exists()), reverse=True)

    def save(self):
        self.file.write_text(json.dumps(self.data, ensure_ascii=False, indent=1), encoding="utf-8")

    @property
    def source(self):
        return self.dir / self.data["source"]

    @property
    def units(self):
        return self.data["units"]

    def path(self, *parts):
        p = self.dir.joinpath(*parts)
        p.parent.mkdir(parents=True, exist_ok=True)
        return p


def ffmpeg(*args):
    subprocess.run(["ffmpeg", "-v", "error", "-y", *map(str, args)], check=True)


def duration_of(path):
    return float(subprocess.check_output(["ffprobe", "-v", "error", "-show_entries", "format=duration",
                                          "-of", "csv=p=0", str(path)]).decode())


def _noop_stage(key, frac=None):
    pass


# Stage keys, in order, with labels for progress displays. Optional stages are skipped when switched off.
PREPARE_STAGES = [("extract", "Extract audio"), ("clean", "Clean the audio"), ("asr", "Transcribe (Whisper)"),
                  ("asr2", "Second Whisper pass"), ("recitations", "Find Quran recitations"), ("speakers", "Detect speakers"), ("proofread", "Proofread"),
                  ("tone", "Hear the tone (MOSS-Audio)"), ("translate", "Translate")]
# The four steps the user runs and checks one at a time, and the stages each one covers.
STEPS = ["transcribe", "proofread", "translate", "voice"]
STEP_STAGES = {"transcribe": ["extract", "clean", "asr", "asr2", "recitations", "speakers"], "proofread": ["proofread"],
               "translate": ["tone", "translate"]}


# Dub direction, chosen per video when it is added. A line keeps its source text in "ar" and the dubbed text in "en"
# whichever way it goes (the names date from Arabic -> English); for English -> Arabic, "ar" holds the English
# transcript and "en" the Arabic dub.


def direction(job: Job):
    d = job.data.get("direction") or "ar-en"
    return d if d in DIRECTIONS else "ar-en"


def for_direction(job: Job, s: Settings, *, validate_voices=True):
    """Route one shared project preset to a target without resetting voice controls.

    The source-specific Arabic analysis steps do not apply to English input. All
    other choices, including each speaker's engine, reference, speed and delivery,
    remain identical across targets. Unsupported engines fail instead of changing.
    Render/text-only work can skip engine validation because it does not voice audio.
    """
    import copy
    selected = direction(job)
    if validate_voices:
        validate_shared_voices(s.voices, [selected])
    s = copy.deepcopy(s)
    if render.audio_only(job):
        s.video_flex = False
        s.clean_audio = s.clean_reference = False  # the user supplied separated vocal/background stems
    source, target = direction_codes(selected)
    s.source_language = source
    s.voices = {speaker: {**voice, "lang": target} for speaker, voice in s.voices.items()}
    if source == "en":
        s.initial_prompt = ""
        if ":" in (s.whisper_model or ""):
            s.whisper_model = "large-v3"
        # keep_dhikr stays: Quran recited in an English video is played from the original (find_recitations).
        # guess_speakers stays too: speakers are told apart by voice (Nemotron), in any language; job
        # x_com_20261102-114559 (an anime story, several characters) came out all S1 with it switched off here.
        s.tashkeel = s.proofread_arabic = s.smart_blocks = False
    return s


def mark_step(job: Job, step, model):
    """Remember which model produced a step and when, so the UI can show it and flag later steps as out of date."""
    job.data.setdefault("steps", {})[step] = {"model": model, "at": datetime.datetime.now().isoformat(timespec="seconds")}
DUB_STAGES = [("tts", "Generate voices"), ("mix", "Build dubbed audio"), ("render", "Write output files and subtitles")]


def prepare_stages(s: Settings, job: Job = None):
    skip = set()
    if (job is not None and render.audio_only(job)) or not (s.clean_audio and pathlib.Path(s.cleaner_python).exists()):
        skip.add("clean")
    cap_kind = transcript_captions(job)[0] if job else None
    if cap_kind:
        s = copy.copy(s)
        s.whisper_model = f"captions:{cap_kind}"
    if not s.asr_second_pass or ":" in (s.whisper_model or ""):
        skip.add("asr2")
    if not s.guess_speakers:
        skip.add("speakers")
    if not s.keep_dhikr:
        skip.add("recitations")
    if not tone_ready(s):
        skip.add("tone")
    names = {"cohere": "Cohere", "nemo": "EgypTalk (NeMo)", "seamless": "Seamless", "audar": "Audar", "voxtral": "Voxtral",
             "fish": "Fish Audio", "captions": f"{cap_kind} captions"}
    asr = names.get((s.whisper_model or "").split(":")[0]) if ":" in (s.whisper_model or "") else f"Whisper {s.whisper_model}"
    return [(k, f"Transcribe ({asr})" if k == "asr" else label) for k, label in PREPARE_STAGES if k not in skip]


def prepare(job: Job, s: Settings, glossary=None, log=print, on_stage=_noop_stage):
    """Everything before the dub: transcribe, proofread (sentences, fixes, tashkeel), translate."""
    transcribe(job, s, log, on_stage)
    proofread(job, s, log, on_stage)
    translate_step(job, s, log, on_stage)


def translate_step(job: Job, s: Settings, log=print, on_stage=_noop_stage):
    hear_piece_tones(job, s, log, on_stage)
    translate(job, s, log=log, on_stage=on_stage)
    hear_tone(job, s, log, on_stage)


# ------------------------------------------------------------------ 1. transcribe
CLEANER = pathlib.Path(__file__).resolve().parent.parent / "services" / "clean_audio.py"


def mdx_background(job: Job, s: Settings, log=print):
    """Use the same MDX background model as deendub.com; old Bandit caches are not reused."""
    from .mdx import separate_background
    return separate_background(job, s, log)


def clean_audio(job: Job, s: Settings, log=print):
    """Soft clean-up before Whisper: Demucs turns background music and room noise down (not out), then a light
    hiss reduction. Writes work/audio16k.wav (Whisper) and work/audio24k.wav (voice and emotion samples).
    Returns False, leaving the caller to use the raw audio, if anything fails."""
    log(f"Cleaning the audio (background {s.clean_background_db:.0f} dB, gentle hiss reduction)…")
    mix, voice = job.path("work", "mix44.wav"), job.path("work", "voice44.wav")
    try:
        ffmpeg("-i", job.source, "-vn", "-ac", "2", "-ar", "44100", mix)
        flags = subprocess.CREATE_NO_WINDOW if hasattr(subprocess, "CREATE_NO_WINDOW") else 0
        p = subprocess.run([s.cleaner_python, str(CLEANER), str(mix), str(voice), "--keep-db", str(s.clean_background_db)],
                           capture_output=True, text=True, encoding="utf-8", errors="replace", creationflags=flags)
        if p.returncode != 0 or not voice.exists():
            raise RuntimeError((p.stderr or p.stdout or "no output")[-400:])
        af = "highpass=f=70,afftdn=nr=6:nf=-40"       # light: only the steady hiss Demucs leaves behind
        ffmpeg("-i", voice, "-af", af, "-ac", "1", "-ar", "16000", job.path("work", "audio16k.wav"))
        ffmpeg("-i", voice, "-af", af, "-ac", "1", "-ar", str(SR), job.path("work", "audio24k.wav"))
        mix.unlink(missing_ok=True)
        ensure_background(job, s, log)
        return True
    except Exception as e:  # noqa: BLE001
        log(f"  Couldn't clean the audio ({e}); using the original.")
        return False


def ensure_background(job: Job, s: Settings, log=print):
    """Separate video background only when requested (Put the background back, or Match the room, which measures the
    voice without it and puts the room sound under the dub); paired WAV inputs already have their stem."""
    if not (s.keep_background or getattr(s, "room_echo", False)) or render.audio_only(job):
        return
    mdx_background(job, s, log)


def invalidate_speaker_references(job: Job):
    """Source transcription can reassign S1/S2: discard only label-bound voice caches."""
    directory = job.dir.resolve()
    work = (directory / "work").resolve()
    if work.parent != directory:
        raise ValueError("The source reference cache is outside this project's work folder.")
    if not work.is_dir():
        return
    for pattern in ("speaker_clean_*.wav", "anchor_*.wav"):
        for candidate in work.glob(pattern):
            resolved = candidate.resolve()
            if resolved.parent == work and resolved.is_file():
                candidate.unlink()


def fish_transcribe(audio_path, s: Settings, language=None, model="transcribe-1-pro", log=print):
    """Fish Audio's paid recogniser, in the speech worker's /asr shape: one segment per run of words without a pause,
    each word {word, start, end}. The audio goes up as 48 kbps Opus (an hour is ~22 MB; the API takes up to 60 min).
    Billed by audio length: $0.36 per hour."""
    import time
    import requests
    from .engines import FISH_URL, fish_key
    key = fish_key(s)
    if not key:
        raise RuntimeError("Fish Audio transcription needs an API key (Settings → Services).")
    tmp = pathlib.Path(str(audio_path) + ".fish.ogg")
    ffmpeg("-i", audio_path, "-ac", 1, "-c:a", "libopus", "-b:a", "48k", tmp)
    data = {"ignore_timestamps": "false", "tag_audio_events": "false", "diarize": "false"}
    if language:
        data["language"] = language
    t0, last = time.time(), ""
    try:
        for k in range(3):
            try:
                with open(tmp, "rb") as f:
                    r = requests.post(f"{FISH_URL}/v1/asr", data=data, files={"audio": ("audio.ogg", f, "audio/ogg")},
                                      headers={"Authorization": f"Bearer {key}", "model": model}, timeout=1800)
            except requests.RequestException as e:
                last = str(e)
            else:
                if r.status_code < 400:
                    break
                last = f"{r.status_code} {r.text[:200]}"
                if r.status_code < 500:              # bad key, no credit, too long: retrying won't help
                    raise RuntimeError(f"Fish Audio transcription refused ({last})")
            log(f"  Fish Audio transcription failed ({last[:120]}); trying again")
            time.sleep(5 * (k + 1))
        else:
            raise RuntimeError(f"Fish Audio transcription failed ({last})")
    finally:
        tmp.unlink(missing_ok=True)
    d = r.json()
    segments = []
    for w in d.get("segments") or []:
        word = {"word": " " + w["text"].strip(), "start": float(w["start"]), "end": float(w["end"])}
        if segments and word["start"] - segments[-1]["end"] < s.pause_ms / 1000:
            segments[-1]["words"].append(word)
            segments[-1]["end"] = word["end"]
        else:
            segments.append({"start": word["start"], "end": word["end"], "words": [word]})
    for seg in segments:
        seg["text"] = "".join(w["word"] for w in seg["words"]).strip()
    if not segments and d.get("text"):               # no word timings this time: the whole text as one segment
        segments = [{"start": 0.0, "end": float(d.get("duration") or 0), "text": d["text"].strip(), "words": []}]
    return {"segments": segments, "language": d.get("language_code") or language, "fish_text": d.get("text", ""),
            "processing_seconds": round(time.time() - t0, 1)}


def asr(s: Settings, audio_path, language=None, beam_size=5, vad=True, word_timestamps=True, prompt="", model="", log=print):
    """The chosen recogniser: Fish Audio's API for "fish:<model>", else the speech worker."""
    if (model or "").startswith("fish:"):
        return fish_transcribe(audio_path, s, language, model.split(":", 1)[1], log=log)
    return SpeechWorker(s.speech_url).transcribe(audio_path, language, beam_size, vad, word_timestamps, prompt, model)


def transcribe(job: Job, s: Settings, log=print, on_stage=_noop_stage):
    free_local_llm(s)
    on_stage("extract")
    a16 = job.path("work", "audio16k.wav")
    raw16 = job.path("work", "audio16k_raw.wav")
    ffmpeg("-i", job.source, "-vn", "-ac", "1", "-ar", "16000", raw16)
    ffmpeg("-i", job.source, "-vn", "-ac", "1", "-ar", str(SR), job.path("work", "audio24k_raw.wav"))
    job.data["duration"] = duration_of(job.source)
    cleaned = False
    if s.clean_audio and not render.audio_only(job) and pathlib.Path(s.cleaner_python).exists():
        on_stage("clean")
        cleaned = clean_audio(job, s, log)
    job.data["audio_cleaned"] = cleaned
    invalidate_speaker_references(job)
    shutil.rmtree(job.path("work", "emo"), ignore_errors=True)     # emotion samples come from this audio
    job.path("work", "asr_words.json").unlink(missing_ok=True)     # so do the word timings
    if not cleaned:
        shutil.copyfile(raw16, a16)
        shutil.copyfile(job.path("work", "audio24k_raw.wav"), job.path("work", "audio24k.wav"))
    on_stage("asr")
    cap_kind, cap_path = transcript_captions(job)
    if job.data.get("transcript_source") in CAPTION_KINDS and not cap_path:
        log(f"  {CAPTION_KINDS[job.data['transcript_source']].capitalize()} aren't there; transcribing with "
            f"{s.whisper_model} instead")
    if cap_path:                                     # the video's own captions are the transcript
        s = copy.copy(s)
        s.whisper_model = f"captions:{cap_kind}"
    addon = ":" in (s.whisper_model or "")          # cohere:/nemo:/seamless:/fish: models (no second pass for those)
    fish = (s.whisper_model or "").startswith("fish:")   # word times, like Whisper: cut at the pauses found in the audio
    analysis = None
    if cap_path:
        log(f"Transcript from {CAPTION_KINDS[cap_kind]} ({cap_path.name})")
        r = captions_transcript(cap_path)
        r["language"] = s.source_language
        if r["word_times"]:      # their word times also serve the speaker turns (no Whisper run for word_times)
            job.path("work", "asr_words.json").write_text(json.dumps(r, ensure_ascii=False), encoding="utf-8")
        fish = r["word_times"]
    else:
        log(f"Transcribing with {s.whisper_model}…")
        worker = SpeechWorker(s.speech_url)
        if (s.whisper_model.startswith("cohere:") and s.guess_speakers and s.speaker_detector == "nemotron"
                and not s.free_vram_between_stages):
            try:
                if worker.health().get("parallel_analysis") is True:
                    log("Analysing the audio with Cohere, Whisper and Nemotron simultaneously…")
                    analysis = worker.analyze(a16, s.whisper_model, s.source_language, s.beam_size,
                                              s.vad_filter, s.initial_prompt)
            except Exception as error:
                log(f"  parallel analysis unavailable ({str(error)[:120]}); using the serial analysis steps")
        if analysis:
            r = analysis["asr"]
            if analysis.get("words"):
                job.path("work", "asr_words.json").write_text(json.dumps(analysis["words"], ensure_ascii=False), encoding="utf-8")
            timings = {name: {"seconds": result.get("processing_seconds"), **result.get("timings", {})}
                       for name in ("asr", "words", "diarization") if (result := analysis.get(name))}
            job.data["analysis_timings"] = {"parallel": True, "wall_seconds": analysis["wall_seconds"], "models": timings}
            job.path("work", "analysis_timings.json").write_text(json.dumps(job.data["analysis_timings"], indent=2), encoding="utf-8")
            log(f"  parallel audio analysis finished in {analysis['wall_seconds']:.1f}s")
            for warning in analysis.get("warnings", []):
                log(f"  {warning}; using the usual fallback")
        else:
            job.data.pop("analysis_timings", None)
            r = asr(s, a16, s.source_language, s.beam_size, s.vad_filter, prompt=s.initial_prompt, model=s.whisper_model, log=log)
    job.path("work", "asr.json").write_text(json.dumps(r, ensure_ascii=False, indent=1), encoding="utf-8")
    if s.asr_second_pass and not addon:
        on_stage("asr2")
        # On cleaned audio, the second pass listens to the untouched original: if cleaning ever smeared a word,
        # the two passes disagree there and the line is flagged.
        log("Second Whisper pass (beam 10, no silence skipping" + (", on the original audio" if cleaned else "")
            + ") to find uncertain words…")
        r2 = SpeechWorker(s.speech_url).transcribe(raw16 if cleaned else a16, s.source_language, max(10, s.beam_size),
                                                   False, model=s.whisper_model)
        job.path("work", "asr_pass2.json").write_text(json.dumps(r2, ensure_ascii=False, indent=1), encoding="utf-8")
    regions = None
    if not addon or fish:  # Whisper hides pauses inside its segments and word timings: find them in the audio
        try:
            regions = SpeechWorker(s.speech_url).vad(a16, s.pause_ms)
        except Exception as e:  # noqa: BLE001
            log(f"  pause detection failed ({e}); using Whisper's own segments")
    pieces = make_pieces(r["segments"], regions)
    job.data.pop("recitations", None)
    if s.keep_dhikr:          # before speakers, proofreading and translation: none of them needs to see a recitation
        on_stage("recitations")
        try:
            pieces, job.data["recitations"] = find_recitations(job, s, pieces, regions, a16, log)
        except Exception as e:  # noqa: BLE001 - the translator still marks dhikr in the lines, as before
            log(f"  recitation search failed ({e}); recitations stay in the lines")
    if s.free_vram_between_stages:
        SpeechWorker(s.speech_url).unload()
    if s.guess_speakers:
        on_stage("speakers")
    labels, words, fine = None, None, None
    if s.guess_speakers:
        # Finish the transcript and its timing before assigning voices. The
        # proofreader then sees words, times and speaker turns together.
        words = word_times(job, s, log)
        found = diarized_speakers(job, pieces, s, log, result=(analysis or {}).get("diarization")) if s.speaker_detector == "nemotron" else None
        by_text = found is None        # Nemotron needs no check from the text: 31/31 lines right on 115743 without it
        if found is None:
            found = voice_speakers(job, pieces, s, log)
        if found is not None:
            labels, turns, fine = found
            if words:
                if fine is not None:
                    pieces, labels = split_by_words(pieces, labels, fine, words, log)
                    pieces, labels = recover_overlap_turns(job, pieces, labels, fine, s, log)
                else:
                    pieces = [dict(p, words=_align_words(p, words)) for p in pieces]
                hints = {}
            else:                      # no word times: cut at the voice windows and transcribe each part again
                pieces, labels, hints = split_at_turns(job, pieces, labels, turns, s, log)
            if by_text and fine is not None and len(set(labels)) > 1:
                pieces, labels = check_speakers_text(job, pieces, labels, fine, s, log, hints)
        if labels is None:             # no voice fingerprints (engine missing): who speaks, judged from the text
            # from the text alone: the prompt is written for Arabic talks (a scholar and a questioner)
            labels = guess_speakers(pieces, s, log) if direction_codes(direction(job))[0] == "ar" else None
    elif s.asr_second_pass and s.whisper_model.startswith("cohere:"):
        # Sonnet compares the transcripts even when speaker detection is off.
        # Whisper is needed for that comparison; Nemotron is not.
        log("Getting the independent Whisper transcription for proofreading comparison…")
        words = word_times(job, s, log)
    if addon and not fish and not cap_path and words:
        from . import source_recovery
        for piece in pieces:
            if not piece.get("words"):
                piece["words"] = _align_words(piece, words)
        if s.asr_second_pass:
            pieces, labels = source_recovery.missing_speech(job, pieces, labels or ["S1"]*len(pieces), fine, words, s, log)
        if s.guess_speakers:
            pieces, labels = source_recovery.short_speaker_switches(job, pieces, labels, fine, s, log)
    for i, p in enumerate(pieces):
        p["speaker"] = labels[i] if labels and len(labels) == len(pieces) else "S1"
        if s.asr_second_pass and not addon:
            p["asr_diff"] = crosscheck.asr_disagreements({"ar_asr": p["text"], "start": p["start"], "end": p["end"]},
                                                         r2["segments"], pieces[i - 1]["text"] if i else "")
    job.data["pieces"] = pieces
    job.data.pop("blocks_edited", None)
    job.data["units"] = group_segments(pieces, s, [p["speaker"] for p in pieces])
    log(f"  {len(pieces)} pieces between pauses of {s.pause_ms} ms or more")
    if s.asr_second_pass and not addon:
        for i, u in enumerate(job.units):
            prev = job.units[i - 1]["ar_asr"] if i else ""
            u["asr_diff"] = crosscheck.asr_disagreements(u, r2["segments"], prev)
        log(f"  Whisper passes disagree on {sum(1 for u in job.units if u['asr_diff'])} line(s)")
    job.data["duration"] = duration_of(job.source)
    job.data["asr_model"] = s.whisper_model
    from . import align, tracks
    align.align_lines(job, s, log)           # where each word is said, and the lines' true edges
    tracks.remember_source(job)              # every dub language starts from these lines
    job.data["stage"] = "transcribed"
    job.data.pop("proofed_from_pieces", None)
    mark_step(job, "transcribe", s.whisper_model)
    job.save()
    log(f"{s.whisper_model}: {len(r['segments'])} segments -> {len(job.units)} lines "
        f"({r.get('processing_seconds', '?')} s, language {r.get('language')})")
    warm_voices(job, s, log)


def retranscribe_line(job: Job, s: Settings, line_id, model):
    """Transcribe just one line's stretch of audio with the chosen recogniser. The result is offered as an
    alternative on the line (ar_alts); nothing replaces the Arabic until the reviewer picks it."""
    u = next(x for x in job.units if x["id"] == line_id)
    clip = job.path("work", "line_clip.wav")
    src = job.path("work", "audio16k.wav")
    if not src.exists():
        ffmpeg("-i", job.source, "-vn", "-ac", "1", "-ar", "16000", src)
    ffmpeg("-i", src, "-ss", max(0.0, u["start"] - 0.2), "-to", u["end"] + 0.2, clip)
    r = asr(s, clip, s.source_language, s.beam_size, False, word_timestamps=False, prompt=s.initial_prompt, model=model)
    clip.unlink(missing_ok=True)
    text = " ".join(x["text"].strip() for x in r.get("segments", []) if x["text"].strip()) or r.get("text", "").strip()
    alts = [a for a in u.get("ar_alts", []) if a["model"] != model]
    if not alts:      # keep what the line said before, so it can be picked back
        alts.append({"model": job.data.get("asr_model") or "first transcript", "text": u["ar_asr"]})
    alts.append({"model": model, "text": text})
    u["ar_alts"] = alts
    job.save()
    return text


HALLUCINATIONS = {"موسيقى", "شكرا للمشاهدة", "اشتركوا في القناة", "ترجمة نانسي قنقر"}


SPEAKERS = """This is the Whisper transcript of an Arabic Islamic clip, one numbered segment per line.
Decide who speaks each segment. S1 = the main speaker (the scholar giving the talk). S2 = anyone else, such as a
questioner or host. Clues: a question addressed to «شيخنا» or «يا شيخ» is S2. After a question the scholar often
asks back a short clarifying question (often ending in «يعني؟», e.g. "in worldly matters, you mean?"); that is S1,
and the short answer that follows it is S2 again. Then the scholar's answer is S1.
Most clips have only S1; only use S2 when the text clearly shows a second person.
Return ONLY a JSON object mapping segment number to label, e.g. {"1": "S2", "2": "S1"}."""


def is_local(model):
    """A model served on this PC (llama-swap), as opposed to Claude / Gemini, which use no GPU here."""
    return not ChatLLM.is_cloud(model)


def warm_voices(job: Job, s: Settings, log=print):
    """Right after Transcribe, start the voice engines in the background and load Higgs's model with one short
    throwaway line, so voicing starts at once instead of waiting for them (server start + model load on line 1).
    Proofread and Translate only wait on Claude / Gemini meanwhile, and Higgs fits beside the recogniser (13.7 GB).
    Skipped when no speaker uses Higgs, or a local proofread / translation model will need the GPU first."""
    import threading
    engines_used = {(v or {}).get("engine") for v in (s.voices or {}).values()}
    if "higgs" not in engines_used or is_local(s.llm_model) or is_local(s.proof_model or s.llm_model):
        return
    if s.free_vram_between_stages:    # a small card (8 GB profiles): Higgs can't sit beside the recogniser
        return
    from . import engines

    def run():
        try:
            voice_source(job, s, log)             # the voice-only copy first, while the GPU has room
            engines.make_room_for("higgs", s.speech_url)
            url = engines.ensure_sidecar("higgs", s)
            ref = job.path("work", "warmup_ref.wav")
            p = next((x for x in job.data.get("pieces") or [] if x["end"] - x["start"] >= 2), None)
            a, b = (p["start"], min(p["end"], p["start"] + 6)) if p else (0.0, 4.0)
            sf.write(ref, original_slice(job, a, b), SR)
            _higgs(url, "Peace be upon you.", ref, (p or {}).get("text", ""), 1, tries=1)     # loads the model
            ref.unlink(missing_ok=True)
            engines.ensure_sidecar("chatterbox", s)          # the voice-match check runs there (CPU)
            log("  voice engine warmed up in the background")
        except Exception as e:  # noqa: BLE001 - only a head start; the dub starts the engines itself if needed
            log(f"  couldn't warm up the voice engine ({str(e)[:100]}); it starts when voicing begins")

    threading.Thread(target=run, daemon=True, name="warm-voices").start()


def gpu_for_llm(s: Settings, model, log=print):
    """The recogniser and Higgs stay loaded between steps and videos (no reloading each time). A local model needs
    that VRAM: free it first, and only then. Claude / Gemini run elsewhere and need nothing."""
    if not is_local(model):
        return
    from . import engines
    log(f"Freeing the GPU for {model}…")
    try:
        SpeechWorker(s.speech_url).unload()
    except Exception:  # noqa: BLE001 - nothing loaded / engine not running
        pass
    engines.unload_sidecars()


VOICE_WIN_S = 1.5          # voice fingerprints over windows this long ...
VOICE_HOP_S = 0.5          # ... every this many seconds
SPLIT_GAP = 0.09           # a group splits in two when each half is this much more alike inside than across
MIN_SPEAKER_S = 4.0        # ... and each half has this much speech, half of it sustained (2+ windows in a row in a piece)
MAX_SPEAKERS = 4
SHORT_PIECE_S = 0.6        # pieces this short (a quick "no") still get one fingerprint ...
SHORT_MARGIN = 0.05        # ... and join the voice it is this much closer to, else their neighbour's
FINE_WIN_S = 0.6           # turns inside a piece: windows this long ...
FINE_HOP_S = 0.2           # ... every this many seconds, each matched to the nearest voice ...
FINE_MARGIN = 0.04         # ... when it is this much closer to it than to any other ...
FINE_RUN = 3               # ... and a turn needs this many such windows in a row (a quick "no" is about 3)
MIN_TURN_S = 0.35          # each part of a cut piece is at least this long ("لا")
TURN_SNAP_S = 0.2          # the cut moves to the quietest moment this close to the turn


def _two_means(X, c):
    lab = np.zeros(len(X), int)
    for _ in range(25):
        lab = (X @ c[1] > X @ c[0]).astype(int)
        if lab.min() == lab.max():
            break
        c = [X[lab == m].mean(0) for m in (0, 1)]
        c = [x / (np.linalg.norm(x) + 1e-9) for x in c]
    return lab


def _sustained(lab, seg, m):
    """How many windows of label m sit next to another m window in the same piece. A single speaker's one-window
    shouts ("الغالب!" in job 20261021-002820) don't add up to a second voice; a real one talks for a while somewhere."""
    same = (seg[1:] == seg[:-1]) & (lab[1:] == m) & (lab[:-1] == m)
    run = np.zeros(len(lab), bool)
    run[1:] |= same
    run[:-1] |= same
    return int(run.sum())


def _best_split(X, seg, min_n):
    """The two-way split of unit vectors whose halves differ most: (gap, labels) or (None, None). Tries 2-means from
    the two least alike windows and from each of the 25 least typical ones, so a short second voice (a questioner's
    10 seconds against a sheikh's two minutes) is found too. gap = how much more alike each half is inside than
    across (the smaller of the two). seg = the piece each window belongs to."""
    S = X @ X.T
    mu = X.mean(0) / (np.linalg.norm(X.mean(0)) + 1e-9)
    i, j = np.unravel_index(np.argmin(S), S.shape)
    best = (None, None)
    for c in [[X[i], X[j]]] + [[mu, X[k]] for k in np.argsort(S.mean(1))[:25]]:
        sub = _smooth_labels(_two_means(X, c), seg)
        if min((sub == 0).sum(), (sub == 1).sum()) < min_n or min(_sustained(sub, seg, 0), _sustained(sub, seg, 1)) < min_n // 2:
            continue
        A, B = X[sub == 0], X[sub == 1]
        gap = float(min((A @ A.T).mean(), (B @ B.T).mean()) - (A @ B.T).mean())
        if best[0] is None or gap > best[0]:
            best = (gap, sub)
    return best


def _smooth_labels(lab, seg, k=2):
    """Each window takes the most common label among its 2k+1 neighbours in time within the same piece: one stray
    window isn't a turn. Not across pieces: in a quick question-and-answer every piece is a turn (job
    20261026-115743, Heraclius and Abu Sufyan: smoothing across pauses folded each one-window answer into the
    questions around it and hid the second voice)."""
    out = lab.copy()
    for t in range(len(lab)):
        a, b = max(0, t - k), t + k + 1
        nb = lab[a:b][seg[a:b] == seg[t]]
        v, n = np.unique(nb, return_counts=True)
        out[t] = v[np.argmax(n)]
    return out


def voice_groups(X, seg):
    """Speaker label per window (time order; seg = each window's piece). Starts as one speaker and splits a group in
    two while its halves are clearly different voices: SPLIT_GAP more alike inside than across, MIN_SPEAKER_S of
    sustained speech each. On 90 videos a single speaker's own variety (tone, shouting, recitation, music under the
    voice) gave gaps up to 0.089; two people 0.094-0.24."""
    lab, settled = np.zeros(len(X), int), set()
    while lab.max() + 1 < MAX_SPEAKERS:
        best = None
        for g in range(lab.max() + 1):
            if g in settled:
                continue
            idx = np.where(lab == g)[0]
            min_n = int(MIN_SPEAKER_S / VOICE_HOP_S)
            gap, sub = _best_split(X[idx], seg[idx], min_n) if len(idx) >= 2 * min_n else (None, None)
            if gap is None or gap < SPLIT_GAP:
                settled.add(g)
            elif best is None or gap > best[0]:
                best = (gap, g, idx[sub == 1])
        if not best:
            break
        lab[best[2]] = lab.max() + 1
        settled.discard(best[1])
    return _smooth_labels(lab, seg)


DIAR_MIN_TALK_S = 1.0      # a voice Nemotron hears for less than this in the whole video is noise (a cough, an echo)
DIAR_CLEAR = 0.5           # a frame belongs to a voice when it is this much more active than any other
DIAR_RUN_S = 0.3           # a turn inside a piece: this long in the other voice (a quick «لا»)


def diarized_speakers(job: Job, pieces, s: Settings, log=print, result=None):
    """Who speaks each piece, from NVIDIA Nemotron 3 Diarization (speech engine /diarize): per-frame activity of each
    voice over the whole video. It caught the host's quick questions between a guest's answers that the fingerprint
    windows merged into one voice (job youtube_com_20261030-154858: 3 voices in the first 30 s, voice_speakers 2).
    Returns (labels, turns, fine) like voice_speakers, with the frames' activities as fine["sim"], so split_by_words and
    check_speakers_text work on them unchanged; None if the engine can't run it (voice_speakers takes over)."""
    try:
        r = result if result is not None else SpeechWorker(s.speech_url).diarize(job.path("work", "audio16k.wav"))
    except Exception as e:  # noqa: BLE001
        log(f"  Nemotron speaker detection unavailable ({str(e)[:100]}); using voice fingerprints")
        return None
    P, hop = np.array(r["probs"], dtype=np.float32), float(r["hop"])
    if P.ndim != 2 or not P.shape[1]:
        log("  speakers (Nemotron): 1")
        return ["S1"] * len(pieces), {}, None
    talk = (P > 0.5).sum(0) * hop
    keep = [g for g in np.argsort(-talk) if talk[g] >= DIAR_MIN_TALK_S] or [int(np.argmax(talk))]
    P = P[:, keep]                                   # column k = S{k+1}, most talk first
    names = [f"S{k + 1}" for k in range(len(keep))]
    t = (np.arange(len(P)) + 0.5) * hop
    log(f"  speakers (Nemotron): {len(keep)} (" + ", ".join(f"{n} {talk[g]:.0f}s" for n, g in zip(names, keep))
        + f"; {r.get('processing_seconds', '?')} s)")
    labels, last = [], names[0]
    for p in pieces:
        m = (t >= p["start"]) & (t <= p["end"])
        if m.any() and P[m].max() > 0.1:
            last = names[int(np.argmax(P[m].mean(0)))]
        labels.append(last)
    if len(keep) == 1:
        return labels, {}, None
    turns = {}
    for i, p in enumerate(pieces):
        m = np.flatnonzero((t >= p["start"]) & (t <= p["end"]))
        runs = []                                    # [first frame time, last frame time, speaker]
        for k in m:
            top = np.sort(P[k])[-2:]
            if top[1] - top[0] < DIAR_CLEAR:
                continue
            sp = names[int(np.argmax(P[k]))]
            if runs and runs[-1][2] == sp:
                runs[-1][1] = t[k]
            else:
                runs.append([t[k], t[k], sp])
        runs = [x for x in runs if x[1] - x[0] + hop >= DIAR_RUN_S]
        merged = []
        for x in runs:
            if merged and merged[-1][2] == x[2]:
                merged[-1][1] = x[1]
            else:
                merged.append(x)
        if len(merged) > 1:
            labels[i] = merged[0][2]
            turns[i] = [(round(float(a[1] + b[0]) / 2, 2), b[2]) for a, b in zip(merged, merged[1:])]
    return labels, turns, {"names": names, "t": t, "sim": P, "source": "nemotron"}


def voice_speakers(job: Job, pieces, s: Settings, log=print):
    """Who speaks each piece, from the voice itself: voice fingerprints (Resemble VoiceEncoder, on the Chatterbox
    engine's CPU) over short windows every VOICE_HOP_S, grouped by voice_groups. Short windows catch a quick
    question and answer inside one piece, which a fingerprint of the whole piece blurs into one voice (job
    20261020-232523: host and guest, whole-piece fingerprints 0.85 alike). Each piece takes its windows' most common
    speaker; a very short piece (a quick "no") joins the voice its one fingerprint is clearly closer to, else takes
    its neighbour's. S1 speaks most. Returns None if it can't run. Checked on 90 videos: every single speaker stays
    one; 213424 (uncle / woman), 232523 (host / guest) and 115743 (Heraclius / Abu Sufyan) split."""
    import requests
    from . import engines
    wins, owner, short = [], [], set()
    for i, p in enumerate(pieces):
        t, end = p["start"], p["end"]
        if end - t < VOICE_WIN_S:
            if end - t >= SHORT_PIECE_S:
                if end - t < 0.8:
                    short.add(len(wins))       # too short to group voices by, fine to match one
                wins.append([t, end])
                owner.append(i)
            continue
        while t + VOICE_WIN_S <= end + 0.01:
            wins.append([round(t, 2), round(t + VOICE_WIN_S, 2)])
            owner.append(i)
            t += VOICE_HOP_S
    try:
        url = engines.ensure_sidecar("chatterbox", s)
        with open(job.path("work", "audio16k.wav"), "rb") as f:
            r = requests.post(f"{url}/embed-segments", files={"audio": f}, timeout=1800,
                              data={"segments": json.dumps(wins)})
        r.raise_for_status()
        embs = r.json()["embeddings"]
    except Exception as e:  # noqa: BLE001
        log(f"  voice-based speaker detection unavailable ({str(e)[:100]})")
        return None
    keep = [k for k, e in enumerate(embs) if e and k not in short]
    if not keep:
        return ["S1"] * len(pieces), {}
    X = np.array([embs[k] for k in keep], dtype=np.float32)
    lab = voice_groups(X, np.array([owner[k] for k in keep]))
    n = int(lab.max()) + 1
    if n > 1:
        cent = np.array([X[lab == g].mean(0) for g in range(n)])
        cent /= np.linalg.norm(cent, axis=1, keepdims=True) + 1e-9
        extra = []
        for k in sorted(short):
            if embs[k]:
                sim = cent @ np.array(embs[k], dtype=np.float32)
                if np.diff(np.sort(sim)[-2:])[0] >= SHORT_MARGIN:
                    extra.append((k, int(np.argmax(sim))))
        keep += [k for k, _ in extra]
        lab = np.concatenate([lab, np.array([g for _, g in extra], int)])
    talk = np.bincount(lab, minlength=n) * VOICE_HOP_S
    order = {v: r for r, v in enumerate(np.argsort(-talk))}
    votes = {}
    for k, v in zip(keep, lab):
        votes.setdefault(owner[k], []).append(order[int(v)])
    labels, last = [], None
    for i in range(len(pieces)):
        if i in votes:
            last = f"S{max(set(votes[i]), key=votes[i].count) + 1}"
        labels.append(last)
    first = next((x for x in labels if x), "S1")
    labels = [x or first for x in labels]
    log(f"  speakers by voice: {n} (" + ", ".join(f"S{order[v] + 1} {talk[v]:.0f}s" for v in np.argsort(-talk)) + ")")
    turns, fine = {}, None      # piece -> [(time, speaker from then on)] where the voice changes inside it
    if n > 1:
        try:
            turns, fine = _fine_turns(job, url, pieces, cent, [f"S{order[g] + 1}" for g in range(n)])
        except Exception as e:  # noqa: BLE001 - keep pieces whole
            log(f"  couldn't look for turns inside pieces ({str(e)[:100]})")
        for i, ts in turns.items():
            labels[i] = ts[0][1]
            turns[i] = ts[1:]
    return labels, turns, fine


def _fine_turns(job: Job, url, pieces, cent, names):
    """Where the voice changes inside a piece, once the voices are known: FINE_WIN_S windows every FINE_HOP_S, each
    matched to the nearest voice. The 1.5 s windows that find the voices are too coarse for a one-word answer said
    with no pause after the question (job 20261026-115743: «أيزيدون أم ينقصون؟ — يزيدون»; «قبل أن يقول ما قال؟ — لا»).
    Returns ({piece: [(start, first speaker), (time, speaker from then on), ...]} for pieces with a turn, the windows'
    scores {"names": [S1, ...], "t": [window middle], "sim": [[closeness to each voice]]} for check_speakers_text)."""
    import requests
    wins, owner = [], []
    for i, p in enumerate(pieces):
        t = p["start"]
        while t + FINE_WIN_S <= p["end"] + 0.01:
            wins.append([round(t, 2), round(t + FINE_WIN_S, 2)])
            owner.append(i)
            t += FINE_HOP_S
    with open(job.path("work", "audio16k.wav"), "rb") as f:
        r = requests.post(f"{url}/embed-segments", files={"audio": f}, timeout=1800, data={"segments": json.dumps(wins)})
    r.raise_for_status()
    by_piece, fine = {}, {"names": names, "t": [], "sim": []}
    for w, i, e in zip(wins, owner, r.json()["embeddings"]):
        sp = None
        if e:
            sim = cent @ np.array(e, dtype=np.float32)
            fine["t"].append(w[0] + FINE_WIN_S / 2)
            fine["sim"].append(sim)
            if np.diff(np.sort(sim)[-2:])[0] >= FINE_MARGIN:
                sp = names[int(np.argmax(sim))]
        by_piece.setdefault(i, []).append((w[0], sp))
    fine["t"], fine["sim"] = np.array(fine["t"]), np.array(fine["sim"])
    turns = {}
    for i, ws in by_piece.items():
        runs = []                                   # [first window start, last window start, speaker, count]
        for t, sp in ws:
            if sp and runs and runs[-1][2] == sp and t - runs[-1][1] < FINE_HOP_S * 1.5:
                runs[-1][1], runs[-1][3] = t, runs[-1][3] + 1
            elif sp:
                runs.append([t, t, sp, 1])
        edge = {k for k, x in enumerate(runs) if x[0] == ws[0][0] or x[1] == ws[-1][0]}
        merged = []                                 # a run that opens or closes the piece has a pause on one side
        for x in (x for k, x in enumerate(runs) if x[3] >= FINE_RUN - (k in edge)):
            if merged and merged[-1][2] == x[2]:
                merged[-1][1] = x[1]
            else:
                merged.append(x)
        if len(merged) > 1:
            turns[i] = [(pieces[i]["start"], merged[0][2])] + [
                (round((a[1] + b[0] + FINE_WIN_S) / 2, 2), b[2]) for a, b in zip(merged, merged[1:])]
    return turns, fine


SPEAKER_CHECK = """This is a clip with more than one speaker. A voice analysis has already said who speaks each
numbered piece ([S1], [S2], ...); the pieces were cut wherever someone paused. The voice analysis misses very short
replies said with no pause after a question, and now and then gives a short piece the wrong speaker.

Check the speakers against the meaning and fix only clear mistakes:
- One piece holding a question to the other person and that person's reply (often one word: لا، نعم، بلى، أجل, or a
  word repeated from the question): split the piece between them.
- One piece holding the end of one speaker's sentence and the start of the other's reply: split it.
- A short piece that clearly replies to the question before it, or clearly continues the same speaker's sentence,
  but carries the other speaker: relabel it.
A note like "voice: S2 from 1.4s" means the voice seems to change that far into the piece: split it there if the
words agree (a question ends and its reply begins about there). A note like "voice by word: قبل=? قال=? لا=S2" gives
the voice heard on each word (? = too close to call): a word that clearly sounds like another speaker, where the
meaning allows a reply there, is a strong sign to split before it; the ? words are for the meaning to decide. A question that runs on across a pause stays with
its asker («هل اتهمه أحد بالكذب؟» then «قبل أن يقول ما قال؟» is one question).
Change nothing else. Someone answering their own question (common in talks: «هل الأجر واحد؟ لا طبعاً») or quoting
someone is still one speaker. Use only the speakers already listed. When unsure, change nothing.

Return ONLY a JSON array of changes, [] if none. To relabel a whole piece: {"piece": <number>, "speaker": "S2"}.
To split one: {"piece": <number>, "parts": [{"text": "<its first words, copied exactly>", "speaker": "S1"},
{"text": "<the rest, copied exactly>", "speaker": "S2"}]}."""
SPEAKER_VETO = 0.02        # a text fix is dropped when the voice clearly says otherwise (this much closer to the other)


def _norm_words(text):
    """(word, comparable form) for each word: no tashkeel, punctuation or hamza differences, so the model's copy of a
    piece can be matched to its words."""
    out = []
    for w in text.split():
        n = re.sub(r"[ً-ْٰـ]|[^\w]|_", "", w)
        n = re.sub("[أإآ]", "ا", n).replace("ة", "ه").replace("ى", "ي")
        if n:
            out.append((w, n))
    return out


def _voice_lean(fine, a, b, sp, other):
    """How much closer the voice between a and b is to sp than to other (mean over the fine windows), None if no window
    sits there."""
    names, t = fine["names"], fine["t"]
    m = (t >= a) & (t <= b)
    if sp not in names or other not in names or not m.any():
        return None
    sim = fine["sim"][m]
    return float((sim[:, names.index(sp)] - sim[:, names.index(other)]).mean())


WORD_TURN_S = 0.3          # a turn inside a piece: words lasting this long ...
WORD_TURN_MARGIN = 0.08    # ... this much closer to one voice (a quick «لا»); longer stretches need FINE_MARGIN
WORD_LEAN = 0.02           # unclear words between turns go to the voice they lean to by this much, else a neighbour


def word_times(job: Job, s: Settings, log=print):
    """Where each word is said, from the speech engine's Whisper (word timestamps, no pause filter so a quick «لا»
    stays): [(start, end, comparable form)]. Only for clips with more than one voice: the recogniser (Cohere) cuts at
    pauses and gives no word times, so a question and a reply said with no pause share a piece and couldn't be cut
    between their words (job 20261026-115743: «قبل أن يقول ما قال؟ لا»). Cached in work/asr_words.json."""
    cache = job.path("work", "asr_words.json")
    if cache.exists():
        r = json.loads(cache.read_text(encoding="utf-8"))
    else:
        log("  word timings for the speaker turns (Whisper)…")
        try:
            r = SpeechWorker(s.speech_url).transcribe(job.path("work", "audio16k.wav"), s.source_language, 5, False, True,
                                                     model="large-v3")
        except Exception as e:  # noqa: BLE001 - cut by voice windows instead
            log(f"  word timings unavailable ({str(e)[:100]})")
            return None
        cache.write_text(json.dumps(r, ensure_ascii=False), encoding="utf-8")
    out = []
    for seg in r.get("segments") or []:
        for w in seg.get("words") or []:
            n = _norm_words(w.get("word", ""))
            if n:
                out.append((float(w["start"]), float(w["end"]), "".join(x for _, x in n)))
    return out or None


def _align_words(p, words):
    """The piece's own words (its recogniser's text) with times taken from the matching Whisper words; words Whisper
    heard differently get times spread between their matched neighbours by length."""
    mine = _norm_words(p["text"])
    if not mine:
        return []
    near = [w for w in words if w[1] > p["start"] - 0.5 and w[0] < p["end"] + 0.5]
    times = [None] * len(mine)
    sm = difflib.SequenceMatcher(None, [n for _, n in mine], [w[2] for w in near], autojunk=False)
    for a, b, size in sm.get_matching_blocks():
        for k in range(size):
            times[a + k] = (max(p["start"], near[b + k][0]), min(p["end"], near[b + k][1]))
    k = 0
    while k < len(mine):                       # fill the gaps between matched words
        if times[k] is not None:
            k += 1
            continue
        j = k
        while j < len(mine) and times[j] is None:
            j += 1
        lo = times[k - 1][1] if k else p["start"]
        hi = times[j][0] if j < len(mine) else p["end"]
        hi = max(hi, lo)
        size = sum(len(n) for _, n in mine[k:j])
        t = lo
        for m in range(k, j):
            d = (hi - lo) * len(mine[m][1]) / size
            times[m] = (t, t + d)
            t += d
        k = j
    for m in range(1, len(times)):             # keep them in order
        if times[m][0] < times[m - 1][1]:
            times[m] = (times[m - 1][1], max(times[m - 1][1], times[m][1]))
    return [{"word": w, "start": round(a, 3), "end": round(b, 3)} for (w, _), (a, b) in zip(mine, times)]


def _word_voices(fine, ws):
    """Each word's closeness to each voice: the fine windows centred on it (a short word borrows its neighbours')."""
    out = []
    for w in ws:
        m = (fine["t"] >= w["start"] - 0.1) & (fine["t"] <= w["end"] + 0.1)
        if not m.any():
            mid = (w["start"] + w["end"]) / 2
            m = np.abs(fine["t"] - mid) <= FINE_HOP_S
        out.append(fine["sim"][m].mean(0) if m.any() else None)
    return out


def split_by_words(pieces, labels, fine, words, log=print):
    """Cut pieces where the voice changes inside them, between words: a stretch of words clearly in another voice
    (WORD_TURN_S long and WORD_TURN_MARGIN closer, or 0.8 s and FINE_MARGIN) starts a part; unclear words around it go
    to the voice they lean to (WORD_LEAN), else stay with a neighbour. Each part keeps the recogniser's own words, so
    nothing is transcribed again. Every piece gets its word times in "words" for check_speakers_text."""
    names = fine["names"]
    out_p, out_l, cuts = [], [], 0
    for p, lab in zip(pieces, labels):
        ws = _align_words(p, words)
        p = dict(p, words=ws)
        sims = _word_voices(fine, ws) if ws else []
        who = [None] * len(ws)
        k = 0
        while k < len(ws):                     # strong runs: same nearest voice, each word FINE_MARGIN closer
            if sims[k] is None or np.diff(np.sort(sims[k])[-2:])[0] < FINE_MARGIN:
                k += 1
                continue
            g = int(np.argmax(sims[k]))
            j = k
            while (j < len(ws) and sims[j] is not None and int(np.argmax(sims[j])) == g
                   and np.diff(np.sort(sims[j])[-2:])[0] >= FINE_MARGIN):
                j += 1
            dur = ws[j - 1]["end"] - ws[k]["start"]
            marg = float(np.mean([np.diff(np.sort(sims[m])[-2:])[0] for m in range(k, j)]))
            if (dur >= WORD_TURN_S and marg >= WORD_TURN_MARGIN) or (dur >= 0.8 and marg >= FINE_MARGIN):
                for m in range(k, j):
                    who[m] = names[g]
            k = j
        if not any(who) or len({x for x in who if x}) == 1 and all(who) and who[0] == lab:
            out_p.append(p)
            out_l.append(lab)
            continue
        k = 0
        while k < len(ws):                     # the unclear stretches between them
            if who[k]:
                k += 1
                continue
            j = k
            while j < len(ws) and not who[j]:
                j += 1
            v = [sims[m] for m in range(k, j) if sims[m] is not None]
            fill = None
            if v and ws[j - 1]["end"] - ws[k]["start"] >= MIN_TURN_S:
                mv = np.mean(v, axis=0)
                if np.diff(np.sort(mv)[-2:])[0] >= WORD_LEAN:
                    fill = names[int(np.argmax(mv))]
            if fill is None:                   # too short or unclear: a neighbour's voice, the piece's own if it's one
                around = [x for x in (who[k - 1] if k else None, who[j] if j < len(ws) else None) if x]
                fill = lab if lab in around else around[0]
            for m in range(k, j):
                who[m] = fill
            k = j
        parts = []                             # [first word, last word, speaker]
        for m, sp in enumerate(who):
            if parts and parts[-1][2] == sp:
                parts[-1][1] = m
            else:
                parts.append([m, m, sp])
        merged = []                            # a part shorter than WORD_TURN_S joins its neighbour
        for a, b, sp in parts:
            if merged and ws[b]["end"] - ws[a]["start"] < WORD_TURN_S:
                merged[-1][1] = b
            elif merged and ws[merged[-1][1]]["end"] - ws[merged[-1][0]]["start"] < WORD_TURN_S:
                merged[-1][1:] = [b, sp]
            elif merged and merged[-1][2] == sp:
                merged[-1][1] = b
            else:
                merged.append([a, b, sp])
        if len(merged) == 1:
            out_p.append(p)
            out_l.append(merged[0][2])
            continue
        for n, (a, b, sp) in enumerate(merged):
            start = p["start"] if n == 0 else round((ws[a - 1]["end"] + ws[a]["start"]) / 2, 3)
            end = p["end"] if n == len(merged) - 1 else round((ws[b]["end"] + ws[b + 1]["start"]) / 2, 3)
            out_p.append({"start": start, "end": end, "text": " ".join(w["word"] for w in ws[a:b + 1]),
                          "words": ws[a:b + 1]})
            out_l.append(sp)
        cuts += len(merged) - 1
    for k, p in enumerate(out_p):
        p["id"] = k
    if cuts:
        log(f"  cut {cuts} piece(s) between words where the speaker changes")
    return out_p, out_l




def recover_overlap_turns(job, pieces, labels, fine, s, log=print):
    """Recover confident secondary voices that a dominant-voice argmax hides.

    Nemotron is multi-label: two high activities are evidence of overlap, not
    evidence that the smaller one should be discarded. Recognize short turns
    on their own audio and retain different foreground words during overlap.
    """
    if not fine or fine.get("source") != "nemotron" or len(fine["names"]) < 2:
        return pieces, labels
    P, times, names = fine["sim"], fine["t"], fine["names"]
    hop = float(np.median(np.diff(times))) if len(times) > 1 else 0.04
    spans = []
    for voice in range(1, len(names)):
        mask = P[:, voice] >= 0.95
        edges = np.flatnonzero(np.diff(np.r_[False, mask, False]))
        for a, b in zip(edges[::2], edges[1::2]):
            if (b - a) * hop < 0.30:
                continue
            other = np.delete(P[a:b], voice, axis=1)
            if not np.any(other >= 0.5):
                continue
            spans.append((max(0.0, float(times[a] - hop / 2)),
                          float(times[b - 1] + hop / 2), names[voice]))
    if not spans:
        return pieces, labels
    source = job.path("work", "audio16k.wav")
    if not source.exists():
        return pieces, labels
    source_hash = hashlib.sha256(source.read_bytes()).hexdigest()
    samples, sr = sf.read(source, dtype="float32")
    recovered = []
    for a, b, speaker in spans:
        key = hashlib.sha256(json.dumps(["overlap-v1", source_hash, s.whisper_model, speaker,
                                        round(a, 3), round(b, 3)]).encode()).hexdigest()[:20]
        cache = job.path("work", f"speaker-turn-{key}.json")
        if cache.exists():
            evidence = json.loads(cache.read_text(encoding="utf-8"))
        else:
            alternatives = []
            # A tiny crop can hallucinate a word; retain a padded second view
            # for the contextual proofreader rather than silently trusting it.
            for pad in ([0.04, 0.20] if b - a < 1.5 else [0.04]):
                clip = job.path("work", f"speaker-turn-{key}.wav")
                sf.write(clip, samples[int(max(0, a-pad)*sr):int((b+pad)*sr)], sr)
                try:
                    result = asr(s, clip, s.source_language, s.beam_size, False,
                                 word_timestamps=False, model=s.whisper_model, log=log)
                    text = " ".join(x["text"].strip() for x in result.get("segments", [])).strip()
                    if text and text not in HALLUCINATIONS:
                        alternatives.append(text)
                except Exception as error:
                    log(f"  overlap transcript unavailable: {type(error).__name__}")
                finally:
                    clip.unlink(missing_ok=True)
            evidence = {"start": round(a, 3), "end": round(b, 3), "speaker": speaker,
                        "alternatives": list(dict.fromkeys(alternatives)),
                        "model": s.whisper_model, "source_sha256": source_hash}
            cache.write_text(json.dumps(evidence, ensure_ascii=False), encoding="utf-8")
        if not evidence["alternatives"]:
            continue
        text = evidence["alternatives"][-1]
        tight = evidence["alternatives"][0]
        # Padding can pick up a word from the neighbouring speaker. When it
        # only adds a prefix/suffix to the tight reading, keep the tight turn.
        tight_words = [n for _, n in _norm_words(tight)]
        padded_words = [n for _, n in _norm_words(text)]
        if (len(padded_words) > len(tight_words) and
                (padded_words[:len(tight_words)] == tight_words or padded_words[-len(tight_words):] == tight_words)):
            text = tight
        evidence = dict(evidence)
        tokens = text.split()
        ws = [{"word": w, "start": a+(b-a)*k/len(tokens), "end": a+(b-a)*(k+1)/len(tokens)}
              for k, w in enumerate(tokens)]
        recovered.append({"start": round(a, 3), "end": round(b, 3), "text": text,
                          "words": ws, "speaker": speaker, "speaker_evidence": [evidence],
                          "word_timing": "estimated within Nemotron turn"})
    if not recovered:
        return pieces, labels
    out = []
    for piece, label in zip(pieces, labels):
        words = piece.get("words") or []
        if not words:
            out.append((piece, label))
            continue
        buckets = []
        for word in words:
            mid = (word["start"] + word["end"]) / 2
            event = next((r for r in recovered if r["start"] <= mid < r["end"]), None)
            if event:
                candidate = {n for _, n in _norm_words(event["text"])}
                same_word = any(n in candidate for _, n in _norm_words(word["word"]))
                if label == event["speaker"] or same_word:
                    continue
            # Split around each event even if different simultaneous speech is
            # retained, so the new speaker's interjection has its own context.
            region = sum(mid >= r["start"] for r in recovered) + sum(mid >= r["end"] for r in recovered)
            if buckets and buckets[-1][0] == region:
                buckets[-1][1].append(word)
            else:
                buckets.append((region, [word]))
        for _, ws in buckets:
            out.append((dict(piece, start=round(ws[0]["start"], 3), end=round(ws[-1]["end"], 3),
                             text=" ".join(w["word"].strip() for w in ws), words=ws), label))
    out += [(r, r["speaker"]) for r in recovered]
    out.sort(key=lambda item: (item[0]["start"], item[0]["end"]))
    for n, (piece, _) in enumerate(out, 1):
        piece["id"] = n
    job.data["speaker_overlap_evidence"] = [r["speaker_evidence"][0] for r in recovered]
    log(f"  recovered {len(recovered)} confident overlapping speaker turn(s)")
    return [p for p, _ in out], [label for _, label in out]


def _voice_note(p, lab, fine):
    """For the speaker check: "; voice by word: قبل=? ... لا=S2" when a word in the piece clearly sounds like another
    speaker (? = too close to call)."""
    ws = p.get("words") or []
    if len(ws) < 2 or not all("start" in w for w in ws):
        return ""
    marks = []
    for w, sim in zip(ws, _word_voices(fine, ws)):
        clear = sim is not None and np.diff(np.sort(sim)[-2:])[0] >= FINE_MARGIN
        marks.append(fine["names"][int(np.argmax(sim))] if clear else "?")
    if all(m in (lab, "?") for m in marks):
        return ""
    return "; voice by word: " + " ".join(f"{w['word']}={m}" for w, m in zip(ws, marks))


def check_speakers_text(job: Job, pieces, labels, fine, s: Settings, log=print, hints=None):
    """Read the speakers found by voice against the text (proof model): a question and its one-word answer said with no
    pause (job 20261026-115743: «هل قاتلتموه؟ نعم»), or a short reply given the asker's voice. The model proposes fixes;
    each is kept only if the voice doesn't clearly disagree (SPEAKER_VETO), and a split's time comes from the voice
    windows near the model's word boundary. Only runs when the voice found two or more speakers."""
    model = proof_model(s)
    names = sorted(set(labels))
    gpu_for_llm(s, model, log)
    llm = ChatLLM.for_settings(s)
    log(f"Checking the speakers against the text with {model}…")
    changes = []
    for k in range(0, len(pieces), 120):
        batch = range(k, min(len(pieces), k + 120))
        prev = range(max(0, k - 3), k)
        user = (("Previous pieces, for context only:\n" + "\n".join(f"[{labels[i]}] {pieces[i]['text']}" for i in prev)
                 + "\n\n") if prev else "") + f"Speakers: {', '.join(names)}\nPieces:\n" + "\n".join(
            f"{i + 1}. [{labels[i]}] {pieces[i]['text']}  ({pieces[i]['end'] - pieces[i]['start']:.1f}s"
            + "".join(f"; voice: {sp} from {t:.1f}s" for t, sp in (hints or {}).get(i, []))
            + _voice_note(pieces[i], labels[i], fine) + ")" for i in batch)
        try:
            changes += _ask_json(llm, model, SPEAKER_CHECK, user, job, s)
        except Exception as e:  # noqa: BLE001 - no model, no key, bad reply: the voice's speakers stand
            log(f"  speaker check failed ({str(e)[:80]}); keeping the voice's speakers")
            return pieces, labels
    out_p, out_l = [dict(p) for p in pieces], list(labels)
    split, relabelled, vetoed = {}, 0, 0
    for c in changes:
        try:
            i = int(c["piece"]) - 1
        except (KeyError, TypeError, ValueError):
            continue
        if not 0 <= i < len(pieces) or i in split:
            continue
        p = pieces[i]
        if "parts" not in c:
            sp = str(c.get("speaker", "")).upper()
            if sp not in names or sp == labels[i]:
                continue
            lean = _voice_lean(fine, p["start"], p["end"], sp, labels[i])
            if lean is not None and lean < -SPEAKER_VETO:
                vetoed += 1
                continue
            out_l[i] = sp
            relabelled += 1
            continue
        parts = [x for x in c.get("parts") or [] if isinstance(x, dict)]
        words = _norm_words(p["text"])
        got = [_norm_words(str(x.get("text", ""))) for x in parts]
        sps = [str(x.get("speaker", "")).upper() for x in parts]
        if (len(parts) < 2 or any(sp not in names for sp in sps) or any(not g for g in got)
                or [n for g in got for _, n in g] != [n for _, n in words]):
            continue
        cuts, n = [], 0                         # word index where each part starts
        for g in got:
            cuts.append(n)
            n += len(g)
        chars = np.cumsum([0] + [len(x) for _, x in words])
        dur = p["end"] - p["start"]
        bounds = [p["start"]]
        wt = p.get("words") or []
        if len(wt) == len(words) and all("start" in w for w in wt):   # word times: cut between the two words
            bounds += [round((wt[c - 1]["end"] + wt[c]["start"]) / 2, 3) for c in cuts[1:]]
        for j in range(len(bounds), len(parts)):
            est = p["start"] + dur * chars[cuts[j]] / chars[-1]
            lo = max(bounds[-1] + MIN_TURN_S, est - 0.6)
            hi = min(p["end"] - MIN_TURN_S, est + 0.6)
            if hi < lo:
                break
            nxt = p["start"] + dur * chars[cuts[j + 1]] / chars[-1] if j + 1 < len(parts) else p["end"]
            best, best_t = None, est if lo <= est <= hi else (lo + hi) / 2
            for t in np.arange(lo, hi + 0.01, 0.05):    # the voice decides where exactly between the words
                a = _voice_lean(fine, bounds[-1], t, sps[j - 1], sps[j])
                b = _voice_lean(fine, t, nxt, sps[j], sps[j - 1])
                if a is not None and b is not None and (best is None or a + b > best):
                    best, best_t = a + b, float(t)
            bounds.append(round(best_t, 3))
        bounds.append(p["end"])
        if len(bounds) != len(parts) + 1:
            continue
        leans = [_voice_lean(fine, bounds[j], bounds[j + 1], sps[j], sps[j - 1] if j else sps[1])
                 for j in range(len(parts))]
        if any(x is not None and x < -SPEAKER_VETO for x in leans):
            vetoed += 1
            continue
        split[i] = [{"start": bounds[j], "end": bounds[j + 1],
                     "words": wt[cuts[j]:cuts[j] + len(got[j])] if len(wt) == len(words) else [],
                     "text": " ".join(w for w, _ in words[cuts[j]:cuts[j] + len(got[j])])} for j in range(len(parts))], sps
    new_p, new_l = [], []
    for i, p in enumerate(out_p):
        if i in split:
            new_p += split[i][0]
            new_l += split[i][1]
        else:
            new_p.append(p)
            new_l.append(out_l[i])
    for k, p in enumerate(new_p):
        p["id"] = k
    log(f"  text check: {len(split)} piece(s) split, {relabelled} relabelled"
        + (f", {vetoed} change(s) dropped because the voice disagrees" if vetoed else ""))
    return new_p, new_l


def split_at_turns(job: Job, pieces, labels, turns, s: Settings, log=print):
    """Cut pieces where the voice changes inside them (a quick question and its answer with no pause between), at
    the quietest moment near the turn, and transcribe each part again so every piece has one speaker. Without this
    the question is dubbed in the answerer's voice (job 20261020-232523)."""
    if not turns:
        return pieces, labels, {}
    y, sr = sf.read(job.path("work", "audio16k.wav"), dtype="float32")
    if y.ndim > 1:
        y = y.mean(axis=1)
    hop = int(0.02 * sr)

    def quietest(t):
        a, b = int((t - TURN_SNAP_S) * sr), int((t + TURN_SNAP_S) * sr)
        seg = y[max(0, a):max(0, b)]
        if len(seg) < 3 * hop:
            return t
        e = np.convolve(seg ** 2, np.ones(hop) / hop, mode="valid")
        return max(0, a) / sr + int(np.argmin(e)) / sr

    sw = SpeechWorker(s.speech_url)
    out_p, out_l, cuts, hints = [], [], 0, {}   # hints: piece -> [(seconds in, speaker)] for turns not cut here
    for i, p in enumerate(pieces):
        if i not in turns:
            out_p.append(p)
            out_l.append(labels[i])
            continue
        bounds, who = [p["start"]], [labels[i]]
        for t, sp in turns[i]:
            t = quietest(t)
            if t - bounds[-1] >= MIN_TURN_S and p["end"] - t >= MIN_TURN_S:
                bounds.append(t)
                who.append(sp)
        bounds.append(p["end"])
        parts = []
        for k in range(len(who)):
            clip = job.path("work", f"turn_{i}_{k}.wav")
            sf.write(clip, y[int(bounds[k] * sr):int(bounds[k + 1] * sr)], sr)
            try:
                r = asr(s, clip, s.source_language, s.beam_size, False, prompt=s.initial_prompt, model=s.whisper_model, log=log)
                text = " ".join(x["text"].strip() for x in r.get("segments") or []).strip()
            except Exception as e:  # noqa: BLE001 - keep the piece whole
                log(f"  couldn't transcribe a turn inside {p['start']:.1f}s ({str(e)[:80]})")
                parts = None
                break
            finally:
                clip.unlink(missing_ok=True)
            parts.append({"start": round(bounds[k], 3), "end": round(bounds[k + 1], 3), "text": text, "words": []})
        if not parts or len(parts) < 2 or not all(x["text"] for x in parts):
            hints[len(out_p)] = [(round(t - p["start"], 1), sp) for t, sp in turns[i]]
            out_p.append(p)
            out_l.append(labels[i])
            continue
        cuts += len(parts) - 1
        out_p += parts
        out_l += who
    for k, p in enumerate(out_p):
        p["id"] = k
    if cuts:
        log(f"  cut {cuts} piece(s) where the speaker changes mid-piece")
    return out_p, out_l, hints


def guess_speakers(segments, s: Settings, log=print):
    """Text-based speaker turns (questioner vs scholar). The reviewer can correct the 'speaker' column."""
    segs = [x for x in segments if x["text"].strip() and x["text"].strip() not in HALLUCINATIONS]
    if len(segs) < 2:
        return None
    gpu_for_llm(s, s.llm_model, log)
    llm = ChatLLM.for_settings(s)
    log(f"Detecting speaker turns with {s.llm_model}…")
    try:
        numbered = "\n".join(f"{i}. {x['text'].strip()}" for i, x in enumerate(segs, 1))
        text = llm.chat(s.llm_model, SPEAKERS, numbered, 0.1)
        text = re.sub(r"<think>.*?</think>", "", text, flags=re.S)
        raw = first_json(text, "{")
    except Exception as e:  # noqa: BLE001
        log(f"  speaker detection failed ({e}); everything is S1")
        return None
    labels = [str(raw.get(str(i), "S1")).upper() if str(raw.get(str(i), "S1")).upper() in ("S1", "S2") else "S1"
              for i in range(1, len(segs) + 1)]
    n2 = labels.count("S2")
    log(f"  {n2} segment(s) assigned to a second speaker" if n2 else "  one speaker")
    return labels


def make_pieces(segments, regions=None):
    """The talk as pieces of speech between pauses: {id, start, end, text}.

    With speech regions from the audio (Whisper), each word goes to the region holding its midpoint, so every
    real pause becomes a piece boundary even when Whisper ran straight through it. Without them (Cohere,
    EgypTalk, Seamless already cut the audio at pauses), the recogniser's segments are the pieces."""
    segs = [x for x in segments if x["text"].strip() and x["text"].strip() not in HALLUCINATIONS]
    words = [w for x in segs for w in x.get("words") or [] if w.get("word", "").strip()]
    if regions and words:
        def region_of(w):
            mid = (w["start"] + w["end"]) / 2
            return min(range(len(regions)), key=lambda k: 0 if regions[k][0] <= mid <= regions[k][1]
                       else min(abs(mid - regions[k][0]), abs(mid - regions[k][1])))
        pieces = []
        for w in words:
            k = region_of(w)
            if pieces and pieces[-1]["_r"] == k and not w.get("turn"):     # turn: captions marked a new speaker
                pieces[-1]["text"] += " " + w["word"].strip()
                pieces[-1]["end"] = max(pieces[-1]["end"], w["end"])
            else:
                pieces.append({"_r": k, "start": max(regions[k][0], w["start"] - 0.1), "end": w["end"],
                               "text": w["word"].strip(), "words": []})
            pieces[-1]["words"].append(w)
        for p in pieces:
            p["end"] = min(regions[p.pop("_r")][1], p["end"] + 0.15)
    else:
        pieces = [{"start": x["start"], "end": x["end"], "text": x["text"].strip(), "words": list(x.get("words") or [])}
                  for x in segs]
    seg_starts = [x["start"] for x in segs]
    pieces = [q for p in pieces for q in _split_long(p, seg_starts)]
    for i, p in enumerate(pieces, 1):
        p["id"] = i
        p["start"], p["end"] = round(p["start"], 3), round(p["end"], 3)
    return pieces


MAX_PIECE_S = 8.0          # a piece longer than this (a speaker who never pauses) is split inside


def _split_long(p, seg_starts):
    """A piece longer than MAX_PIECE_S cut in two, again and again, at its best inside point: where the recogniser
    began a new segment (a sentence edge, usually), else at the widest gap between words; both halves >= 2 s.
    Fluent English often has no 300 ms pause in half a minute, which made one 30-second line."""
    ws = p.get("words") or []
    if p["end"] - p["start"] <= MAX_PIECE_S or len(ws) < 4:
        return [p]
    best, at = -1.0, None
    for k in range(1, len(ws)):
        if ws[k]["start"] - p["start"] < 2.0 or p["end"] - ws[k]["start"] < 2.0:
            continue
        gap = ws[k]["start"] - ws[k - 1]["end"]
        score = gap + (0.5 if any(abs(ws[k]["start"] - t) < 0.08 for t in seg_starts) else 0.0)
        if score > best:
            best, at = score, k
    if at is None:
        return [p]
    cut = (ws[at - 1]["end"] + ws[at]["start"]) / 2
    left = dict(p, end=cut, words=ws[:at], text=" ".join(w["word"].strip() for w in ws[:at]))
    right = dict(p, start=cut, words=ws[at:], text=" ".join(w["word"].strip() for w in ws[at:]))
    return _split_long(left, seg_starts) + _split_long(right, seg_starts)


REC_JOIN_S = 1.0          # recitations this close are one stretch of original audio
REC_GAP_S = 2.0           # English video: a stretch of speech this long with no English word is checked for Arabic


def _piece_of(p, ws):
    """A part of piece p made of the words ws (timed)."""
    return dict(p, start=max(p["start"], ws[0]["start"] - 0.1), end=min(p["end"], ws[-1]["end"] + 0.15),
                text=" ".join(w["word"].strip() for w in ws), words=ws)


def _cut_out(pieces, a, b):
    """The pieces with the stretch a..b taken out: a piece across it keeps only its words outside it."""
    out = []
    for p in pieces:
        if p["end"] <= a or p["start"] >= b:
            out.append(p)
            continue
        ws = p.get("words") or []
        before = [w for w in ws if (w["start"] + w["end"]) / 2 < a]
        after = [w for w in ws if (w["start"] + w["end"]) / 2 > b]
        if before:
            piece = _piece_of(p, before)
            piece["end"] = min(piece["end"], a)
            out.append(piece)
        if after:
            piece = _piece_of(p, after)
            piece["start"] = max(piece["start"], b)
            out.append(piece)
    return out


REC_VOICED_S = 1.5        # ... holding at least this much speech
REC_EDGE_S = 20.0         # how far before and after a recitation English Whisper may have "translated" more of it
REC_EDGE_RUN = 4          # Quran words in a row that move a recitation's edge there


def _arabic_words(job: Job, s: Settings, audio, a, b, word_timestamps):
    """Arabic Whisper on a..b of the audio: (text, [words on the video's clock])."""
    model = s.whisper_model if ":" not in (s.whisper_model or "") and not (s.whisper_model or "").endswith(".en") else "large-v3"
    clip = job.path("work", "recitation_check.wav")
    ffmpeg("-i", audio, "-ss", a, "-to", b, clip)
    try:
        r = SpeechWorker(s.speech_url).transcribe(clip, "ar", 5, False, word_timestamps, model=model)
    finally:
        clip.unlink(missing_ok=True)
    segs = r.get("segments") or []
    text = " ".join(x["text"].strip() for x in segs).strip() or (r.get("text") or "").strip()
    ws = [dict(w, start=w["start"] + a, end=w["end"] + a) for x in segs for w in x.get("words") or []
          if w.get("word", "").strip() and "start" in w]
    return text, ws


def _repeated_phrase(text):
    """True for a recogniser's loop: a phrase of 1-4 words making up the whole text, said at least twice."""
    ws = re.findall(r"[^\W\d_]+", (text or "").lower())
    for n in range(1, 5):
        if len(ws) >= 2 * n and len(ws) % n == 0 and ws == ws[:n] * (len(ws) // n):
            return True
    return False


def _arabic_in_english(job: Job, s: Settings, pieces, regions, audio, log):
    """Recitations in an English video. English Whisper leaves a recited verse out, or now and then writes an English
    meaning for it ("but endow us with this life" for إنما تقضي هذه الحياة الدنيا, job x_com_20261102-114559). So:
    each stretch of speech with no English word in it is heard again as Arabic and matched against the Quran; then
    REC_EDGE_S before and after each one found is heard as Arabic with word timings, and the recitation reaches back
    (and on) to where a run of Quran words still touches it."""
    from . import quran
    # What Whisper invents over a recitation doesn't count as English heard there: a phrase said again and again
    # ("Surah Al -Fatihah. Surah Al -Fatihah. ..." over 10:81, run 2 of job x_com_20261102-114559) or words it was
    # unsure of. A stretch is only taken out when its Arabic matches the Quran, so being generous here is safe.
    heard = sorted((w["start"], w["end"]) for p in pieces if not _repeated_phrase(p["text"])
                   for w in p.get("words") or [] if "start" in w and w.get("probability", 1) >= 0.35)
    if not heard:
        heard = [(0.0, 0.0)]
    edges = [0.0] + [t for w in heard for t in w] + [regions[-1][1] + 1]
    spans = []
    for k in range(0, len(edges) - 1, 2):            # the time between one English word and the next
        a, b = edges[k], edges[k + 1]
        if b - a < REC_GAP_S:
            continue
        inside = [(max(a, x), min(b, y)) for x, y in regions if y > a and x < b]
        if sum(y - x for x, y in inside) >= REC_VOICED_S:
            spans.append([inside[0][0], inside[-1][1]])
    found = []
    for a, b in spans:
        try:
            text, _ = _arabic_words(job, s, audio, a, b, False)
        except Exception as e:  # noqa: BLE001 - without the check, the stretch is left as it was
            log(f"  couldn't check {a:.1f}-{b:.1f}s for a recitation ({str(e)[:80]})")
            continue
        share, verse = quran.share(text)
        if share >= 0.5 or quran.runs(text.split()):
            found.append({"start": a, "end": b, "text": text, "verse": verse})
    for k, x in enumerate(found):
        lo = found[k - 1]["end"] if k else 0.0
        hi = found[k + 1]["start"] if k + 1 < len(found) else regions[-1][1]
        try:
            if x["start"] - lo > 1.0:
                text, ws = _arabic_words(job, s, audio, max(lo, x["start"] - REC_EDGE_S), x["start"], True)
                runs = [r for r in quran.runs([w["word"] for w in ws], REC_EDGE_RUN) if ws[r[1] - 1]["end"] >= x["start"] - 2.0]
                if runs:
                    i, j, _ = runs[-1]
                    x["start"] = min(x["start"], ws[i]["start"] - 0.1)
                    x["text"] = " ".join(w["word"].strip() for w in ws[i:j]) + " " + x["text"]
            if hi - x["end"] > 1.0:
                text, ws = _arabic_words(job, s, audio, x["end"], min(hi, x["end"] + REC_EDGE_S), True)
                runs = [r for r in quran.runs([w["word"] for w in ws], REC_EDGE_RUN) if ws[r[0]]["start"] <= x["end"] + 2.0]
                if runs:
                    i, j, _ = runs[0]
                    x["end"] = max(x["end"], ws[j - 1]["end"] + 0.15)
                    x["text"] += " " + " ".join(w["word"].strip() for w in ws[i:j])
        except Exception as e:  # noqa: BLE001 - the recitation keeps the edges found so far
            log(f"  couldn't check the edges of the recitation at {x['start']:.1f}s ({str(e)[:80]})")
    return found


def find_recitations(job: Job, s: Settings, pieces, regions, audio, log=print):
    """Quran recitation, found in the transcript before anything else works on it ("Recitation and dhikr" on): those
    stretches leave the lines, so they are not proofread, given tashkeel, translated or voiced, and the dub plays the
    original audio there. Returns (pieces without them, [{start, end, text, verse}]).

    Arabic videos: a piece mostly made of Quran (quran.WHOLE_SHARE) is a recitation; inside a longer piece with word
    timings, a run of quran.MIN_RUN Quran words is cut out. A verse quoted in the middle of a sentence without word
    timings stays in its line, for the translator to mark as dhikr as before.
    English videos: English Whisper writes nothing while an Arabic verse is recited (job x_com_20261102-114559 lost
    six, up to 35 s long), so stretches of speech with no English word are transcribed again as Arabic and matched."""
    from . import quran
    found = []
    if direction_codes(direction(job))[0] == "ar":
        out = []
        for p in pieces:
            ws = [w for w in p.get("words") or [] if w.get("word", "").strip() and "start" in w]
            share, verse = quran.share(p["text"])
            if share >= quran.WHOLE_SHARE:
                found.append({"start": p["start"], "end": p["end"], "text": p["text"], "verse": verse})
                continue
            runs = quran.runs([w["word"] for w in ws]) if ws else []
            k = 0
            for i, j, verse in runs:
                if ws[k:i]:
                    out.append(_piece_of(p, ws[k:i]))
                a = max(p["start"], ws[i]["start"] - 0.1, ws[i - 1]["end"] if i else 0)
                b = min(p["end"], ws[j - 1]["end"] + 0.15, ws[j]["start"] if j < len(ws) else 1e9)
                found.append({"start": a, "end": b, "text": " ".join(w["word"].strip() for w in ws[i:j]), "verse": verse})
                k = j
            if not runs:
                out.append(p)
            elif ws[k:]:
                out.append(_piece_of(p, ws[k:]))
        pieces = out
    elif regions:
        found = _arabic_in_english(job, s, pieces, regions, audio, log)
    found.sort(key=lambda x: x["start"])
    merged = []
    for x in found:
        if merged and x["start"] - merged[-1]["end"] < REC_JOIN_S:
            m = merged[-1]
            m["end"], m["text"] = max(m["end"], x["end"]), m["text"] + " " + x["text"]
            m["verse"] = m["verse"] or x["verse"]
        else:
            merged.append(dict(x))
    for x in merged:
        x["start"], x["end"] = round(x["start"], 3), round(x["end"], 3)
        found_at = quran.locate(x["text"])          # the verses recited, not the first verse holding their opening
        if found_at:
            x["verse"] = quran.reference(found_at)
        pieces = _cut_out(pieces, x["start"], x["end"])
    for i, p in enumerate(pieces, 1):
        p["id"] = i
    if merged:
        log(f"  {len(merged)} Quran recitation(s) left in the original audio: "
            + ", ".join(f"{x['start']:.0f}-{x['end']:.0f}s" + (f" ({x['verse']})" if x["verse"] else "") for x in merged))
    return pieces, merged


def _end_sentence(t):
    t = t.rstrip()
    return t if not t or t[-1] in ".!?؟!…»\"" else t + "."


def group_segments(segments, s: Settings, labels=None):
    """Merge pieces into lines: a line ends at a long pause, a speaker change, or when it gets too long. Every
    pause inside a line is marked with "." and every line ends with one, so the sentence breaks show in the Arabic."""
    segs = [x for x in segments if x["text"].strip() and x["text"].strip() not in HALLUCINATIONS]
    labels = labels if labels and len(labels) == len(segs) else ["S1"] * len(segs)
    units, cur = [], None
    for i, seg in enumerate(segs):
        if cur is None:
            cur = {"start": seg["start"], "end": seg["end"], "ar": seg["text"].strip(), "words": list(seg.get("words", [])),
                   "speaker": labels[i], "segs": [], "speaker_evidence": list(seg.get("speaker_evidence", []))}
        else:
            paused = seg["start"] - cur["end"] >= s.pause_ms / 1000 - 0.02
            cur["ar"] = (_end_sentence(cur["ar"]) if paused else cur["ar"]) + " " + seg["text"].strip()
            cur["end"] = max(cur["end"], seg["end"])
            cur["words"] += seg.get("words", [])
            cur["speaker_evidence"] += seg.get("speaker_evidence", [])
        cur["segs"].append([round(seg["start"], 2), round(seg["end"], 2), seg["text"].strip()])
        nxt = segs[i + 1] if i + 1 < len(segs) else None
        pause = (nxt["start"] - seg["end"]) if nxt else 99
        length = cur["end"] - cur["start"]
        too_short = length < 1.5 and pause < 1.2          # e.g. a lone «ووجدت»: join it to what follows
        turn = nxt is not None and labels[i + 1] != cur["speaker"]
        if turn or not too_short and (pause >= s.min_pause_split or length >= s.max_line_seconds or
                              (nxt and nxt["end"] - cur["start"] > s.max_line_seconds)):
            units.append(cur)
            cur = None
    out = []
    for n, u in enumerate(units, 1):
        low = [w["word"].strip() for w in u.pop("words") if w.get("probability", 1) < 0.5]
        ar = _end_sentence(u["ar"])
        out.append({"id": n, "start": round(u["start"], 2), "end": round(u["end"], 2), "speaker": u["speaker"],
                    "ar": ar, "ar_asr": ar, "en": "", "low_conf": low, "warnings": [], "segs": u["segs"],
                    "speaker_evidence": u.get("speaker_evidence", [])})
    return out


def _renumber(job: Job):
    for n, u in enumerate(job.units, 1):
        u["id"] = n


def split_line(job: Job, line_id):
    """Split a line in two at the Whisper segment boundary nearest its middle. Returns the two new ids."""
    i = next(k for k, u in enumerate(job.units) if u["id"] == line_id)
    u = job.units[i]
    segs = u.get("segs") or []
    if len(segs) < 2:
        raise ValueError(f"line {line_id} is a single Whisper segment and can't be split further")
    mid = (u["start"] + u["end"]) / 2
    cut = min(range(1, len(segs)), key=lambda k: abs(segs[k][0] - mid))
    a, b = segs[:cut], segs[cut:]
    first = dict(u, end=a[-1][1], ar=" ".join(x[2] for x in a), ar_asr=" ".join(x[2] for x in a), en="", segs=a,
                 en_alt="", ar_suggest=[], asr_diff=[], tts=None)
    second = dict(u, start=b[0][0], ar=" ".join(x[2] for x in b), ar_asr=" ".join(x[2] for x in b), en="", segs=b,
                  en_alt="", ar_suggest=[], asr_diff=[], tts=None)
    from . import align
    align.drop_words(first)             # aligned again for their own text the next time
    align.drop_words(second)
    job.units[i:i + 1] = [first, second]
    job.data["blocks_edited"] = True
    _renumber(job)
    job.save()
    return {i + 1, i + 2}


def merge_with_next(job: Job, line_id):
    """Join a line with the one after it (keeps the first line's speaker). Returns the merged line's id."""
    i = next(k for k, u in enumerate(job.units) if u["id"] == line_id)
    if i + 1 >= len(job.units):
        raise ValueError("that is the last line")
    a, b = job.units[i], job.units[i + 1]
    merged = dict(a, end=b["end"], ar=f"{a['ar']} {b['ar']}", ar_asr=f"{a['ar_asr']} {b['ar_asr']}",
                  en=f"{a['en']} {b['en']}".strip(), en_alt="", segs=joined_segs(a, b),
                  ar_suggest=(a.get("ar_suggest") or []) + (b.get("ar_suggest") or []),
                  asr_diff=(a.get("asr_diff") or []) + (b.get("asr_diff") or []), tts=None)
    from . import align
    align.set_words(merged, (a["words"] + b["words"]) if align.has_words(a) and align.has_words(b) else None)
    job.units[i:i + 2] = [merged]
    job.data["blocks_edited"] = True
    _renumber(job)
    job.save()
    return {i + 1}


# ------------------------------------------------------------------ 2. edit + translate (one model call)
# The one translation prompt (Settings → Translation prompt). The app adds the task-specific part after it:
# grouping the pauses into sentences (new videos) or one English line per existing line (reshaped lines).
PROMPT = """You translate a short Islamic video for an English dub. The input is a speech-recognition transcript of
the speaker's Arabic, which may be colloquial dialect (for example Egyptian). [S1] is the scholar, [S2] a
questioner. Read the whole talk first.

- Translate faithfully and completely: the speaker's exact meaning, tone and point of view. Do not add,
  soften, explain or summarise. Keep every negation and prohibition.
- Speak as the speaker speaks: natural, spoken English in the same register (casual dialect stays conversational).
- Keep retained Arabic words, Islamic terms and names in Arabic script with full harakat.
- The transcript is accurate: translate it as written.
- Write only the words to be spoken: no tags, labels or stage directions.
- "en" becomes the subtitles. Any "say" variant must keep the whole English sentence and the same vocalised
  Arabic items. Leave "say" empty when the displayed text already suffices."""

EN_AR_PROMPT = """You translate a short English Islamic video into Arabic for an Arabic dub. The input is a speech-recognition
transcript of the speaker's English. Read the whole talk first.

- Translate faithfully and completely into natural, clear Modern Standard Arabic, as a speaker says it aloud: the
  speaker's exact meaning, tone and point of view. Do not add, soften, explain or summarise. Keep every negation.
- A Quran verse quoted in English becomes the verse's exact Arabic text; a hadith or dua, its known Arabic wording when
  you are certain of it. Names take their Arabic form (Moses -> موسى, Abraham -> إبراهيم, Mecca -> مكة).
- Write only the words to be spoken: no tags, labels or notes.
- "ar" is the Arabic as it is normally written (it becomes the subtitles). "say" is the same Arabic with FULL tashkeel,
  every letter voweled, because a text-to-speech voice reads it.

The numbered lines are consecutive pieces of one talk; a sentence can run across lines. Translate each line.
Return ONLY a JSON array: [{"id": <id>, "ar": "<Arabic>", "say": "<the same Arabic with full tashkeel>"}]"""

TASK_LINES = """The numbered lines are consecutive pieces of one talk; a sentence can run across lines. Translate each line.

Each line is voiced as a separate take, so end every line's English at a natural pause: the end of a sentence or of a
clause. Never end a line on a dangling word (O, and, or, but, so, of, the, to, that, which, then): move it to the start
of the next line. A phrase that runs across two lines (a call like "O Most Loving", a name with its title) goes whole
into one of them. Keep the meaning in the line where it is said; only these small words move.

When the speaker means remembering Allah as a practice (ذكر الله، الذكر، الأذكار، اذكروا الله، يذكرون الله), keep the
Arabic term ذِكْر rather than "remembrance" or "remember"; the religious practice differs from ordinary remembering.
Ordinary remembering (a person, an event, a promise) stays "remember". Write retained Arabic items in Arabic script
with full harakat, including ذِكْر. The optional "say" text must contain the whole English sentence and the same
vocalised Arabic items; leave it empty when "en" already suffices.

Return ONLY a JSON array: [{"id": <id>, "en": "<English with vocalised Arabic items>", "say": "<optional complete speech text>"}]"""

# English lines carry a word budget for the time the speaker takes (FIRST_WPS), so most fit on the first voicing and
# fit_lengths has little to shorten and voice again.
BUDGET_TASK = """

Each line ends with (~N words): about how many English words fit in the time the speaker takes to say it. The English
is dubbed over him, so aim for that length (within 15%): drop filler and repetition when the Arabic is wordy, and
follow his phrasing more closely when it is terse. The meaning always comes first: never drop a negation, a
prohibition, an oath, a name or a glossary term to meet the count, and never add anything that is not in the Arabic."""
FIRST_WPS = 3.2   # Higgs English, words per second of the speaker's time. Over 3,075 voiced lines (130 jobs, median
                  # take 3.4 w/s, range 2.6-4.3 by speaker) a first translation at 3.2 left the fewest lines to redo;
                  # the speaker's Arabic pace barely predicts the English pace (r = 0.26 per line).

# Added to the task when "Recitation in the speaker's own voice" is on (Settings.keep_dhikr): the dub plays the speaker's own Arabic
# for these formulas (cut from the original by word timings) and the subtitles show the meaning.
DHIKR_TASK = """

Dhikr stays in Arabic. When the speaker recites or teaches a fixed formula of remembrance (tasbeeh, tahmeed,
tahleel, takbeer, istighfar, hawqala, a dua, or a Quran verse he recites), it is NOT voiced in English: the speaker's own
Arabic is played there. Write each such formula in "en", where it is said, as {{<the Arabic words exactly as they
appear in the line>|<their English meaning>}}, for example:
  Whoever says {{لا إله إلا الله والله أكبر|There is no god but Allah, and Allah is the Greatest}}, ...
Only the formula goes inside the braces, never the narration around it ("he said", "whoever says", "these five",
"one hundred times in a day"): {{...}} starts at the formula's first word, e.g.
  Whoever says one hundred times in a day: {{لا إله إلا الله وحده لا شريك له|There is no god but Allah alone, without partner}}
A formula split across two lines is marked in each line for the words that line has. Honorifics after a name
(صلى الله عليه وسلم, رضي الله عنه) are not dhikr: translate them as usual. Copy the same {{...}} into "say".
Translate ALL narration before and after each formula in that SAME numbered line. A line containing a verse
can also contain ordinary speech after it: keep that speech after the closing braces, never move it to another line."""


# Arabic -> French. The reply keeps the field name "en" for the dubbed text (as English -> Arabic keeps "ar"/"en"),
# so the rest of the app is unchanged.
FR_PROMPT = """You translate a short Islamic video for a French dub. The input is a speech-recognition transcript of
the speaker's Arabic, which may be colloquial dialect (for example Egyptian). [S1], [S2] … are the speakers. Read the
whole talk first.

- Translate faithfully and completely into natural, spoken French: the speaker's exact meaning, tone and point of
  view. Do not add, soften, explain or summarise. Keep every negation and prohibition.
- Speak as the speaker speaks, in the same register (casual dialect stays conversational). Use "vous" or "tu" as the
  speaker addresses his audience.
- Use natural French for narration and translated honorifics, such as le Prophète (paix et bénédictions sur lui).
  Retained Arabic words, Islamic terms and names use
  Arabic script with full harakat, following the Arabic spelling rule below.
- The transcript is accurate: translate it as written.
- Write only the words to be spoken: no tags, labels or stage directions."""

TASK_LINES_FR = """The numbered lines are consecutive pieces of one talk; a sentence can run across lines. Translate each line.

Each line is voiced as a separate take, so end every line's French at a natural pause: the end of a sentence or of a
clause. Never end a line on a dangling word (ô, et, ou, mais, donc, de, le, la, les, à, que, qui): move it to the start
of the next line. A phrase that runs across two lines (a call like "Ô Toi le Très-Aimant", a name with its title) goes
whole into one of them. Keep the meaning in the line where it is said; only these small words move.

When the speaker means remembering Allah as a practice (ذكر الله، الذكر، الأذكار، اذكروا الله، يذكرون الله), use the
Arabic term ذِكْر. Ordinary remembering stays "se souvenir".

Write retained Arabic words, names and terms in Arabic script with full harakat. The optional "say" text must
contain the whole French sentence and the same vocalised Arabic items; leave it empty when "en" already suffices.

Return ONLY a JSON array: [{"id": <id>, "en": "<French with vocalised Arabic items>", "say": "<optional complete speech text>"}]"""

HONORIFICS_TRANSLATED = """Honorifics after a name
(صلى الله عليه وسلم, رضي الله عنه) are not dhikr: translate them as usual."""
# Settings.keep_honorifics: the short formulas every Muslim knows play in the speaker's own Arabic, like dhikr. A lead-in
# such as «قال تعالى:» before a verse was voiced "As He said, Exalted:" in 0.9 s at 1.5x, then the Arabic came at its
# own pace (job youtube_com_20261105-223406 lines 27, 34, 146); "He said," then the original تعالى and the verse
# runs on in one voice.
HONORIFICS_KEPT = """Honorifics and short
glorifications that every Muslim knows also stay in the speaker's Arabic: after Allah's name or a pronoun for Him
(تعالى, سبحانه وتعالى, سبحانه, عز وجل, جل جلاله, تبارك وتعالى, جل وعلا), after the Prophet's name or title
(صلى الله عليه وسلم, عليه الصلاة والسلام, عليه السلام) and after a Companion or a scholar (رضي الله عنه / عنها /
عنهم / عنهما, رحمه الله). The word said right before the honorific goes inside the braces with it when it is the
name or title it honours (الله, ربنا, هو, الخالق, النبي, رسول الله, عمر …) or the verb that introduces a verse
(قال, قوله, يقول, كقوله): the speaker says them in one breath, so they stay together in his voice and the English
does not say that word again. This one word is the only exception to "only the formula goes inside the braces";
the narration around it stays in English (Quran words he quotes stay in Arabic script, as the retained-Arabic rule
says):
  «قال تعالى:» -> "{{قال تعالى|He, the Exalted, said}}:"
  «فقوله سبحانه وتعالى:» -> "So {{قوله سبحانه وتعالى|His saying, glorified and exalted is He}}:"
  «أن الله سبحانه وتعالى يعلم» -> "that {{الله سبحانه وتعالى|Allah, glorified and exalted,}} knows"
  «قال رسول الله صلى الله عليه وسلم» -> "{{رسول الله صلى الله عليه وسلم|The Messenger of Allah, peace be upon him,}} said"
Do not also write the name or the honorific in English outside the braces.
Keep the English in the speaker's order around the braces: what he says before the Arabic goes before them, what he
says after it goes after. Arabic often puts the verb before the name («اختاره الله»), so that verb's meaning goes before
the braces: «في الوقت الذي اختاره الله سبحانه وتعالى» -> "at the time chosen by {{الله سبحانه وتعالى|Allah, glorified
and exalted}}", never "at the time that {{الله سبحانه وتعالى|Allah, glorified and exalted}} chose"."""
# The name / verb goes in with the honorific (job youtube_com_20261105-223406, Cohere audit of the render): «الله» and
# «سبحانه», «قال» and «تعالى» are said with no pause between them, so a cut there either kept «الله» after the English
# "Allah" (said twice) or clipped «تعالى»; the recogniser could not judge it either, it hears «الله سبحانه وتعالى» in
# 0.4 s. Before the name there is nearly always a pause to cut in.


def dhikr_task(s: Settings):
    """The dhikr rules for the English (and, translated, the French) prompt, with honorifics kept or translated."""
    keep = getattr(s, "keep_honorifics", True)
    return DHIKR_TASK.replace(HONORIFICS_TRANSLATED, HONORIFICS_KEPT) if keep else DHIKR_TASK


def _dhikr_task_fr(task):
    """The dhikr rules for the French prompt."""
    return task.replace("voiced in English", "voiced in French").replace("<their English meaning>", "<their meaning in French>") \
    .replace("|There is no god but Allah, and Allah is the Greatest}}", "|Il n'y a de divinité qu'Allah, et Allah est le plus Grand}}") \
    .replace("Whoever says {{", "Quiconque dit {{").replace('("he said", "whoever says", "these five")', '("il a dit", "quiconque dit", "ces cinq")')


DHIKR_TASK_FR = _dhikr_task_fr(DHIKR_TASK)


def target_translation_prompt(target, keep_dhikr=False, style_notes="", keep_honorifics=False):
    """New target languages share one faithful translation contract and stable JSON fields."""
    name = "Brazilian Portuguese" if target == "pt" else LANGUAGES[target]["name"]
    script = ("Write natural Urdu in its Urdu Arabic script, never Roman Urdu. Keep names and established Islamic "
              "terms in their normal Urdu forms, including اللہ، ذکر، حدیث، سنت، دعا، قرآن. The optional say field "
              "must contain the same Urdu words and script; do not replace them with Latin phonetics."
              if target == "ur" else
              "Write Simplified Chinese (Mandarin, mainland usage), never Pinyin or Traditional characters. Use the "
              "established terms of Chinese Muslims: 真主 (Allah), 先知 / 使者, 愿主福安之 after the Prophet's name, "
              "愿主喜悦他 for a Companion, 古兰经, 圣训, 圣行 (Sunnah), 杜阿 (dua), 记主 (dhikr), 礼拜 (salah). Names take "
              "their usual Chinese Muslim forms (穆罕默德, 欧麦尔, 阿伊莎, 布哈里, 穆斯林). Use Chinese punctuation. The "
              "optional say field must contain the same Chinese words."
              if target == "zh" else
              "Write Bosnian in the Latin script, ijekavian, as Bosniak Muslims speak it. Use the established "
              "Bosnian Islamic terms: Allah, Poslanik / Allahov Poslanik, s.a.v.s. after the Prophet's name, r.a. "
              "after a Companion's, Kur'an, hadis, sunnet, dova, zikr, namaz, abdest, ezan, džamija. Names take their "
              "usual Bosnian forms (Muhammed, Omer, Aiša, Ebu Bekr, Buhari, Muslim). The optional say field must keep "
              "the same Bosnian words."
              if target == "bs" else
              "Use normal target-language spelling and accents. Preserve Allah and Islamic practice terms such as "
              "dhikr, salah, hadith, Sunnah and dua when that is what the speaker says; do not flatten dhikr into "
              "ordinary remembering. Ordinary remembering stays the ordinary verb in the target language. Use "
              "established target-language forms for names. The optional say field may adjust pronunciation of "
              "names only; it must keep the same translated words and meaning, not switch language.")
    scripts = {
        "bn": "Bangla (Bengali) in Bengali script, using Bangladeshi standard usage",
        "hi": "Hindi in Devanagari script, never Roman Hindi or Urdu script",
        "id": "standard Indonesian in Latin script, distinct from Malay",
        "it": "Italian in Latin script",
        "ja": "Japanese in natural kanji and kana, never romaji",
        "ko": "Korean in Hangul, never romanized Korean",
        "ms": "standard Malaysian Malay in Rumi (Latin) script, distinct from Indonesian",
        "no": "Norwegian Bokmål, not Nynorsk, Danish or Swedish",
        "fa": "Iranian Persian in Persian Arabic script, never Latin transliteration or Arabic translation",
        "ru": "Russian in Cyrillic script, never Latin transliteration",
        "sw": "standard Swahili in Latin script, using established East African Islamic terminology",
        "th": "Thai in Thai script, never Latin transliteration",
        "tr": "Turkish in its modern Latin alphabet, including its dotted and dotless i",
    }
    if target in scripts:
        script = "Write " + scripts[target] + ". " + script
    prompt = f"""Translate this Arabic Islamic talk into natural spoken {name} for a dub.
Read the entire talk for context. Translate every numbered line faithfully, retaining the speaker's point of view,
register, every negation, warning, condition and quoted attribution. Do not add rulings, explanations or claims,
soften the meaning, summarize, or invent Quran/hadith wording. Translate the supplied transcript as written.
{script}
End lines at natural clause boundaries; do not leave a dangling conjunction or article. Keep the meaning in the
line where it is spoken. Write only spoken words, without stage directions or speaker labels.
Return ONLY a JSON array: [{{"id": <id>, "en": "<the {name} translation>", "say": "<optional same-language speech text>"}}].
The field name en is a storage key: its content MUST be {name}, never English."""
    if keep_dhikr:
        prompt += f"""\nWhen the speaker actually recites a fixed dhikr, dua or Quran phrase, preserve that exact source
Arabic audio using {{{{<exact Arabic words from this line>|<their meaning in {name}>}}}} inside en.
Only the recited formula goes inside the marker, not surrounding narration. Never invent or correct its wording.
Outside those markers use {name}. Preserve markers unchanged in say when provided."""
        if keep_honorifics:
            prompt += f"""
Short honorifics every Muslim knows are marked the same way, so the speaker's Arabic plays: after
Allah's name (تعالى, سبحانه وتعالى, عز وجل, جل جلاله, تبارك وتعالى), after the Prophet's (صلى الله عليه وسلم, عليه
الصلاة والسلام, عليه السلام) and after a Companion or scholar (رضي الله عنه / عنها / عنهم, رحمه الله). Only the
honorific goes inside the marker, with its short meaning in {name}, together with the word said right before
it when that is the name it honours (الله, هو, النبي, رسول الله …) or the verb introducing a verse (قال, قوله,
يقول): «قال تعالى» and «الله سبحانه وتعالى» are each marked whole. The rest of the narration stays {name}, in the
speaker's order around each marker: what he says before it goes before, what he says after it after."""
    if style_notes:
        prompt += "\nStyle notes (do not override faithful translation): " + style_notes
    return prompt + ARABIC_TERMS_TASK


def system_prompt(s: Settings, task):
    """The user's translation prompt (or the built-in one), style notes, then the fixed task and reply format."""
    notes = "\n\nStyle notes: " + s.style_notes if s.style_notes else ""
    return (s.translation_prompt.strip() or PROMPT) + notes + "\n\n" + task + ARABIC_TERMS_TASK


# ------------------------------------------------------------------ 2. proofread (sentences, fixes, tashkeel)
# The proofread prompt (Settings → Proofread prompt). The app adds what to do (from the step's ticks) and the
# reply format after it.
PROOF_PROMPT = """You proofread the Arabic transcript of a short Islamic video before it is translated into English. The
transcript comes from speech recognition and may be colloquial dialect (for example Egyptian). [S1] is the scholar,
[S2] a questioner. Read the whole talk first.

- Keep the speaker's own words, order and dialect. Do not rephrase, modernise or turn dialect into Modern Standard Arabic.
- Quran verses, hadith and duas must match their known wording.
- Never add or remove a negation, a name or a number.
- Never change who does what: keep every verb's person and every pronoun suffix exactly as heard (صدقناك "we
  believed you" must not become صدقتنا "you believed us"; فعلتُ / فعلتَ / فعلنا stay as they are).
- When unsure whether a word was misheard, leave it as it is. A wrong correction is worse than none."""


def proof_task(s: Settings, blocks):
    """blocks=True: only group the pieces into sentences (a short reply small models get right). blocks=False:
    correct and add tashkeel to a few lines at a time."""
    if blocks:
        return """The transcript is cut into numbered pieces wherever the speaker paused; how long each piece is spoken and the
pause after it are shown, e.g. "(2.4s, then pause 0.6s)".

Group the pieces into blocks: one complete sentence or thought per block; two short ones may share a block. Never end a
block in the middle of a sentence: a pause inside a sentence (a breath, a pause for emphasis) stays inside it. Long
pauses usually end a sentence, short ones often don't; decide from the meaning. Keep the pieces in order; every piece
goes in exactly one block; never put two speakers in one block. A block may run up to about 25 seconds so a sentence
stays whole. Only a sentence longer than that is split, and then only at a clause break (before و / ثم / ف / لكن or after
a pause that closes a clause), never inside a phrase: not between يا and the one called, a preposition and its noun, or
a verb and its object. Each block is voiced as one take, so a block cut mid-phrase sounds broken. Do not rewrite
anything: return only the piece numbers.

Return ONLY a JSON array, one entry per block, in order: [{"pieces": [<piece numbers>]}]"""
    jobs = []
    if s.proofread_arabic:
        jobs.append("Words: correct only words that were clearly misheard (a word that makes no sense where a "
                    "similar-sounding word fits). Keep every other word as it is.")
    else:
        jobs.append("Words: do not change any word.")
    if s.tashkeel:
        jobs.append("Tashkeel: write every word with full tashkeel (all diacritics: fatha, damma, kasra, sukun, shadda, "
                    "tanween), e.g. ذهب الرجل إلى المسجد -> ذَهَبَ الرَّجُلُ إِلَى الْمَسْجِدِ. The whole line must be vocalised.")
    else:
        jobs.append("Tashkeel: do not add diacritics.")
    intro = "The numbered lines are consecutive pieces of one talk; a sentence can run across lines. Keep each line separate."
    what = "the line" + (" with your word corrections" if s.proofread_arabic else "") + (", fully vocalised with tashkeel" if s.tashkeel else "")
    fmt = (f'[{{"id": <id>, "ar": "<{what}>"}}]\nReturn one entry for EVERY line, in order, even when no word changed. '
           'Keep each line\'s words in that line; never move words between lines.')
    return intro + "\n\n" + "\n".join("- " + j for j in jobs) + "\n\nReturn ONLY a JSON array:\n" + fmt


# ------------------------------------------------------------------ the video's own captions (second opinion)
def _ytdlp():
    exe = shutil.which("yt-dlp")
    cmd = [exe] if exe else [sys.executable, "-m", "yt_dlp"]
    from . import engines
    return cmd + engines.ytdlp_js_args()


CAPTION_KINDS = {"creator": "the creator's captions", "auto": "the platform's automatic captions"}


X_HOSTS = re.compile(r"^https?://(?:[a-z0-9-]+\.)*(?:x|twitter)\.com/", re.I)


def x_caption_kinds(manifest):
    """{language: "creator" | "auto"} from an X video's HLS master playlist. yt-dlp files every X caption under
    "subtitles", but X marks its own speech-to-text tracks: NAME="ar (auto-generated)" and the
    "twitter.auto-generated" characteristic. A track without that mark was uploaded by the creator."""
    kinds = {}
    for line in manifest.splitlines():
        if not line.startswith("#EXT-X-MEDIA:") or "TYPE=SUBTITLES" not in line:
            continue
        lang = re.search(r'LANGUAGE="([^"]+)"', line)
        if not lang:
            continue
        auto = "twitter.auto-generated" in line or "auto-generated" in (re.search(r'NAME="([^"]*)"', line) or [None, ""])[1]
        # A creator track for the language wins over X's automatic one.
        kinds[lang.group(1)] = "creator" if kinds.get(lang.group(1)) == "creator" else ("auto" if auto else "creator")
    return kinds


def x_caption_kinds_for(url):
    """x_caption_kinds() for a post's video, or None when the playlist can't be read."""
    import urllib.request
    try:
        info = json.loads(subprocess.run(_ytdlp() + ["-j", "--no-playlist", url], capture_output=True, timeout=180, check=True).stdout)
        manifest = next(f["manifest_url"] for f in info.get("formats", []) if f.get("manifest_url"))
        with urllib.request.urlopen(manifest, timeout=30) as response:
            return x_caption_kinds(response.read().decode("utf-8", "replace"))
    except Exception:  # noqa: BLE001 - keep yt-dlp's own labels
        return None


def fetch_captions(job: Job, log=print):
    """The video's own captions in the spoken language, if its page has any: the uploader's ("creator") and the
    platform's automatic ones ("auto"; X's are good, YouTube's automatic Arabic is weaker). yt-dlp keeps the two
    apart (subtitles / automatic_captions). Each is saved as work/cap_<kind>.<lang>.vtt and noted in
    job.data["caption_tracks"] ({kind: file or None}); job.data["captions"] ({"file", "kind"} or None) is the
    preferred one, creator first. They can be the transcript (job.data["transcript_source"]) and, for Arabic,
    proofread uses one as a second opinion: Sonnet settles each word where it and the recogniser disagree."""
    url = job.data.get("source_url")
    if "caption_tracks" in job.data or not url:
        return job.data.get("captions")
    lang = direction_codes(direction(job))[0]
    tracks = {}
    for kind, flag, langs in (("creator", "--write-subs", f"{lang},{lang}-.*"),
                              ("auto", "--write-auto-subs", f"{lang}-orig,{lang}")):
        try:
            subprocess.run(_ytdlp() + ["--skip-download", "--no-playlist", flag, "--sub-langs", langs,
                                       "--sub-format", "vtt", "-o", str(job.path("work", f"cap_{kind}")) + ".%(ext)s", url],
                           capture_output=True, timeout=180)
        except Exception as e:  # noqa: BLE001 - captions are a bonus
            log(f"  couldn't fetch captions ({str(e)[:80]})")
            break
        files = sorted(job.dir.glob(f"work/cap_{kind}.*.vtt"), key=lambda f: "-orig" not in f.name)
        if job.data.get("clip"):                         # only part of the video was downloaded
            for f in files:
                clip_vtt(f, *job.data["clip"])
        tracks[kind] = files[0].relative_to(job.dir).as_posix() if files else None
    if tracks.get("creator") and X_HOSTS.match(url):
        kinds = x_caption_kinds_for(url)
        caption_lang = pathlib.Path(tracks["creator"]).name.split(".")[1].split("-")[0]
        if kinds and kinds.get(caption_lang) == "auto":
            # X's own speech-to-text, not the creator's: file it as automatic captions.
            for f in job.dir.glob("work/cap_creator.*.vtt"):
                f.replace(f.with_name(f.name.replace("cap_creator.", "cap_auto.", 1)))
            tracks["auto"] = tracks["auto"] or tracks["creator"].replace("cap_creator.", "cap_auto.", 1)
            tracks["creator"] = None
    found = next(({"file": tracks[k], "kind": k} for k in ("creator", "auto") if tracks.get(k)), None)
    job.data["caption_tracks"], job.data["captions"] = tracks, found
    job.save()
    have = [CAPTION_KINDS[k] for k in ("creator", "auto") if tracks.get(k)]
    log("Captions on the video: " + " and ".join(have) if have else f"No {LANGUAGES.get(lang, {}).get('name', lang)} captions on the video")
    return found


def caption_file(job: Job, kind):
    """The saved caption file of this kind (creator / auto), or None."""
    f = (job.data.get("caption_tracks") or {}).get(kind)
    if not f and (job.data.get("captions") or {}).get("kind") == kind:    # jobs from before caption_tracks
        f = job.data["captions"]["file"]
    return job.dir / f if f and (job.dir / f).exists() else None


def transcript_captions(job: Job):
    """(kind, file) when this video's transcript is to come from its own captions, else (None, None)."""
    kind = job.data.get("transcript_source")
    f = caption_file(job, kind) if kind in CAPTION_KINDS else None
    return (kind, f) if f else (None, None)


def _vtt_seconds(t):
    h, m, sec = (["0"] + t.split(":"))[-3:]
    return int(h) * 3600 + int(m) * 60 + float(sec.replace(",", "."))


def clip_vtt(path, start, end):
    """Rewrite a whole video's caption file for the part start..end (seconds) that was downloaded: the cues outside
    it dropped, every time (cue and inline word times) counted from the part's start."""
    def shift(m):
        x = min(max(_vtt_seconds(m.group(0)), start), end) - start
        return f"{int(x // 3600):02d}:{int(x % 3600 // 60):02d}:{x % 60:06.3f}"
    blocks = re.split(r"\n[ \t]*\n", path.read_text(encoding="utf-8"))
    keep = [blocks[0]]                                   # the WEBVTT header
    for b in blocks[1:]:
        m = re.search(r"([\d:.,]+)\s+-->\s+([\d:.,]+)", b)
        if m and (_vtt_seconds(m.group(2)) <= start or _vtt_seconds(m.group(1)) >= end):
            continue
        keep.append(re.sub(r"(?:\d+:)?\d{2}:\d{2}[.,]\d{3}", shift, b) if m else b)
    path.write_text("\n\n".join(keep) + "\n", encoding="utf-8")


def _caption_lines(path):
    """[(start, end, raw line)] of a VTT file, each line once: YouTube's rolling automatic captions repeat the
    previous line in every cue, so only the new line is kept. The raw line keeps its inline <00:00:01.234> word
    times; HTML entities (&gt;&gt; = a new speaker) are decoded."""
    import html
    blocks = pathlib.Path(path).read_text(encoding="utf-8", errors="replace").replace("\r", "").split("\n\n")
    out, prev = [], []
    for b in blocks:
        lines = b.strip().split("\n")
        k = next((i for i, x in enumerate(lines) if "-->" in x), None)
        if k is None:
            continue
        a, z = [x.strip().split(" ")[0] for x in lines[k].split("-->")]
        t0, t1 = _vtt_seconds(a), _vtt_seconds(z)
        raw = [html.unescape(x).strip() for x in lines[k + 1:]]
        raw = [x for x in raw if re.sub(r"<[^>]+>", "", x).strip()]
        text = [re.sub(r"<[^>]+>", "", x).strip() for x in raw]
        if t1 - t0 < 0.05:                        # YouTube's 10 ms carry-over cues
            prev = text
            continue
        out += [(t0, t1, r) for r, x in zip(raw, text) if x not in prev]
        prev = text
    return out


def caption_cues(job: Job, path=None):
    """[(start, end, text)] from the video's caption file (the preferred one unless `path` is given). Handles X's
    word-timed captions and YouTube's rolling automatic captions."""
    cap = job.data.get("captions")
    path = path or (job.dir / cap["file"] if cap else None)
    if not path or not pathlib.Path(path).exists():
        return []
    cues = []
    for t0, t1, raw in _caption_lines(path):
        text = re.sub(r"\s+", " ", re.sub(r"<[^>]+>|^>>\s*", "", raw)).strip()
        if cues and cues[-1][:2] == (t0, t1):     # two new lines in one cue
            cues[-1] = (t0, t1, cues[-1][2] + " " + text)
        else:
            cues.append((t0, t1, text))
    return cues


def captions_transcript(path):
    """The video's captions in the recogniser's shape: {"segments": [{start, end, text, words, turn}], "language",
    "word_times"}. One segment per caption line; "turn" marks a line YouTube began with ">>" (a new speaker).
    Automatic captions carry each word's start (<00:00:01.234>), so words get real times (word_times True);
    an uploader's captions only have the cue's times, shared out among its words by length."""
    groups = []                                    # the new lines of one cue together
    for t0, t1, raw in _caption_lines(path):
        if groups and groups[-1][:2] == (t0, t1):
            groups[-1][2].append(raw)
        else:
            groups.append((t0, t1, [raw]))
    segments, timed = [], False
    for n, (t0, t1, raws) in enumerate(groups):
        # the cue runs until the next one starts (rolling cues end when the next line is already showing)
        end = min(t1, groups[n + 1][0]) if n + 1 < len(groups) and groups[n + 1][0] > t0 else t1
        toks = []                                  # [word, start or None, starts a new speaker]
        for raw in raws:
            turn = raw.lstrip().startswith(">>")
            parts = re.split(r"<(\d+:\d+:\d+\.\d+|\d+:\d+\.\d+)>", re.sub(r"^\s*>>\s*", "", raw))  # text, time, text…
            for k in range(0, len(parts), 2):
                at = _vtt_seconds(parts[k - 1]) if k else None
                for w in re.sub(r"<[^>]+>", "", parts[k]).split():
                    toks.append([w, at, turn])
                    at, turn = None, False
        if not toks:
            continue
        timed = timed or any(t[1] is not None for t in toks[1:])
        toks[0][1] = t0 if toks[0][1] is None else toks[0][1]
        i = 0
        while i < len(toks):                       # words without a time: shared out by length to the next timed one
            j = i + 1
            while j < len(toks) and toks[j][1] is None:
                j += 1
            z = toks[j][1] if j < len(toks) else end
            total = sum(len(t[0]) for t in toks[i:j]) or 1
            at = toks[i][1]
            for t in toks[i:j]:
                t[1] = at
                at += (z - toks[i][1]) * len(t[0]) / total
            i = j
        for k, (w, a, turn) in enumerate(toks):
            word = {"word": " " + w, "start": round(a, 3),
                    "end": round(max(a, toks[k + 1][1] if k + 1 < len(toks) else end), 3)}
            if turn or k == 0:
                segments.append({"start": word["start"], "words": [], "turn": turn})
                word["turn"] = turn
            segments[-1]["words"].append(word)
    for seg in segments:
        seg["end"] = seg["words"][-1]["end"]
        seg["text"] = " ".join(w["word"].strip() for w in seg["words"])
    return {"segments": segments, "language": None, "word_times": timed, "processing_seconds": 0}


def second_opinion_cues(job: Job, log=print):
    """Caption cues to settle the transcript against: never the captions the transcript itself came from (the
    other kind if there is one, else nothing)."""
    fetch_captions(job, log)
    used = (job.data.get("asr_model") or "").split("captions:")[-1] if str(job.data.get("asr_model")).startswith("captions:") else None
    for kind in ("creator", "auto"):
        f = caption_file(job, kind) if kind != used else None
        if f:
            return caption_cues(job, f)
    return []


def captions_for(cues, u, pad=0.3):
    """The caption words said during line u (cue middle inside the line, give or take pad seconds)."""
    return " ".join(t for a, b, t in cues if u["start"] - pad <= (a + b) / 2 < u["end"] + pad)


SETTLE_TASK = """Each line also has "second": what the video's own captions (another speech recogniser) heard over
about the same time; it can start or end a few words earlier or later than the line. Neither transcription is
automatically more accurate. Where the two differ on a word you are not left unsure: the rule "when
unsure, leave it" does not apply there. Always pick the better of the two, the one that is right in context: the meaning of the talk, grammar, the speaker's dialect, the exact wording of a Quran verse, hadith or known
phrase. Where both are wrong and the context makes the intended word certain, correct it. Restore a word the line
clearly dropped in the middle, but never add words that belong to the neighbouring line. Keep the dialect and the
speaker's own words; never turn them into Modern Standard Arabic. Return only the line, not "second"."""


def proof_model(s: Settings):
    return s.proof_model or s.llm_model


def _piece_prompt(p, nxt):
    gap = f"{p['end'] - p['start']:.1f}s, then " + (f"pause {nxt['start'] - p['end']:.1f}s" if nxt else "end")
    return f"{p['id']}. [{p['speaker']}] {p['text']}  ({gap})"


_KEYS = r'(?:id|en|say|ar|pieces)'


def _lenient_json(text):
    """Read a nearly-JSON array of objects that strict JSON rejects: missing commas between objects, or unescaped
    quotes inside the English (say, "There is no god but Allah"). Each object's fields are found by their keys."""
    body = text[text.index("[") + 1: text.rindex("]")].strip().strip("{}").strip()
    out = []
    for chunk in re.split(r"\}\s*,?\s*\{", body):
        chunk, o = chunk.strip(), {}
        m = re.search(r'"id"\s*:\s*(\d+)', chunk)
        if m:
            o["id"] = int(m.group(1))
        m = re.search(r'"pieces"\s*:\s*\[([\d,\s]*)\]', chunk)
        if m:
            o["pieces"] = [int(x) for x in re.findall(r"\d+", m.group(1))]
        for key in ("en", "say", "ar"):
            m = re.search(rf'"{key}"\s*:\s*"(.*?)"\s*(?=,\s*"{_KEYS}"\s*:|$)', chunk, re.S)
            if m:
                o[key] = m.group(1).replace('\\"', '"').replace("\\n", " ")
        if o:
            out.append(o)
    return out


def _ask_json(llm, model, system, user, job, s: Settings, tries=3, raw_name="llm_raw.txt"):
    """The model's JSON array. A reply that isn't one is asked for again (up to `tries` times): models now and then
    send a broken reply (Sonnet once returned a 30-character fragment, job 20261019-231502-2) and get it right next time."""
    for k in range(tries):
        text = re.sub(r"<think>.*?</think>", "", llm.chat(model, system, user, s.temperature), flags=re.S)
        try:
            return first_json(text, "[")
        except ValueError:
            try:
                arr = _lenient_json(text)
            except ValueError:
                arr = []
            if arr:
                return arr
            job.path("work", raw_name).write_text(text, encoding="utf-8")
    raise RuntimeError(f"{model} did not return valid JSON after {tries} tries (last reply in work/{raw_name})")


MIN_BLOCK_PART_S = 1.0     # a split never leaves a part shorter than this, if any other pause will do


def split_long_block(ps, longest):
    """A sentence block longer than `longest` seconds split at its longest pauses (between its pieces) until every
    part fits or is a single piece. One long block has one English take placed at its start: when the English is
    quicker it finishes early and the speaker talks on in silence (job x_com_20261102-195659 line 5: 15 s block,
    English done at 37.7 s, Arabic to 42.3 s). Shorter blocks each start their English where he starts that part."""
    if len(ps) < 2 or ps[-1]["end"] - ps[0]["start"] <= longest:
        return [ps]
    cuts = range(1, len(ps))
    ok = [k for k in cuts if ps[k - 1]["end"] - ps[0]["start"] >= MIN_BLOCK_PART_S and ps[-1]["end"] - ps[k]["start"] >= MIN_BLOCK_PART_S]
    k = max(ok or cuts, key=lambda k: ps[k]["start"] - ps[k - 1]["end"])
    return split_long_block(ps[:k], longest) + split_long_block(ps[k:], longest)


def _group_sentences(job: Job, s: Settings, model, log):
    """Group the pieces between pauses into sentence blocks (the model returns only piece numbers). Returns False,
    changing nothing, if the model skipped or reordered pieces, so the caller keeps the pause-based lines."""
    pieces = [dict(p) for p in job.data["pieces"]]
    for p in pieces:                 # a speaker corrected in the review wins over the automatic guess
        # Overlapping speakers can both contain a piece's midpoint. Match the
        # best interval rather than taking whichever speaker is listed first.
        def overlap(u):
            shared = max(0.0, min(p["end"], u["end"]) - max(p["start"], u["start"]))
            return shared / max(0.001, max(p["end"], u["end"]) - min(p["start"], u["start"]))
        u = max(job.units, key=overlap, default=None)
        if u and overlap(u) <= 0:
            u = None
        if u:
            p["speaker"] = u["speaker"]
    gpu_for_llm(s, model, log)
    llm = ChatLLM.for_settings(s)
    system = (s.proof_prompt.strip() or PROOF_PROMPT) + "\n\n" + proof_task(s, True)
    size = len(pieces) if len(pieces) <= 150 else 100
    by_id = {p["id"]: p for p in pieces}
    blocks = []
    requests = []
    for k in range(0, len(pieces), size):
        batch = pieces[k:k + size]
        prev = pieces[max(0, k - 3):k]
        context = ("Previous pieces, for context only (do not return them):\n" +
                   "\n".join(p["text"] for p in prev) + "\n\n") if prev else ""
        user = context + "Pieces:\n" + "\n".join(
            _piece_prompt(p, batch[i + 1] if i + 1 < len(batch) else None) for i, p in enumerate(batch))
        log(f"Grouping pieces {batch[0]['id']}-{batch[-1]['id']} into sentences with {model}…")
        requests.append((batch, user))

    def ask_group(request):
        batch, user = request
        try:
            return _ask_json(llm, model, system, user, job, s,
                             raw_name=f"group_{batch[0]['id']}_{batch[-1]['id']}_raw.txt")
        except RuntimeError:
            return None

    replies = ordered_requests(ask_group, requests, model, log, "sentence grouping")
    for (batch, _user), arr in zip(requests, replies):
        try:
            got = [int(n) for o in arr for n in o["pieces"]]
        except (KeyError, TypeError, ValueError):
            got = None
        if got != [p["id"] for p in batch]:
            log("  the model skipped or reordered pieces; keeping the pause-based lines")
            return False
        longest = max(by_id[int(o["pieces"][-1])]["end"] - by_id[int(o["pieces"][0])]["start"] for o in arr)
        if longest > max(32.0, 1.5 * s.max_line_seconds):     # e.g. a small model lumping the whole talk into one block
            log(f"  the model made a {longest:.0f} s block, far longer than a sentence; keeping the pause-based lines")
            return False
        blocks += arr
    runs = []        # one speaker per line, whatever the model grouped: it joins a question and its one-word answer
    for o in blocks:                          # into one "thought" (job 20261026-115743: «هل يغدر؟ لا.» as one line)
        for k, i in enumerate(o["pieces"]):
            p = by_id[int(i)]
            if k and runs[-1][-1]["speaker"] == p["speaker"]:
                runs[-1].append(p)
            else:
                runs.append([p])
    runs = [part for ps in runs for part in split_long_block(ps, s.max_line_seconds)]
    units = []
    for n, ps in enumerate(runs, 1):
        ar_asr = _end_sentence(" ".join(p["text"] for p in ps))
        units.append({"id": n, "start": round(ps[0]["start"], 2), "end": round(ps[-1]["end"], 2), "speaker": ps[0]["speaker"],
                      "ar": ar_asr, "ar_asr": ar_asr, "ar_in": ar_asr, "ar_proofed": ar_asr, "proof_note": "",
                      "en": "", "warnings": [], "asr_diff": [],
                      "speaker_evidence": [e for p in ps for e in p.get("speaker_evidence", [])],
                      "low_conf": [w["word"].strip() for p in ps for w in p.get("words") or [] if w.get("probability", 1) < 0.5],
                      "segs": [[round(p["start"], 2), round(p["end"], 2), p["text"]] for p in ps]})
    job.data["units"] = units
    job.data["proofed_from_pieces"] = True
    log(f"  {len(pieces)} pieces -> {len(units)} sentence blocks")
    return True


def _timing_context(segments, unit):
    """Independent Whisper evidence near this line, with its timing visible."""
    return " | ".join(f"[{seg['start']:.2f}-{seg['end']:.2f}] {seg.get('text', '').strip()}"
                      for seg in segments
                      if seg["end"] > unit["start"] and seg["start"] < unit["end"])


TRANSCRIPTION_SETTLE_TASK = """Settle the independent transcriptions as part of this same proofreading task.
Each line includes a labelled primary transcription (for example Cohere transcription) and Whisper transcription,
with source times. The numbered draft is provisional: it is not an already settled transcript.
Neither recognizer is automatically preferred. Compare their wording for EVERY line and choose the most accurate
transcription using the surrounding conversation, speaker turns, dialect, grammar, Islamic terms and context.
A missing primary transcription means that recognizer omitted this span; it is not evidence of silence. Evaluate
the Whisper transcription there instead of discarding it. Do not discard words just because only one model
transcribed them. Correct clearly wrong readings where context supports it; do not invent unsupported speech.
Keep each speaker's words in their own time span; overlapping or neighbouring words can appear in the evidence.
Return the final settled Arabic in ar, in the existing response format. Do not return the evidence fields."""


def _transcription_context(segments, unit):
    """Clip timed words to this span; untimed primary segments retain their visible source bounds."""
    out = []
    for segment in segments:
        if segment["end"] <= unit["start"] or segment["start"] >= unit["end"]:
            continue
        words = segment.get("words") or []
        if words:
            selected = [w for w in words if unit["start"] <= (w["start"]+w["end"])/2 < unit["end"]]
            if not selected:
                continue
            a, b = selected[0]["start"], selected[-1]["end"]
            text = " ".join(w["word"].strip() for w in selected)
        else:
            a, b, text = segment["start"], segment["end"], segment.get("text", "").strip()
        if text:
            out.append(f"[{a:.2f}-{b:.2f}] {text}")
    return " | ".join(out) or "(no transcription for this span)"




def proofread(job: Job, s: Settings, log=print, on_stage=_noop_stage):
    """Step 2: group the pauses into sentences, correct misheard words and add tashkeel (each per the step's
    ticks), with its own model. Every line keeps its Arabic from before (ar_in) next to the result (ar)."""
    on_stage("proofread")
    if direction(job) == "en-ar":          # the proofread step is built for Arabic transcripts
        for u in job.units:
            u["ar_in"], u["proof_note"] = u["ar"], ""
        mark_step(job, "proofread", "not needed for English")
        job.data["stage"] = "proofread"
        job.save()
        log("Proofreading is for Arabic transcripts; skipped for English.")
        return
    model = proof_model(s)
    # From the transcript's pieces, unless the reviewer has reshaped the lines (split, merged or retyped the Arabic):
    # then their lines are kept and proofread as they are.
    reshaped = job.data.get("blocks_edited") or any(u["ar"] != (u.get("ar_proofed") or u["ar_asr"]) for u in job.units)
    pieces = job.data.get("pieces")
    grouped = bool(s.smart_blocks and pieces and not reshaped and _group_sentences(job, s, model, log))
    if not grouped and pieces and not reshaped:
        # Start from the transcript's pause-based lines (also undoes an earlier run's bad grouping)
        job.data["units"] = group_segments(pieces, s, [p.get("speaker", "S1") for p in pieces
                                                       if p["text"].strip() and p["text"].strip() not in HALLUCINATIONS])
    elif not grouped and s.smart_blocks and pieces:
        log("Keeping your lines as they are (you split, merged or edited them); proofreading them.")
    for u in job.units:
        u["ar_in"], u["proof_note"] = u["ar"], ""
    if s.proofread_arabic or s.tashkeel:
        gpu_for_llm(s, model, log)
        llm = ChatLLM.for_settings(s)
        cues = second_opinion_cues(job, log) if s.proofread_arabic else []
        timing_pass = []
        primary_pass = []
        timing_file = job.path("work", "asr_words.json")
        if s.proofread_arabic and s.asr_second_pass and timing_file.exists():
            try:
                timing_pass = json.loads(timing_file.read_text(encoding="utf-8")).get("segments", [])
            except (OSError, ValueError, AttributeError):
                pass
        if timing_pass:
            try:
                primary_pass = json.loads(job.path("work", "asr.json").read_text(encoding="utf-8")).get("segments", [])
            except (OSError, ValueError, AttributeError):
                pass
        primary_label = "Cohere transcription" if str(job.data.get("asr_model", "")).startswith("cohere:") else "Primary transcription"
        system = (s.proof_prompt.strip() or PROOF_PROMPT) + "\n\n" + proof_task(s, False) + ("\n\n" + SETTLE_TASK if cues else "")
        if timing_pass:
            system += "\n\n" + TRANSCRIPTION_SETTLE_TASK
            log(f"Settling {primary_label} and Whisper transcription in the same proofreading requests with {model}")
        if any(u.get("speaker_evidence") for u in job.units):
            system += ("\n\nSome lines include acoustic_turn_alternatives: independent local ASR views of a "
                       "short turn located by Nemotron, sometimes overlapping the other speaker. Use the whole "
                       "conversation to correct clearly misheard, similar-sounding words; the alternatives can "
                       "all be wrong, so do not just pick one when it makes no sense. A short reply can echo a "
                       "phrase said earlier in the conversation. Padded crops may include a neighbouring "
                       "speaker's words: keep only the actual reply, not that extra context. Keep each "
                       "speaker's line separate; do not move an interjection to another speaker or invent words. "
                       "Speaker labels identify voices, not assumed conversational roles. "
                       "Do not return the evidence metadata.")
        if cues:
            log(f"Settling against the video's captions ({len(cues)} cues) with {model}")
        units = job.units
        # Local models keep their small serial batches. Cloud chunks are
        # independent and carry source context, so send up to four concurrently.
        size = max(1, s.proof_batch if is_local(model) else s.lines_per_request)
        requests = []
        for k in range(0, len(units), size):
            batch = units[k:k + size]
            prev = units[max(0, k - 2):k]
            context = ("Previous lines, for context only (do not return them):\n" +
                       "\n".join(u["ar_in"] for u in prev) + "\n\n") if prev else ""
            following = units[k + size:k + size + 2]
            if following:
                context += "Following lines, for context only (do not return them):\n" + "\n".join(u['ar_in'] for u in following) + "\n\n"
            log(f"Proofreading lines {batch[0]['id']}-{batch[-1]['id']} with {model}…")
            requests.append((batch, context))

        def ask_proof_batch(request):
            batch, context = request
            found, notes = {}, []
            raw_name = f"proofread_{batch[0]['id']}_{batch[-1]['id']}_raw.txt"
            for attempt in range(2):            # lines the model skipped get one more try, one at a time
                todo = [u for u in batch if u['id'] not in found]
                if not todo:
                    break
                if attempt:
                    notes.append(f"  the model skipped line(s) {', '.join(str(u['id']) for u in todo)}; asking again")
                for part in ([todo] if not attempt else [[u] for u in todo]):
                    user = context + "Lines:\n" + "\n".join(
                        f"{u['id']}. [{u['speaker']}] {u['ar_in']}" + (f"\n   second: {captions_for(cues, u) or '(nothing)'}" if cues else "")
                        + ("\n   acoustic_turn_alternatives: " + json.dumps(u['speaker_evidence'], ensure_ascii=False)
                           if u.get('speaker_evidence') else "")
                        + (f"\n   Source time: {u['start']:.2f}-{u['end']:.2f}s"
                           + f"\n   {primary_label}: " + _transcription_context(primary_pass, u)
                           + "\n   Whisper transcription: " + _transcription_context(timing_pass, u) if timing_pass else "")
                        for u in part)
                    by_id = {u["id"]: u for u in part}
                    try:
                        reply = _ask_json(llm, model, system, user, job, s, raw_name=raw_name)
                    except RuntimeError as e:
                        notes.append(f"  {e}")
                        continue
                    for o in reply:
                        try:
                            u = by_id.get(int(o.get("id", -1)))
                        except (AttributeError, TypeError, ValueError):
                            continue
                        ar = re.sub(r"^\s*\[S\d+\]\s*", "", str(o.get("ar") or "")).strip()   # the speaker tag sent with the line
                        if u and ar:
                            found[u['id']] = ar
            return found, notes

        replies = ordered_requests(ask_proof_batch, requests, model, log, "proofreading")
        log("Proofreading requests finished; applying replies in source order…")
        for (batch, _context), (found, notes) in zip(requests, replies):
            for note in notes:
                log(note)
            for u in batch:
                if u['id'] in found:
                    u['ar'] = u['ar_proofed'] = found[u['id']]
                    if timing_pass:
                        u['transcription_settlement'] = {"model": model, "primary_label": primary_label,
                            "primary": _transcription_context(primary_pass, u),
                            "whisper": _transcription_context(timing_pass, u), "ar": u['ar']}
                else:
                    u["ar"] = u["ar_proofed"] = u["ar_in"]
                    u["proof_note"] = "The model didn't return this line; it is left as it was."
    # The same local model translating next stays loaded (no 5 s unload + reload between the steps); a proofread run on
    # its own leaves it for the next step, and the dub frees it (free_local_llm)
    if model != s.llm_model and (s.free_vram_between_stages or is_local(model)):
        ChatLLM.for_settings(s).unload()
    changed = sum(1 for u in job.units if _skeleton(u.get("ar_in") or u["ar_asr"]) != _skeleton(u["ar"]))
    dia = sum(1 for u in job.units if _DIACRITICS.search(u["ar"]) and not _DIACRITICS.search(u.get("ar_in") or ""))
    skipped = sum(1 for u in job.units if u.get("proof_note", "").startswith("The model didn't"))
    log(f"Proofread {len(job.units)} lines with {model}: words changed on {changed}, tashkeel added on {dia}"
        + (f", {skipped} line(s) the model never returned" if skipped else "") + ".")
    job.data["stage"] = "proofread"
    mark_step(job, "proofread", model)
    from . import align, tracks
    align.align_lines(job, s, log)           # where each word is said, and the lines' true edges
    tracks.remember_source(job)              # every dub language starts from these lines
    job.save()


def _line_prompt(u):
    return f"{u['id']}. [{u['speaker']}] {u['ar']}"


def _preserve_proofread_recitations(job, s, log):
    """Find mixed Quran quotes once Cohere's corrected words have usable timing.

    The initial search cannot cut a quote inside a Cohere segment without word
    times. After proofreading, exact Quran words and Whisper alignment are both
    available; preservation must not depend on a translator remembering tags.
    """
    if direction_codes(direction(job))[0] != "ar" or not job.data.get("pieces"):
        return
    ledgers = {speaker: _source_word_ledger(job, speaker) for speaker in {u["speaker"] for u in job.units}}
    pieces = []
    for u in job.units:
        timed = [(w["start"], w["end"], "".join(n for _, n in _norm_words(w["word"])))
                 for w in ledgers[u["speaker"]]]
        piece = dict(u, text=u["ar"])
        piece["words"] = _align_words(piece, timed)
        pieces.append(piece)
    remaining, found = find_recitations(job, s, pieces, None, job.path("work", "audio16k.wav"), log)
    if not found:
        return
    old = job.data.get("recitations") or []
    job.data["recitations"] = sorted(old + [r for r in found if not any(
        abs(r["start"]-x["start"]) < .2 and abs(r["end"]-x["end"]) < .2 for x in old)], key=lambda r:r["start"])
    units = []
    for p in remaining:
        raw = " ".join(w["word"].strip() for w in ledgers[p["speaker"]]
                       if p["start"] <= (w["start"]+w["end"])/2 < p["end"])
        u = {k:v for k,v in p.items() if k not in ("text", "words")}
        u.update(id=len(units)+1, ar=p["text"], ar_asr=raw or p["ar_asr"], ar_proofed=p["text"],
                 segs=[[p["start"], p["end"], p["text"]]])
        units.append(u)
    job.data["units"] = units
    job.save()


QURAN_COMMON = {"الله", "هو", "هي", "في", "من", "علي", "الي", "عن", "ما", "لا", "ان", "او", "ثم", "قد", "لم", "لن", "كان",
                "كل", "ذلك", "هذا", "هذه", "التي", "الذي", "الذين", "انه", "انها", "به", "بها", "له", "لها", "لهم", "عليه",
                "عليهم", "اذا", "اذ", "قال", "قالوا", "يا", "الا", "ولا", "وما", "ومن", "وهو", "فهو", "لكن", "ولكن",
                "بل", "كما", "حتي", "منه", "منها", "فيه", "فيها", "ربك", "ربكم", "ربنا", "رب"}
QUOTE_CUES = {"قال", "قوله", "يقول", "كلمه", "لفظ", "لفظه", "معني", "معناه", "بمعني"}   # words that quote or explain


def video_verses(job: Job):
    """The verses this video recites, as lists of word keys: the Quran's own text for each reference the recitation
    finder gave (its transcribed text can hold the speaker's words around the verse: «وفي الآية هنا»)."""
    from . import quran
    refs = set()
    for r in job.data.get("recitations") or []:
        m = re.match(r"(\d+):(\d+)(?:-(\d+))?", str(r.get("verse") or ""))
        if m:
            refs.add((int(m.group(1)), int(m.group(2)), int(m.group(3) or m.group(2))))
    return [v for v in (quran.keys(quran.arabic_text(ref)) for ref in sorted(refs)) if v]


def quoted_quran(ar, verses):
    """Runs of the line's words that are words of the video's verses, said as a quote: two content words in a row
    of a verse («خبير بصير»), or one with a word that quotes or explains it next to it («لماذا قال ينزل»,
    «خبير معناه»). Each run as the line's own words."""
    from . import quran
    words = (ar or "").split()
    keys = [quran.key(w) for w in words]
    content = lambda k: len(k) >= 3 and k not in QURAN_COMMON and k.lstrip("وفبل") not in QURAN_COMMON
    runs, i = [], 0
    while i < len(words):
        best = 0
        for v in verses:
            for j in range(len(v)):
                n = 0
                while i + n < len(words) and j + n < len(v) and keys[i + n] and keys[i + n] == v[j + n]:
                    n += 1
                best = max(best, n)
        if best:
            run = list(range(i, i + best))
            strong = sum(1 for k in run if content(keys[k]))
            near = keys[max(0, i - 2):i] + keys[i + best:i + best + 2]
            if strong >= 2 or (strong == 1 and any(k in QUOTE_CUES for k in near)):
                runs.append([words[k] for k in run])
            i += best
        else:
            i += 1
    return runs


def flag_quoted_quran(job: Job):
    """A line that quotes the video's verses but whose translation replaced those words with a rendering gets a
    flag; the settle step sends it back to the translation model, which keeps them in Arabic (run 23 of job
    youtube_com_20261105-223406 said «خَبِيرٌ بَصِيرٌ» in Arabic, runs 25 and 27 "All-Aware, All-Seeing": the same
    rule, followed or not by the model's whim). Returns the number of lines flagged."""
    from . import quran
    if direction_codes(direction(job))[0] != "ar":
        return 0
    verses = video_verses(job)
    if not verses:
        return 0
    flagged = 0
    for u in job.units:
        if u.get("keep_original") or not spoken(u.get("en") or ""):
            continue
        said = set(quran.keys(re.sub(r"[^\u0600-\u06FF\s]", " ", u.get("en") or "")))
        for run in quoted_quran(u.get("ar"), verses):
            content = [quran.key(w) for w in run if len(quran.key(w)) >= 3]
            if content and not any(k in said or k.lstrip("وفبل") in said for k in content):
                flag = (f"Quran words «{' '.join(run)}» the speaker quotes are translated: keep them in Arabic "
                        "script as he says them")
                u.setdefault("warnings", [])
                if flag not in u["warnings"]:
                    u["warnings"].append(flag)
                    flagged += 1
    return flagged


def _no_words(text):
    """True for a line with no word of two different letters (a lone letter, a drawn-out «آآآ», only ♫)."""
    letters = re.sub(r"[ً-ْٰـ]", "", re.sub(r"\[S\d+\]", "", text or ""))
    return not any(len(set(re.sub(r"[\W\d_]", "", w).replace("آ", "ا"))) >= 2 for w in letters.split())


def translate(job: Job, s: Settings, glossary=None, log=print, only_ids=None, on_stage=_noop_stage):
    """Step 3: translate the lines as they are (after proofreading or the reviewer's edits), one call per batch.
    The translator never changes the Arabic."""
    on_stage("translate")
    if only_ids is None:
        from . import align
        align.align_lines(job, s, log)       # true line edges before the word budgets are set from them
    if only_ids is None and not any((u.get("en") or "").strip() for u in job.units):
        if s.keep_dhikr:
            _preserve_proofread_recitations(job, s, log)
        from . import tracks
        tracks.remember_source(job)          # the reviewed source lines (edits included), before any language
    gpu_for_llm(s, s.llm_model, log)
    llm = ChatLLM.for_settings(s)
    to_arabic = direction(job) == "en-ar"
    if direction(job) == "ar-fr":
        system = FR_PROMPT + "\n\n" + TASK_LINES_FR + (_dhikr_task_fr(dhikr_task(s)) if s.keep_dhikr else "") + ARABIC_TERMS_TASK
    elif target_language(direction(job)) not in ("en", "ar"):        # Spanish, Urdu, Portuguese, German, Chinese …
        system = target_translation_prompt(target_language(direction(job)), s.keep_dhikr, s.style_notes,
                                           keep_honorifics=getattr(s, "keep_honorifics", True))
    else:
        system = EN_AR_PROMPT if to_arabic else system_prompt(s, TASK_LINES + (dhikr_task(s) if s.keep_dhikr else "")
                                                               + BUDGET_TASK)
    budget = {}
    if target_language(direction(job)) == "en":
        budget = {u["id"]: max(3, round(min(u["end"] - u["start"], slot_of(job, u) * 0.95) * FIRST_WPS))
                  for u in job.units}
    todo = [u for u in job.units if only_ids is None or u["id"] in only_ids]
    size = (len(todo) if len(todo) <= 60 else max(1, s.lines_per_request)) if is_local(s.llm_model) else max(1, s.lines_per_request)
    requests = []
    for k in range(0, len(todo), size):
        batch = todo[k:k + size]
        prev = [u for u in job.units if u["id"] < batch[0]["id"]][-3:]
        context = ("Previous lines, for context only (do not return them):\n" +
                   "\n".join(u["ar"] for u in prev) + "\n\n") if prev else ""
        following = [u for u in job.units if u['id'] > batch[-1]['id']][:3]
        if following:
            context += "Following lines, for context only (do not return them):\n" + "\n".join(u['ar'] for u in following) + "\n\n"
        user = context + "Lines:\n" + "\n".join(
            _line_prompt(u) + (f"  (~{budget[u['id']]} words)" if u["id"] in budget else "") for u in batch)
        log(f"Translating lines {batch[0]['id']}-{batch[-1]['id']} with {s.llm_model}…")
        requests.append((batch, context, user))

    def ask_batch(request):
        batch, context, user = request
        found, notes = {}, []
        remaining = batch
        raw_name = f"translate_{target_language(direction(job))}_{batch[0]['id']}_{batch[-1]['id']}_raw.txt"
        for attempt in range(2):
            if attempt:
                user = context + "Lines:\n" + "\n".join(
                    _line_prompt(u) + (f"  (~{budget[u['id']]} words)" if u['id'] in budget else "") for u in remaining)
                notes.append("  retrying missing translation line(s): " + ", ".join(str(u['id']) for u in remaining))
            reply = _ask_json(llm, s.llm_model, system, user, job, s, raw_name=raw_name)
            reply = [o for o in reply if isinstance(o, dict)]
            allowed = {u['id'] for u in remaining}
            ids = [str(o.get('id', '')).strip() for o in reply]
            # Retain compatibility with models that return speaker tags instead
            # of IDs only when the entire ordered batch is present.
            in_order = len(reply) == len(remaining) and all(not i.isdigit() for i in ids)
            for n, o in enumerate(reply):
                uid = remaining[n]['id'] if in_order else int(ids[n]) if ids[n].isdigit() else None
                en = str(o.get('ar' if to_arabic else 'en') or '').strip()
                if uid in allowed and en:
                    found[uid] = (en, str(o.get('say') or '').strip())
            remaining = [u for u in batch if u['id'] not in found]
            if not remaining:
                return found, notes
        # A line that is only a sound («ا», 0.4 s at the start of job youtube_com_20261105-223406) has nothing to
        # translate and the model rightly leaves it out: it stays silent instead of failing the whole run.
        sounds = [u for u in remaining if _no_words(u.get("ar"))]
        for u in sounds:
            found[u['id']] = ("", "")
            notes.append(f"  line {u['id']} is only a sound («{(u.get('ar') or '').strip()[:10]}»): left silent")
        remaining = [u for u in remaining if u not in sounds]
        if not remaining:
            return found, notes
        raise RuntimeError("Translation did not return line(s): " + ", ".join(str(u['id']) for u in remaining))

    replies = ordered_requests(ask_batch, requests, s.llm_model, log, "translation")
    log("Translation requests finished; applying replies in source order…")
    for found, notes in replies:
        for note in notes:
            log(note)
        for u in todo:
            if u['id'] not in found:
                continue
            en, say = found[u['id']]
            u["en"], u["say"], u["say_for"] = en, say, en
            u["target_language"] = target_language(direction(job))
            u["source_language"] = direction_codes(direction(job))[0]
            u["ar_translated"] = u["ar"]      # the Arabic this English came from (shown as "before")
            u["asr_diff"] = []          # settled
    if s.free_vram_between_stages or is_local(s.llm_model):
        ChatLLM.for_settings(s).unload()
    if s.keep_dhikr and only_ids is None:
        split_dhikr(job, log, s)
    checks.check_all(job.units, [], source_language=direction_codes(direction(job))[0],
                     target_language=target_language(direction(job)))
    quoted = flag_quoted_quran(job)
    if quoted:
        log(f"{quoted} line(s) translate Quran words the speaker quotes: back to the translator to keep them in Arabic")
    if getattr(s, "settle_flags", True):
        from . import settle
        from .languages import LANGUAGES
        src_code, tgt_code = direction_codes(direction(job))
        try:
            settle.settle(job, s, LANGUAGES.get(src_code, {}).get("name", src_code),
                          LANGUAGES.get(tgt_code, {}).get("name", tgt_code),
                          lambda u: checks.check_line(u, [], source_language=src_code,
                                                      target_language=target_language(direction(job))), log)
        except Exception as e:  # noqa: BLE001 - the flags stay for a person
            log(f"Couldn't settle the flagged lines ({str(e)[:160]})")
    job.data["stage"] = "translated"
    job.data["translation_model"] = s.llm_model
    if only_ids is None:
        mark_step(job, "translate", s.llm_model)
    job.save()
    log(f"Translated {len(todo)} lines.")


def apply_suggestions(job: Job, ids=None):
    """Reviewer accepted the proofreading suggestions on these lines: swap the words in the Arabic."""
    changed = []
    for u in job.units:
        if ids and u["id"] not in ids:
            continue
        for sug in u.get("ar_suggest", []):
            if sug["heard"] in u["ar"]:
                u["ar"] = u["ar"].replace(sug["heard"], sug["likely"], 1)
                changed.append(u["id"])
        u["ar_suggest"] = [x for x in u.get("ar_suggest", []) if x["heard"] in u["ar"]]
    job.save()
    return sorted(set(changed))


# ------------------------------------------------------------------ automatic conflict resolution
_DIACRITICS = re.compile(r"[ً-ْٰـ]")


def _skeleton(t):
    return re.sub(r"\s+", " ", _DIACRITICS.sub("", t)).strip()


SHORTEN = """You shorten English dubbing lines so they can be spoken in the time available.
Keep the meaning exactly: every negation, prohibition, oath ("by Allah") and glossary term must survive.
Drop filler and repetition first. Do not add anything. Return ONLY a JSON array: [{"id": <id>, "en": "<shorter>"}, ...]"""


LENGTHEN = """You rewrite English dubbing lines so that, spoken at a natural pace, they fill the time the speaker takes.
The English is too terse: the speaker is still talking on screen after it ends. Bring back what the translation
compressed away from the Arabic: the speaker's repetitions, emphasis, rhetorical questions, forms of address and
connecting words, so the English follows the Arabic phrase by phrase. Where the speaker hesitates or repeats himself
("إذا... إذا... إذا تغير", "التي التي التي"), the English does too ("if... if... if it changes", "that, that you").
Keep the meaning exactly: every negation, prohibition, oath ("by Allah") and glossary term must survive.
Never add facts, examples, names or opinions that are not in the Arabic. Use close to the word count given (within 10%).
Return ONLY a JSON array: [{"id": <id>, "en": "<fuller line>"}, ...]"""

# The same task for any other pair. Job x_com_20261102-114559 (English -> Arabic) got the Arabic-to-English prompt with
# only its first words changed: the model wrote English back ("But... but grant us this life, grant us this life..."
# for 26 s) and the Arabic dub spoke it.
REWRITE_ANY = {
    "shorten": """You shorten {tgt} dubbing lines so they can be spoken in the time available.
Each line is given with the {src} it translates. Keep the meaning exactly: every negation, prohibition, oath and
glossary term must survive. Drop filler and repetition first. Do not add anything.
Write every line in {tgt}, never in {src}. Return ONLY a JSON array: [{{"id": <id>, "en": "<shorter {tgt}>"}}, ...]""",
    "lengthen": """You rewrite {tgt} dubbing lines so that, spoken at a natural pace, they fill the time the speaker takes.
Each line is given with the {src} it translates. The {tgt} is too terse: bring back what the translation compressed
away from the {src} (emphasis, rhetorical questions, forms of address, connecting words), so the {tgt} follows the
{src} phrase by phrase. Keep the meaning exactly: every negation, prohibition, oath and glossary term must survive.
Never add facts, examples, names or opinions that are not in the {src}, and never repeat a phrase to pad a line.
Use close to the word count given (within 10%).
Write every line in {tgt}, never in {src}. Return ONLY a JSON array: [{{"id": <id>, "en": "<fuller {tgt}>"}}, ...]""",
}


def shorten(job: Job, s: Settings, ids, log=print, words_per_second=2.6, glossary=None, budgets=None, model=None):
    """Ask the translation model for tighter English on the given lines (the reviewer then checks them).
    budgets: optional {line id: max words}; otherwise estimated from the line's duration.
    model: defaults to the model that translated this job, so re-voicing never needs the panel's current pick."""
    budgets = {u["id"]: (budgets or {}).get(u["id"]) or max(3, int((u["end"] - u["start"]) * words_per_second * fit_speed(s)))
               for u in job.units if u["id"] in ids}
    _rewrite(job, s, budgets, SHORTEN, "max {} words", "Shortening", "shortened", log, glossary, model)


def lengthen(job: Job, s: Settings, budgets, log=print, glossary=None, model=None):
    """Fuller English for lines that end while the speaker is still talking. budgets: {line id: about N words}."""
    _rewrite(job, s, budgets, LENGTHEN, "about {} words", f"Writing fuller {DIRECTIONS[direction(job)][1]} for", "fuller", log, glossary, model)


def first_json(text, opener="["):
    """The first complete JSON value in a model's reply that starts with `opener`. Taking everything from the first
    bracket to the last one broke when the reply went on after the JSON with more brackets (a note, a second list):
    "Extra data: line 3 column 1" stopped the English dub of job 20261027-123453 while shortening lines."""
    dec, i = json.JSONDecoder(), text.find(opener)
    while i != -1:
        try:
            return dec.raw_decode(text, i)[0]
        except json.JSONDecodeError:
            i = text.find(opener, i + 1)
    raise ValueError(f"no JSON {opener}…{']' if opener == '[' else '}'} in the model's reply: {text[:200]}")


def id_en_pairs(text):
    """[{id, en}] read one object at a time from a reply that isn't valid JSON: a line with its own unescaped quote
    marks ("en":"He said "go to him"") breaks the whole array (job 20261027-123453, 45 lines being shortened). Each
    "en" value runs to the quote that closes its object, so quotes inside it are kept."""
    return [{"id": int(m.group(1)), "en": m.group(2).replace('\\"', '"')}
            for m in re.finditer(r'\{\s*"id"\s*:\s*"?(\d+)"?\s*,\s*"en"\s*:\s*"(.*?)"\s*\}', text, re.S)]


# Lines per shortening / lengthening request. 57 lines in one request to claude-sonnet-5-5 used its whole output
# allowance before any text came back ("stop reason: max_tokens", job 20261027-123453, a 33-minute talk).
REWRITE_BATCH = 20


def _rewrite(job: Job, s: Settings, budgets, task, budget_note, verb, adjective, log, glossary, model):
    if target_language(direction(job)) in ("zh", "ja", "th"):
        budget_note = budget_note.replace("words", "characters")
    model = model or job.data.get("translation_model") or s.llm_model
    todo = [u for u in job.units if u["id"] in budgets and u["en"].strip()]
    if not todo:
        return
    gpu_for_llm(s, model, log)
    llm = ChatLLM.for_settings(s)
    lines = []
    for u in todo:
        source_name, target_name = DIRECTIONS[direction(job)]
        i = job.units.index(u)
        around = job.units[max(0, i-1):i] + job.units[i+1:i+2]
        context = "\n".join(f"   context only [{x.get('speaker', 'S1')}]: {x['ar']} => {x['en']}" for x in around)
        original = u.get("en_before_shorten")
        lines.append(f'{u["id"]}. [{u.get("speaker", "S1")}] ({budget_note.format(budgets[u["id"]])}) '
                     f'{source_name}: {u["ar"]}\n   {target_name}: {u["en"]}'
                     + (f"\n   Original meaning before fitting: {original}" if original and original != u["en"] else "")
                     + ("\n" + context if context else ""))
    log(f"{verb} {len(todo)} line(s) with {model}…")
    gl = "\n".join(f"- «{t['ar']}» = {' / '.join(t['en'])}" for t in (glossary or [])
                   if any(t["ar"] in u["ar"] for u in todo))
    glossary_note = "\nUse these exact renderings when the term appears:\n" + gl if gl else ""
    system = task + glossary_note
    source_name, target_name = DIRECTIONS[direction(job)]
    if direction(job) != "ar-en":
        target = target_language(direction(job))
        name = "Brazilian Portuguese" if target == "pt" else LANGUAGES[target]["name"] if target in LANGUAGES else target_name
        system = REWRITE_ANY["shorten" if task is SHORTEN else "lengthen"].format(src=source_name, tgt=name) + glossary_note
        if source_name == "Arabic":
            system += f"\nKeep the {adjective} text in {name}, preserving its script, Islamic terms and any {{{{Arabic|meaning}}}} markers."
    if task is SHORTEN:
        system += ("\nMeaning takes priority over the word budget. Preserve conditional logic (if, whoever, anyone "
                   "who), who is speaking to whom, and whether words are quoted, descriptive, a warning, or an "
                   "instruction. Never turn a conditional statement or quoted argument into a command or permission. "
                   "Use the neighbouring speaker turns as context only. If the budget cannot contain a faithful "
                   "translation, return the shortest faithful wording even when it exceeds the budget. Do not "
                   "compound losses from earlier fitting: preserve the original meaning supplied above.")
    system += ARABIC_TERMS_TASK
    requests = [(todo[k:k + REWRITE_BATCH], "\n".join(lines[k:k + REWRITE_BATCH])) for k in range(0, len(todo), REWRITE_BATCH)]

    def ask_rewrite(request):
        batch, user = request
        text = re.sub(r"<think>.*?</think>", "", llm.chat(model, system, user, 0.2), flags=re.S)
        raw_name = "rewrite_reply.txt" if len(requests) == 1 else f"rewrite_{batch[0]['id']}_{batch[-1]['id']}_reply.txt"
        job.path("work", raw_name).write_text(text, encoding="utf-8")
        try:
            return first_json(text, "["), False
        except ValueError:
            arr = id_en_pairs(text)
            if not arr:
                raise
            return arr, True

    replies = ordered_requests(ask_rewrite, requests, model, log, "timing rewrite")
    log("Timing rewrite requests finished; applying replies in source order…")
    for (batch, _user), (arr, lenient) in zip(requests, replies):
        if lenient:
            log(f"  the reply wasn't clean JSON; read {len(arr)} of {len(batch)} line(s) from it one by one")
        by_id = {u['id']: u for u in batch}
        for o in arr:
            try:
                u = by_id.get(int(o['id']))
            except (KeyError, TypeError, ValueError):
                continue
            if u and str(o.get('en') or '').strip():
                u.setdefault("en_before_shorten", u["en"])
                u["en"] = str(o['en']).strip()
    job.save()
    if s.free_vram_between_stages or is_local(model):
        llm.unload()


def too_long_ids(job: Job):
    return [u["id"] for u in job.units if any(re.match(r"^\w+ long", w) for w in u.get("warnings", []))]


# ------------------------------------------------------------------ 3. dub
def words(t):
    return re.findall(r"[a-z0-9']+", t.lower().replace("’", "'").replace("ta-ha", "taha"))


CLONE_MAX_S = 18.0      # IndexTTS / Chatterbox copy a voice best from ~15-20 s of clean speech


def clone_reference(job: Job, speaker, max_total=CLONE_MAX_S, src=None):
    """The speaker's own voice for cloning: the 2-3 cleanest lines (fewest words Whisper was unsure of), each
    trimmed of silence and joined with short pauses, up to 18 s. Several lines average out a cough or echo
    in any one of them. Returns (wav path, Arabic text of the lines)."""
    lines = [u for u in job.units if u["speaker"] == speaker and u["end"] - u["start"] >= 3]
    if not lines:
        lines = sorted((u for u in job.units if u["speaker"] == speaker), key=lambda u: -(u["end"] - u["start"]))[:1]
    if not lines:
        return None, None
    # cleanest first; among equally clean lines prefer 5-12 s ones (whole phrases, little silence)
    lines.sort(key=lambda u: (len(u.get("low_conf") or []) / max(1.0, u["end"] - u["start"]),
                              not 5 <= u["end"] - u["start"] <= 12))
    # Only the silence at each line's edges is trimmed. No EQ, denoise or level change: filters made the copied
    # voice sound unnatural, so the clone hears the speaker exactly as recorded.
    trim = ("silenceremove=start_periods=1:start_threshold=-45dB,areverse,"
            "silenceremove=start_periods=1:start_threshold=-45dB,areverse")
    gap = np.zeros(int(0.3 * SR), dtype=np.float32)
    pieces, texts, total = [], [], 0.0
    for i, u in enumerate(lines):
        if total >= max_total - 3 or len(texts) >= 3:
            break
        part = job.path("work", f"ref_part_{speaker}_{i}.wav")
        end = min(u["end"], u["start"] + max_total - total)
        source = src or job.path("work", "audio24k.wav")
        ffmpeg("-i", source, "-ss", u["start"], "-to", end, "-af", trim, "-ar", SR, part)
        if not part.exists() or sf.info(part).duration < 1.5:     # trimming ate this one (quiet line): take it whole
            ffmpeg("-i", source, "-ss", u["start"], "-to", end, "-ar", SR, part)
        w, _ = sf.read(part, dtype="float32")
        part.unlink(missing_ok=True)
        if w.ndim > 1:
            w = w.mean(axis=1)
        pieces += [w, gap]
        texts.append(u.get("ar") or u["ar_asr"])
        total += len(w) / SR + 0.3
    ref = job.path("work", f"ref_{speaker}.wav")
    sf.write(ref, np.concatenate(pieces[:-1]), SR, subtype="PCM_16")
    return ref, " ".join(texts)


VOICE_REF_TEXT = ("In the name of Allah, the Most Merciful. Knowledge is a light that guides the heart, "
                  "so ask, learn, and act upon what you learn. This is the path of those who came before us.")


ANCHOR_TEXT = ("In the name of Allah, the Most Merciful. Knowledge is a light that guides the heart, so ask, learn, "
               "and act upon what you learn. Patience is not weakness; it is strength. Whoever is grateful will be "
               "given more, and whoever turns back will find that the door is still open.")


def separated_vocals(job: Job, s: Settings, log=print):
    """work/vocals44.wav: the original's voice with music and room sound removed (Demucs), made once per video.
    None when the separator isn't installed or fails."""
    vocals = job.path("work", "vocals44.wav")
    if not vocals.exists() and pathlib.Path(s.cleaner_python).exists():
        log("Separating the speaker's voice for the voice sample…")
        mix = job.path("work", "mix44.wav")
        ffmpeg("-i", job.source, "-vn", "-ac", "2", "-ar", "44100", mix)
        cmd = [s.cleaner_python, str(CLEANER), str(mix), str(vocals), "--keep-db", "-60"]
        flags = subprocess.CREATE_NO_WINDOW if hasattr(subprocess, "CREATE_NO_WINDOW") else 0
        subprocess.run(cmd, capture_output=True, creationflags=flags)
        mix.unlink(missing_ok=True)
        ensure_background(job, s, log)
    return vocals if vocals.exists() else None


def voice_source(job: Job, s: Settings, log=print):
    """Where the clone's voice samples come from. With "Clean the speaker's voice sample" on: the voice-only copy
    (work/vocals24k.wav), so Higgs has no music to copy. It copies its whole sample, background included, and a
    nasheed under the speaker came out of the takes as a garbled melody 15-20 dB under the voice (job
    20261024-021350, 3 of 4 takes). Otherwise the original audio as it is."""
    raw = job.path("work", "audio24k.wav")
    if render.audio_only(job) or not s.clean_reference:
        return raw
    out = job.path("work", "vocals24k.wav")
    if out.exists():
        return out
    vocals = separated_vocals(job, s, log)
    if vocals is None:
        return raw
    ffmpeg("-i", vocals, "-ac", "1", "-ar", str(SR), out)
    return out if out.exists() else raw


def speaker_clean(job: Job, s: Settings, speaker, log=print):
    """Up to 18 s of the speaker's own voice with music and room sound removed (Demucs vocals), from their
    longest lines. Used as the timbre target for voice conversion. None when the speaker barely speaks."""
    out = job.path("work", f"speaker_clean_{speaker}.wav")
    if out.exists():
        return out
    lines = sorted((u for u in job.units if u["speaker"] == speaker), key=lambda u: -(u["end"] - u["start"]))
    if sum(u["end"] - u["start"] for u in lines) < 3.0:
        return None
    vocals = separated_vocals(job, s, log)
    src = vocals or job.path("work", "audio24k.wav")
    trim = ("silenceremove=start_periods=1:start_threshold=-45dB,areverse,"
            "silenceremove=start_periods=1:start_threshold=-45dB,areverse")
    pieces, total = [], 0.0
    for i, u in enumerate(lines):
        if total >= 15:
            break
        part = job.path("work", f"clean_part_{speaker}_{i}.wav")
        ffmpeg("-i", src, "-ss", u["start"], "-to", min(u["end"], u["start"] + 18 - total), "-ac", "1", "-ar", SR,
               "-af", trim, part)
        w, _ = sf.read(part, dtype="float32")
        part.unlink(missing_ok=True)
        if w.ndim > 1:
            w = w.mean(axis=1)
        if len(w) > SR // 2:
            pieces += [w, np.zeros(int(0.25 * SR), dtype=np.float32)]
            total += len(w) / SR
    if not pieces:
        return None
    raw = job.path("work", f"speaker_clean_{speaker}_raw.wav")
    sf.write(raw, np.concatenate(pieces[:-1]), SR, subtype="PCM_16")
    ffmpeg("-i", raw, "-af", "loudnorm=I=-20:TP=-2", "-ar", SR, out)
    raw.unlink(missing_ok=True)
    return out


def anchor_base(sw, base):
    """A native English voice reading ANCHOR_TEXT (Kokoro, made once per stock voice)."""
    ref = WORKSPACE / "_voice_refs" / f"anchor_{base}.wav"
    if not ref.exists():
        ref.parent.mkdir(parents=True, exist_ok=True)
        ref.write_bytes(sw.tts(ANCHOR_TEXT, engine="kokoro", voice=base))
    return ref


def stock_voice_reference(sw, voice):
    """A ~10 s sample of a stock voice (made once with Kokoro, then cached). IndexTTS / Chatterbox copy it:
    clear English with no accent. Kokoro itself no longer voices any dub."""
    ref = WORKSPACE / "_voice_refs" / f"{voice}.wav"
    if not ref.exists():
        ref.parent.mkdir(parents=True, exist_ok=True)
        ref.write_bytes(sw.tts(VOICE_REF_TEXT, engine="kokoro", voice=voice))
    return ref


def emotion_reference(job: Job, u):
    """The original Arabic of this line: IndexTTS copies how it was said (urgency, softness), not the voice."""
    ref = job.path("work", "emo", f"{u['id']:04d}.wav")
    if not ref.exists():
        ref.parent.mkdir(parents=True, exist_ok=True)
        ffmpeg("-i", job.path("work", "audio24k.wav"), "-ss", u["start"], "-to", u["end"],
               "-af", "highpass=f=70,loudnorm=I=-18:TP=-2", "-ar", SR, ref)
    return ref


TONE_SCRIPT = pathlib.Path(__file__).resolve().parent.parent / "services" / "describe_tone.py"


def tone_ready(s: Settings):
    """MOSS-Audio runs only when its result is used: the heard tone directs Breeze voices and nothing else (Higgs
    copies the delivery from the speaker's own audio). Without a Breeze speaker both listening passes are skipped,
    saving 30-90 s on a video's first language."""
    uses_breeze = any((v or {}).get("engine") == "breeze" for v in (s.voices or {}).values())
    return (s.tone_from_audio and uses_breeze
            and (pathlib.Path(s.moss_dir) / ".venv" / "Scripts" / "python.exe").exists())


def _listen(job: Job, s: Settings, spans, log):
    """Run MOSS-Audio over [[id, start, end], …] of the original audio; returns {id: direction} ({} on failure)."""
    src = job.path("work", "audio16k_raw.wav")
    if not src.exists():
        src = job.path("work", "audio16k.wav")
    lines, out = job.path("work", "tone_lines.json"), job.path("work", "tone.json")
    lines.write_text(json.dumps(spans), encoding="utf-8")
    out.unlink(missing_ok=True)
    flags = subprocess.CREATE_NO_WINDOW if hasattr(subprocess, "CREATE_NO_WINDOW") else 0
    p = subprocess.run([str(pathlib.Path(s.moss_dir) / ".venv" / "Scripts" / "python.exe"), str(TONE_SCRIPT),
                        str(src), str(lines), str(out)], capture_output=True, text=True, encoding="utf-8",
                       errors="replace", creationflags=flags, env=dict(os.environ, MOSS_DIR=s.moss_dir, PYTHONIOENCODING="utf-8"))
    if p.returncode != 0 or not out.exists():
        log(f"  couldn't hear the tone ({(p.stderr or p.stdout or 'no output')[-300:]}); going on without it")
        return {}
    return json.loads(out.read_text(encoding="utf-8"))


def hear_piece_tones(job: Job, s: Settings, log=print, on_stage=_noop_stage):
    """Before translating: how each piece between pauses sounded, so the translation can match the delivery
    (a rhetorical jab stays a jab, a stern warning reads as one)."""
    pieces = job.data.get("pieces") or []
    todo = [p for p in pieces if "tone" not in p]
    if not todo or not tone_ready(s):
        return
    on_stage("tone")
    log(f"Hearing the tone of {len(todo)} piece(s) from the audio (MOSS-Audio)…")
    heard = _listen(job, s, [[p["id"], p["start"], p["end"]] for p in todo], log)
    for p in todo:
        p["tone"] = heard.get(str(p["id"]), "")
    job.save()


def hear_tone(job: Job, s: Settings, log=print, on_stage=_noop_stage):
    """After the blocks are final: one direction per line for Breeze ("Speak loudly and fast, forceful and
    insistent."). Lines already heard at the same times are skipped."""
    todo = [u for u in job.units if u.get("tone_span") != [u["start"], u["end"]]]
    if not todo or not tone_ready(s):
        return
    log(f"Hearing the tone of {len(todo)} line(s) for the voices (MOSS-Audio)…")
    heard = _listen(job, s, [[u["id"], u["start"], u["end"]] for u in todo], log)
    for u in todo:
        if str(u["id"]) in heard:
            u["tone"], u["tone_span"] = heard[str(u["id"])], [u["start"], u["end"]]
    job.save()
    log(f"  heard {len(heard)} line(s)")


HIGGS_MIN_S_PER_WORD = 0.2     # a take faster than 5 words/s stopped early: job x_com_20261027-153957 line 6,
                               # 24 words voiced in 2.9 s, ending at the first "?" and leaving out the second sentence


def _higgs_word_count(text):
    """Speaking-time estimate, including scripts that do not separate words with spaces."""
    words = max(1, len(text.split()))
    compact = len(re.findall(r"[\u3040-\u30ff\u3400-\u9fff]", text)) / 2
    compact += len(re.findall(r"[\uac00-\ud7af]", text)) / 3
    compact += len(re.findall(r"[\u0e01-\u0e2e]", text)) / 3
    return max(words, round(compact))


def _higgs(url, text, voice_ref, ref_text, seed, tries=4, log=None, reference_fallback=False):
    """Higgs Audio 3 through audio.cpp's server. Higgs now and then never ends a line (it runs to its token
    limit, or babbles far past the text), or ends it early, at the first sentence's full stop or question mark:
    such a take is retried with another seed."""
    import io
    import requests
    words = _higgs_word_count(text)
    short = HIGGS_MIN_S_PER_WORD * words if words >= 6 else 0.0
    last, best = "", None
    body = {"model": "higgs", "input": text,
            "voice_ref": {"type": "path", "path": pathlib.Path(voice_ref).resolve().as_posix()}, "reference_text": ref_text}
    if words > 40:     # the server's 2048 frames ran out on a 28 s Urdu line, every try (youtube_com_20261029-000850)
        body["options"] = {"max_tokens": 3072}
    for k in range(tries):
        r = requests.post(f"{url}/v1/audio/speech", timeout=900, json={**body, "seed": seed + 101 * k})
        if r.status_code >= 400 and "max_tokens" in r.text:
            if reference_fallback:
                # A line-specific reference can make Higgs loop for minutes. The
                # caller already has the same speaker's stable sample to try.
                raise RuntimeError("Higgs did not finish with this line's reference; use the speaker sample")
            if log and k + 1 < tries:
                log(f"    Higgs did not finish the take (attempt {k + 1}/{tries}); retrying")
            # the take never ended within the server's frames: next try with more room (a runaway take that does
            # end is then judged by its length like any other, and the closest one kept)
            body["options"] = {"max_tokens": min(4096, int((body.get("options") or {}).get("max_tokens", 2048) * 1.5))}
        if r.status_code < 400 and r.content[:4] == b"RIFF":
            d = sf.info(io.BytesIO(r.content)).duration
            if short <= d <= max(4.0, 0.75 * words):   # between ~1.3 and 5 words/s
                return r.content
            miss = short - d if d < short else d - max(4.0, 0.75 * words)
            if best is None or miss < best[0]:
                best = (miss, r.content)
            last = "the take stopped early" if d < short else "the take ran far longer than the text"
            if log and k + 1 < tries:
                log(f"    a take {'stopped early' if d < short else 'ran far longer than its text'} "
                    f"({d:.1f} s for {words} words); voicing it again")
        else:
            last = r.text[:300]
    if best:      # every take missed: keep the closest rather than stop the whole dub
        return best[1]
    raise RuntimeError(f"higgs: no good take after {tries} tries ({last})")


def _fish(url, text, voice_ref, ref_text, seed, instruction="", tries=4, log=None):
    """Fish Audio's paid API (drama-3 by default): the voice sample is sent with each request (zero-shot, nothing is
    saved to the Fish account) and the direction goes in square brackets before the line. Quote marks are taken out:
    drama-3 read a closing quote after a name as more of the name ("Muhammad" came out "Mohammady").
    Billed by the text sent: drama-3 is $50 per million UTF-8 bytes (~$1 for a 150-line sermon)."""
    import time
    import ormsgpack
    import requests
    from .engines import fish_config
    key, model = fish_config()
    text = re.sub(r"\s+", " ", re.sub(r"[\"“”«»]", "", text)).strip()
    if instruction:
        text = f"[{instruction.strip().strip('[]')}] {text}"
    body = ormsgpack.packb({"text": text, "references": [{"audio": pathlib.Path(voice_ref).read_bytes(), "text": ref_text or ""}],
                            "format": "wav", "sample_rate": SR, "latency": "normal", "seed": seed})
    last = ""
    for k in range(tries):
        try:
            r = requests.post(f"{url}/v1/tts", data=body, timeout=300, headers={
                "Authorization": f"Bearer {key}", "Content-Type": "application/msgpack", "model": model})
        except requests.RequestException as e:
            last = str(e)
        else:
            if r.status_code < 400 and r.content[:4] == b"RIFF":
                return r.content
            last = f"{r.status_code} {r.text[:200]}"
            if r.status_code in (401, 402, 403):           # bad key or no credit: retrying won't help
                raise RuntimeError(f"Fish Audio refused the request ({last}). Check the key and API credit at fish.audio.")
        if log and k + 1 < tries:
            log(f"    Fish Audio didn't answer ({last[:120]}); trying again")
        time.sleep(2 * (k + 1))
    raise RuntimeError(f"fish: no take after {tries} tries ({last})")


def _expressive(url, engine, text, v, voice_ref, emo_ref, seed, ref_text="", instruction="", log=None, reference_fallback=False):
    import requests
    if engine == "higgs":
        return _higgs(url, text, voice_ref, ref_text, seed, log=log, reference_fallback=reference_fallback)
    if engine == "fish":
        return _fish(url, text, voice_ref, ref_text, seed, instruction, log=log)
    files = {"ref_audio": open(voice_ref, "rb")}
    if emo_ref:
        files["emo_audio"] = open(emo_ref, "rb")
    try:
        data = {"text": text, "emotion": v.get("emotion", 0.7), "seed": seed, "speed": v.get("speed", 1.0)}
        if engine == "chatterbox" and v.get("accent") is not None:
            data["accent"] = v["accent"]
        if engine == "chatterbox" and v.get("lang"):
            data["language"] = v["lang"]                # e.g. "ar": the Multilingual model
        if engine == "breeze":
            data.update(ref_text=ref_text, instruction=instruction)
        if engine == "omnivoice":
            data.update(ref_text=ref_text, language=v.get("lang") or "en")
        r = requests.post(f"{url}/tts", data=data, files=files, timeout=900)
    finally:
        for f in files.values():
            f.close()
    if r.status_code >= 400:
        raise RuntimeError(f"{engine}: {r.text[:300]}")
    return r.content


def arabic_pause_cap(u):
    """The longest pause the speaker made inside this Arabic line, kept within 0.15-0.5 s: the English line's
    pauses are allowed to be this long and no longer."""
    segs = u.get("segs") or []
    gaps = [b[0] - a[1] for a, b in zip(segs, segs[1:]) if b[0] > a[1]]
    return min(0.5, max(0.15, max(gaps) if gaps else 0.25))


def squeeze_pauses(wav_bytes, cap, edge=0.05):
    """Shorten every silence inside a voiced line to at most `cap` seconds and trim the edges to `edge`.
    Expressive voices add long dramatic pauses (3 s seen) that push the dub past its time."""
    import io
    a, sr = sf.read(io.BytesIO(wav_bytes), dtype="float32", always_2d=True)
    a = a.mean(axis=1)
    fr = max(1, int(0.02 * sr))
    n = len(a) // fr
    if n < 5:
        return wav_bytes
    e = np.sqrt((a[: n * fr].reshape(n, fr) ** 2).mean(axis=1))
    quiet = e < max(1e-4, np.percentile(e, 95) * 0.06)
    keep, i = [], 0
    while i < n:
        j = i
        while j < n and quiet[j] == quiet[i]:
            j += 1
        if quiet[i]:
            limit = edge if i == 0 or j == n else cap
            run = min(j - i, int(round(limit / 0.02)))
            half = run // 2
            keep += list(range(i, i + half)) + list(range(j - (run - half), j))   # keep the fade in and out
        else:
            keep += list(range(i, j))
        i = j
    out = np.concatenate([a[k * fr:(k + 1) * fr] for k in keep] + [a[n * fr:]] if keep else [a])
    buf = io.BytesIO()
    sf.write(buf, out, sr, format="WAV", subtype="PCM_16")
    return buf.getvalue()


def slot_of(job: Job, u):
    """Seconds this line has before the next one, or a recitation played from the original, starts (or the video ends)."""
    i = next(k for k, x in enumerate(job.units) if x["id"] == u["id"])
    end = job.units[i + 1]["start"] if i + 1 < len(job.units) else (job.data.get("duration") or u["end"])
    end = min([end] + [r["start"] for r in job.data.get("recitations") or [] if u["start"] < r["start"] < end])
    gap = min(0.12, max(0., end - u["end"]))
    return max(0.05, end - u["start"] - gap)


def recitation_units(job: Job):
    """The recitations found at transcription (find_recitations) as clips of the original audio, ready for the track.
    They are not lines: no text to proofread or translate, no subtitle, not on the Output timeline's line list."""
    out = []
    for k, r in enumerate(job.data.get("recitations") or [], 1):
        wav = job.path("tts", f"recitation_{r['start']:.2f}_{r['end']:.2f}.wav")
        if not wav.exists():
            wav.parent.mkdir(parents=True, exist_ok=True)
            sf.write(wav, original_slice(job, r["start"], r["end"]), SR)
        r.update(id=f"quran{k}", recitation=True, speaker="", en="", ar=r.get("text", ""),
                 tts={"wav": wav.relative_to(job.dir).as_posix(), "original": True, "sim": None})
        out.append(r)
    return out


def track_units(job: Job):
    """What goes on the dub track, in order: the voiced lines and the recitations. A recitation lying inside a kept
    line (a verse phrase found within the closing dua) is that line's audio already: placed again it played 2.4 s
    later, the words twice (job youtube_com_20261105-223406, 23:42)."""
    lines = [u for u in job.units if u.get("tts")]
    kept = [u for u in lines if u.get("keep_original") or (u.get("tts") or {}).get("original")]
    verses = [r for r in recitation_units(job)
              if not any(k["start"] - 0.15 <= r["start"] and r["end"] <= k["end"] + 0.15 for k in kept)]
    return sorted(lines + verses, key=lambda u: u["start"])


PAUSE_CAP_S = 0.8        # a pause inside a line counts this much at most toward the speaker's time
OWN_TIME_SHARE = 1.2     # a dubbed line may run this much longer than the speaker ...
OWN_TIME_PLUS_S = 0.7    # ... or this many seconds longer, whichever is more, before it is shortened or sped up


def joined_segs(*lines):
    """The speech spans of lines being joined. A line without spans (an English piece split off around kept Arabic)
    counts as talking for its whole time: dropped, the joined line's speech was only its neighbour's (job
    youtube_com_20261105-223406 line 103: 2.6 s of 17.8 s, the English squeezed to 1.5x, then 7 s of silence
    while the speaker went on talking)."""
    out = []
    for u in lines:
        out += u.get("segs") or [[u["start"], u["end"], u.get("ar", "")]]
    return out


def speech_time(u):
    """Seconds the speaker really talks in this line: its words, with each pause inside it counted up to PAUSE_CAP_S.
    Line 47 of job x_com_20261102-114559 ran 28.8 s around a Quran recitation Whisper left out; only ~6.5 s of it was
    the narrator, and the fitting asked for 26 s of Arabic to fill it."""
    from . import align
    talk = align.speech_time(u)              # the line's aligned words: measured from the voice
    if talk is not None:
        return max(0.3, min(talk, u["end"] - u["start"]))
    segs = [(float(a), float(b)) for a, b, *_ in (u.get("segs") or []) if b > a]
    if not segs:
        return u["end"] - u["start"]
    talk = sum(b - a for a, b in segs) + sum(min(PAUSE_CAP_S, max(0.0, n[0] - p[1])) for p, n in zip(segs, segs[1:]))
    return max(0.3, min(talk, u["end"] - u["start"]))


def voiced_time(job: Job, u):
    """Seconds the speaker's voice sounds in line u, from the voice track itself (pauses counted up to PAUSE_CAP_S),
    leaving out the Quran recitations and kept Arabic inside it; 0 without a level track. Word timings can have a
    hole: Whisper put the words of 10:54.6-11:05.5 into its first 1.5 s, the line counted 6 s of speech instead of
    14, its English was not written fuller, and the dub was silent for 8.6 s while the speaker talked (job
    youtube_com_20261105-223406, 11:00-11:09)."""
    try:
        db, quiet = _frame_db_of(job)
    except (OSError, RuntimeError, ValueError):
        return 0.0
    i0, i1 = max(0, int(u["start"] / 0.02)), min(len(db), int(u["end"] / 0.02))
    if i1 <= i0:
        return 0.0
    voiced = db[i0:i1] >= quiet
    for x in list(job.data.get("recitations") or []) + [k for k in job.units if k.get("keep_original") and k is not u]:
        a, b = max(i0, int(x["start"] / 0.02)), min(i1, int(x["end"] / 0.02))
        if b > a:
            voiced[a - i0:b - i0] = False
    frames, total, gap, seen = 0, 0.0, 0, False
    for v in voiced:
        if v:
            total += min(gap * 0.02, PAUSE_CAP_S) if seen else 0.0
            frames, gap, seen = frames + 1, 0, True
        else:
            gap += 1
    return frames * 0.02 + total


def line_room(job: Job, u):
    """(room, spoken): the seconds a dubbed line may take, and the speaker's own. A line keeps to about the speaker's
    time even when silence follows it: running into that silence made the dub slower and later than a fast narrator
    (job x_com_20261102-114559: 1.5-2.7 s lines voiced in 3-4.7 s at 1x). The speaker's time is the larger of what
    the word timings and the voice itself show (voiced_time): word timings can miss seconds of speech."""
    spoken = max(speech_time(u), min(u["end"] - u["start"], voiced_time(job, u)))
    return min(slot_of(job, u), max(spoken * OWN_TIME_SHARE, spoken + OWN_TIME_PLUS_S)), spoken


def say_matches(en, say):
    """'say' must keep the translated sentence and its vocalised Arabic items. Some models transliterate the whole Arabic
    line instead ("Qum ajlis. Thum yadrib..."): then most of the English words are missing from it."""
    ew = set(language_words(en)) - {"a", "an", "the", "of", "to", "and"}
    sw = set(language_words(say))
    return not ew or len(ew & sw) / len(ew) >= 0.5


def spoken_text(u):
    """Read the complete speech variant, preserving Arabic script and harakat, while it still matches the approved text."""
    if u.get("say") and u.get("say_for") == u["en"] and say_matches(u["en"], u["say"]):
        return spoken(u["say"])
    return spoken(u["en"])



_AR_NORM = str.maketrans({"أ": "ا", "إ": "ا", "آ": "ا", "ٱ": "ا",
                          "ة": "ه", "ى": "ي"})


def _ar_key(w):
    """An Arabic word reduced for matching: no tashkeel or tatweel, one form of alef / ta marbuta / ya."""
    return re.sub(r"[ؐ-ًؚ-ٰٟـ\W]", "", w).translate(_AR_NORM)


def _same_word(a, b, initial=False):
    """Formula words may carry joined conjunctions; its first word may also carry a preposition.

    Matching بلا to لا must keep the first occurrence, rather than silently using
    the next repetition. Only complete stems of at least two letters match.
    """
    prefixes = ("و", "ف", "ب", "وب", "فب", "ل", "ول", "فل", "ك", "وك", "فك") if initial else ("و", "ف")
    def forms(word):
        return {word} | {word[len(p):] for p in prefixes if word.startswith(p) and len(word)-len(p) >= 2}
    return bool(forms(a) & forms(b))


def _asr_words(job: Job):
    if "_words" not in job.__dict__:
        try:
            a = json.loads(job.path("work", "asr.json").read_text(encoding="utf-8"))
            job.__dict__["_words"] = [w for seg in a.get("segments", []) for w in seg.get("words") or []]
        except (OSError, ValueError):
            job.__dict__["_words"] = []
    return job.__dict__["_words"]


def _source_word_ledger(job, speaker=None):
    """One source of timed words, never a concatenation of overlapping caches."""
    pieces = job.data.get("pieces", [])
    words = ([w for p in pieces if p.get("speaker", "S1") == speaker for w in p.get("words", [])]
             if speaker and any(p.get("words") for p in pieces) else _asr_words(job))
    if not words:
        words = [w for p in pieces if not speaker or p.get("speaker", "S1") == speaker for w in p.get("words", [])]
    if not words:
        # Only the current lines' exact caches are relevant. Old, overlapping
        # crops from prior runs must never be spliced into the transcript.
        words = [w for u in job.units if not speaker or u.get("speaker", "S1") == speaker for w in _line_words(job, u)]
    unique = {}
    for w in words:
        key = (round(w["start"], 3), round(w["end"], 3), _ar_key(w["word"]))
        unique.setdefault(key, w)
    return sorted(unique.values(), key=lambda w: (w["start"], w["end"]))


def _line_words(job: Job, u):
    """Word timings for one line from Whisper on the local speech engine, for when the transcript has none.
    Cached per line in work/; [] if the engine can't be reached."""
    cache = job.path("work", f"words_{u['start']:.2f}_{u['end']:.2f}.json")
    if cache.exists():
        return json.loads(cache.read_text(encoding="utf-8"))
    t0 = max(0.0, u["start"] - 0.3)
    clip = job.path("work", "line_words.wav")
    try:
        ffmpeg("-i", job.path("work", "audio16k.wav"), "-ss", t0, "-to", u["end"] + 0.3, "-ar", 16000, "-ac", 1, clip)
        r = SpeechWorker(Settings.load().speech_url).transcribe(clip, language="ar", vad=False, word_timestamps=True,
                                                                model="large-v3")
    except Exception:  # noqa: BLE001 - without timings the formula's meaning is voiced instead
        return []
    finally:
        clip.unlink(missing_ok=True)
    words = [dict(w, start=w["start"] + t0, end=w["end"] + t0) for seg in r.get("segments", [])
             for w in seg.get("words") or []]
    cache.write_text(json.dumps(words, ensure_ascii=False), encoding="utf-8")
    return words


def dhikr_span(job: Job, u, arabic, after=0.0):
    """(start, end) in the original where the speaker says `arabic` inside line u, no earlier than `after`, from
    Whisper's word timings, or None when those words can't be found there (no word timings, or the recogniser heard
    them differently). `after` matters when a formula is said twice: the second must not find the first again.
    A line aligned word by word (align.py) answers from its aligned words, measured from the voice."""
    from . import align
    span = align.formula_span(u, arabic, after)
    if span is not None:
        return span
    want = [k for k in map(_ar_key, arabic.split()) if k]
    words = [w for w in _asr_words(job) if u["start"] - 0.6 <= w["start"] <= u["end"] + 0.3 and _ar_key(w["word"])]
    if not words:
        # The Cohere transcript's own words have already been aligned to
        # Whisper. Keep those words: Whisper can hear a Quranic word as two
        # unrelated words even when Cohere got the verse right.
        words = [w for p in job.data.get("pieces", []) if p.get("speaker", "S1") == u.get("speaker", "S1")
                 for w in p.get("words", [])
                 if u["start"] - 0.6 <= w["start"] <= u["end"] + 0.3 and _ar_key(w["word"])]
    if not words:
        # Cohere has no word times, but the full Whisper timing pass already
        # covers this exact audio. Reuse it before asking a tiny crop to ASR a
        # verse again (short crops can omit or hallucinate words).
        try:
            timed = json.loads(job.path("work", "asr_words.json").read_text(encoding="utf-8"))
            words = [w for seg in timed.get("segments", []) for w in seg.get("words") or []
                     if u["start"] - 0.6 <= w["start"] <= u["end"] + 0.3 and _ar_key(w["word"])]
        except (OSError, ValueError):
            pass
    if not words:                  # a recogniser without word timings (Cohere, Seamless…): Whisper on this line
        words = [w for w in _line_words(job, u) if _ar_key(w["word"])]
    words = [w for w in words if w["start"] >= after - 0.05]
    if not want or not words:
        return None

    def match(view):
        best = (0, 0, 0)                               # (matched words, first index, last index)
        for i in range(len(view)):
            j, hit, last = i, 0, None
            for wi, k in enumerate(want):
                for jj in range(j, min(len(view), j + 3)):
                    if _same_word(_ar_key(view[jj]["word"]), k, initial=wi == 0):
                        hit, last, j = hit + 1, jj, jj + 1
                        break
            if last is not None and _same_word(_ar_key(view[i]["word"]), want[0], initial=True) and hit > best[0]:
                best = (hit, i, last)
        return best

    best = match(words)
    if best[0] < len(want):
        # A partial match may miss the final Quranic word. Compare the exact
        # line's independent timing view; never join it to the other cache.
        alternate = [w for w in _line_words(job, u) if _ar_key(w["word"]) and w["start"] >= after - 0.05]
        other = match(alternate)
        if other[0] > best[0]:
            words, best = alternate, other
    if best[0] < max(1, 0.7 * len(want)):
        return None
    # (start, end, end of the word before, start of the word after): a cut may move into the pause between, never
    # past the speaker's next or previous word
    # Whisper's word starts are reliable, its word ends run long: the limits are the neighbours' starts / ends
    # with a margin, so a cut can move into a neighbour's over-long tail (where the real pause is) but not its start.
    # The limits stay OUT of the neighbouring words: "start + 0.15" / "end - 0.15" sat inside a short neighbour, so the
    # cut snapped to the pause beyond it and the kept Arabic carried a word the English also says (job
    # youtube_com_20261105-223406: 23 of 48 kept pieces, «قوله تعالى» after "His saying,", «الله سبحانه وتعالى» after
    # "Allah", «تعالى: فلو», «وأرضاه إذا»). A neighbour's over-long end only counts up to the formula's first word.
    first, last = words[best[1]], words[best[2]]
    if best[1] > 0:
        prev = words[best[1] - 1]
        before = max(prev["start"] + 0.15, min(prev["end"], first["start"]))
    else:
        before = first["start"] - SNAP_REACH_S
    if best[2] + 1 < len(words):
        nxt = words[best[2] + 1]
        after = nxt["start"] if nxt["start"] > last["start"] else last["end"]
    else:
        after = last["end"] + SNAP_REACH_S
    return first["start"], last["end"], before, after


def original_slice(job: Job, t0, t1, src=None):
    """The original (cleaned) voice from t0 to t1 as it is, with 15 ms fades against clicks. src: another
    recording of the same timeline (the voice-only copy for voice samples)."""
    src = src or job.path("work", "audio24k.wav")
    info = sf.info(src)
    a, _ = sf.read(src, dtype="float32", start=max(0, int(t0 * info.samplerate)), stop=int(t1 * info.samplerate))
    if a.ndim > 1:
        a = a.mean(axis=1)
    if info.samplerate != SR:
        a = np.interp(np.arange(0, len(a), info.samplerate / SR), np.arange(len(a)), a).astype(np.float32)
    f = min(len(a) // 4, int(0.015 * SR))
    if f:
        a[:f] *= np.linspace(0, 1, f)
        a[-f:] *= np.linspace(1, 0, f)
    return a


def last_ar_end(out, raw=False):
    """Where the last recitation found so far ends (0 if none): the next one is looked for after it. Line edges
    are only approximate, so a recitation may start a little before its own line."""
    for x in reversed(out):
        if x[0] == "ar":
            return x[6] if raw else x[3]
    return 0.0


SNAP_REACH_S = 1.5         # a recitation's cut moves at most this far to land in a pause
SNAP_KEEP_S = 0.5          # how much of the pause stays at each edge, so the cut is not abrupt
SNAP_NEAR_S = 0.08         # with no pause after the last word, the cut lands this close to its end (either side)
LAG_MAX_S = 0.6            # word timings running this far ahead of the voice are corrected


def _frame_db_of(job: Job):
    """dB per 20 ms frame of the original (cleaned) voice, the threshold below which a frame counts as a pause."""
    if "_fdb" not in job.__dict__:
        a, sr = sf.read(job.path("work", "audio24k.wav"), dtype="float32")
        if a.ndim > 1:
            a = a.mean(axis=1)
        fr = int(sr * 0.02)
        n = len(a) // fr
        db = 20 * np.log10(np.sqrt((a[:n * fr].reshape(n, fr) ** 2).mean(1)) + 1e-9)
        quiet = max(np.percentile(db, 70) - 22, np.percentile(db, 10) + 6)
        job.__dict__["_fdb"] = (db, quiet)
    return job.__dict__["_fdb"]


def snap_to_pauses(job: Job, t0, t1, lo=0.0, hi=None):
    """Move a recitation's cut points outward into the speaker's pauses, so it starts and ends on silence and not
    mid-word: word timings of drawn-out recitation are often half a second or more off. Start: the end of the
    nearest pause before it (within SNAP_REACH_S, never before `lo`); end: the start of the nearest pause after it
    (never after `hi`). lo / hi are the speaker's neighbouring words, so narration is never cut into.
    With no pause in reach, the quietest moment there."""
    try:
        db, quiet = _frame_db_of(job)
    except (OSError, RuntimeError):
        return t0, t1
    n, step = len(db), 0.02
    reach = int(SNAP_REACH_S / step)
    keep = int(SNAP_KEEP_S / step)

    def runs(a, b):                                    # pauses (>= 100 ms of quiet frames) in frames a..b
        out, k = [], a
        while k < b:
            if db[k] < quiet:
                j = k
                while j < b and db[j] < quiet:
                    j += 1
                if j - k >= 5:
                    out.append((k, j))
                k = j
            else:
                k += 1
        return out

    i0 = int(t0 / step)
    a = max(int(lo / step), i0 - reach, 0)
    before = [r for r in runs(a, min(n, i0 + 8)) if r[0] <= i0]
    if before:
        k, j = max(before, key=lambda r: r[1])          # the pause closest before the first word
        s0 = max(k, j - keep)
    elif i0 > a:
        s0 = a + int(np.argmin(db[a:i0 + 1]))
    else:
        s0 = i0
    i1 = int(t1 / step)
    b = min(n, i1 + reach, int(hi / step) if hi is not None else n)
    after = [r for r in runs(max(0, i1 - 8), b) if r[1] >= i1]
    if after:
        k, j = min(after, key=lambda r: r[0])           # the pause closest after the last word
        e1 = min(j, k + keep)
    elif b > i1:
        # No pause: the speaker runs on into his next word, so the quietest moment right around the word's end (whose
        # timing is only known to a frame or two). Further on, the quietest moment is a dip inside the next word,
        # which then leaks into the dub (أبلغ, job 002020).
        near = int(SNAP_NEAR_S / step)
        s, e = max(0, i1 - near), min(b, i1 + near + 1)
        e1 = s + int(np.argmin(db[s:e]))
        t1 = min(t1, e1 * step)                        # it may land just before the word's estimated end
    else:
        e1 = i1
    start, end = min(s0 * step, t0), max(e1 * step, t1)
    # Never into the neighbouring words themselves: Whisper's word ends run long, and a cut kept to them carried
    # the next word («تعالى: فلو», job youtube_com_20261105-223406)
    start = max(start, lo) if lo and lo < t0 + 0.05 else start
    end = min(end, hi) if hi is not None and hi > t0 else end
    return round(start, 3), round(max(end, start), 3)


def word_lag(job: Job, t):
    """How far the word timings run ahead of the voice at t, 0 when they don't: a word that 'starts' in a pause
    really starts where the pause ends. Measured at a recitation's first word, it moves its last word's end by as
    much: job 002020 at 0:19, both 0.3 s early, and the cut stopped before the end of والحارّ."""
    try:
        db, quiet = _frame_db_of(job)
    except (OSError, RuntimeError):
        return 0.0
    i = j = int(t / 0.02)
    while j < len(db) and db[j] < quiet:
        j += 1
        if (j - i) * 0.02 > LAG_MAX_S:
            return 0.0                                 # no voice soon after: not a lag, leave the timings alone
    return round((j - i) * 0.02, 3) if j < len(db) else 0.0


MIN_EN_GAP_S = 0.3        # an English piece between two recitations needs at least this much time in the original
SHORTEST_WORDS = 3        # the shortening step never asks for fewer words than this (fit_lengths, shorten)


def _natural_seconds(text, lang):
    """How long `text` takes said at a natural pace: English at FIRST_WPS words a second (measured over 3,075 voiced
    lines), other languages at the character rate the checks use."""
    if lang == "en":
        return len(language_words(spoken(text))) / FIRST_WPS
    return len(re.sub(r"\s+", "", spoken(text))) / checks.RATE.get(lang, checks.CHARS_PER_SECOND)


def _too_short_to_voice(text, seconds, s: Settings, lang="en"):
    """A piece already as short as the shortening ever writes (SHORTEST_WORDS words or fewer) that would still need
    more than max_speedup in the speaker's time ("He said," for «قال» in 0.3 s, "Why He said:" for «لماذا قال» in
    0.4 s): it plays in the speaker's own Arabic with the kept Arabic beside it. Follows the settings and the
    English's natural pace; no fixed length of its own."""
    n = len(language_words(spoken(text)))
    if not n or n > SHORTEST_WORDS:
        return False          # longer English carries meaning: it is shortened (fit_lengths), never dropped for Arabic
    return _natural_seconds(text, lang) / max(0.05, seconds) > s.max_speedup


MEANING_SHIFT_S = 2.0     # words with no time of their own move at most this far back, to the English said before them


def _join_words(before, words):
    """Words appended to an English text: "…Hell's punishment," + "is humiliating." -> "…Hell's punishment is humiliating."."""
    before, words = (before or "").rstrip(), (words or "").strip().lstrip(",;:،—- ")
    if not before:
        return words
    return (before.rstrip(",;:\u060c\u2014-") + " " + words) if words else before


def _carry_back(lines, u, words, max_shift=MEANING_SHIFT_S):
    """The English line said just before u (with only the speaker's kept Arabic between, within max_shift) takes
    u's words, so their meaning is still said in English: «عذابُ جهنم، والعياذُ بالله، مُهين» became "…Hell's
    punishment is humiliating — «والعياذ بالله، مهين»" instead of losing "is humiliating" to the Arabic (job
    youtube_com_20261105-223406). Returns that line, or None when there is no English in reach."""
    for p in reversed(lines):
        if p is u:
            continue
        if p.get("keep_original") or p.get("use_original"):
            continue
        if p.get("speaker") != u.get("speaker") or u["start"] - p["end"] > max_shift or not spoken(p.get("en") or ""):
            return None
        p["en"] = _join_words(p["en"], words)
        if p.get("say"):
            p["say"] = _join_words(p["say"], words)
            p["say_for"] = p["en"]
        p["carried"] = True                         # smooth_carried rewrites it to read naturally
        return p
    return None


SMOOTH = """You fix {tgt} dubbing lines. In each, a few words were moved to the end because the speaker said them in
one breath with a short Arabic phrase that plays in his own voice, so the line may now read awkwardly ("at the time that
chose."). Rewrite each line so it reads naturally in {tgt}, keeping every meaning and about the same number of words.
Keep every {{{{...}}}} marker exactly as it is. Return ONLY a JSON array: [{{"id": <id>, "en": "<the line>"}}, ...]"""


def smooth_carried(job: Job, s: Settings, log=print):
    """Lines that took words moved from a piece with no time of its own (_carry_back, split_dhikr) are rewritten by
    the translation model to read naturally: appending kept the meaning but not always the grammar ("at the time
    that chose."). One request for all of them; a reply that drops or adds much is ignored."""
    lines = [u for u in job.units if u.pop("carried", None) and spoken(u.get("en") or "")]
    if not lines:
        return 0
    model = job.data.get("translation_model") or s.llm_model
    tgt = LANGUAGES[target_language(direction(job))]["name"]
    try:
        reply = _ask_json(ChatLLM.for_settings(s), model, SMOOTH.format(tgt=tgt) + ARABIC_TERMS_TASK,
                          "\n".join(f"{u['id']}: {u['en']}" for u in lines), job, s, raw_name="smooth_raw.txt")
    except Exception as e:  # noqa: BLE001 - the appended wording stays: its meaning is complete
        log(f"Couldn't smooth {len(lines)} line(s) that took moved words ({str(e)[:100]})")
        return 0
    new = {}
    for o in reply:
        if isinstance(o, dict) and str(o.get("id", "")).strip().isdigit():
            new[int(o["id"])] = str(o.get("en") or "").strip()
    done = 0
    for u in lines:
        text = new.get(u["id"])
        if not text or DHIKR_RE.findall(text) != DHIKR_RE.findall(u["en"]):
            continue
        if abs(len(language_words(spoken(text))) - len(language_words(spoken(u["en"])))) > 4:
            continue
        if u.get("say") and u.get("say_for") == u["en"]:
            u.pop("say", None)
            u.pop("say_for", None)
        u["en"] = text
        u.pop("tts", None)
        done += 1
    if done:
        log(f"Reworded {done} line(s) that took words moved from a piece with no time of its own")
    job.save()
    return done


def _heard_words(job, speaker, a, b, cache):
    if speaker not in cache:
        cache[speaker] = _source_word_ledger(job, speaker)
    return " ".join(w["word"].strip() for w in cache[speaker] if a <= (w["start"] + w["end"]) / 2 < b)


def _said(job, lines, speaker, a, b, cache):
    """The Arabic said in a..b: the lines' aligned words when they have them (their exact text), else the
    recogniser's words."""
    from . import align
    words = align.words_between(lines, a, b, speaker)
    if words:
        return " ".join(w[2] for w in words)
    return _heard_words(job, speaker, a, b, cache)


def absorb_short_leadins(job: Job, log=print, s: Settings = None):
    """A dubbed line too short to voice (_too_short_to_voice) right before kept Arabic joins it, so the original plays
    from the lead-in on; before a recitation the verse starts at the lead-in (job youtube_com_20261105-223406 19:24:
    "Earlier He said:" voiced at 1.5x still pushed the verse 0.4 s out of sync with the video)."""
    from . import align
    s = s or Settings.load()
    lang = target_language(direction(job))
    units, out, cache = job.units, [], {}
    recitations = job.data.get("recitations") or []
    for k, u in enumerate(units):
        nxt = units[k + 1] if k + 1 < len(units) else None
        lead = (not u.get("keep_original") and not u.get("use_original") and not DHIKR_RE.search(u.get("en") or "")
                and _too_short_to_voice(u.get("en") or "", u["end"] - u["start"], s, lang))
        verse = next((r for r in recitations if 0 <= r["start"] - u["end"] < MIN_EN_GAP_S
                      and (nxt is None or r["start"] < nxt["start"])), None)
        if lead and verse:
            verse.setdefault("found_start", verse["start"])
            verse.setdefault("found_end", verse["end"])
            verse["start"] = u["start"]
            verse["text"] = f"{u.get('ar', '')} {verse.get('text', '')}".strip()
            moved = _carry_back(out, u, spoken(u["en"]))
            if moved:
                moved.pop("tts", None)
            log(f"Lead-in \u201c{spoken(u['en'])[:30]}\u201d: its Arabic plays with the verse after it"
                + (", its English joins the line before" if moved else ""))
            continue
        if (lead and nxt and nxt.get("keep_original") and u.get("speaker") == nxt.get("speaker")
                and 0 <= nxt["start"] - u["end"] < MIN_EN_GAP_S):
            words = (u["words"] + nxt["words"]) if align.has_words(u) and align.has_words(nxt) else None
            moved = _carry_back(out, u, spoken(u["en"]))
            if moved:
                moved.pop("tts", None)
            nxt["start"] = u["start"]
            nxt["ar"] = f"{u.get('ar', '')} {nxt.get('ar', '')}".strip()
            if not moved:
                nxt["en"] = f"{spoken(u['en'])} {nxt.get('en', '')}".strip()
            nxt["ar_asr"] = _said(job, units, nxt.get("speaker", "S1"), nxt["start"], nxt["end"], cache) or nxt.get("ar_asr", "")
            align.set_words(nxt, words)
            for key in ("tts", "place", "dub_end", "speedup"):
                nxt.pop(key, None)
            log(f"Lead-in \u201c{spoken(u['en'])[:30]}\u201d: its Arabic plays with what follows"
                + (", its English joins the line before" if moved else ""))
            continue
        out.append(u)
    if len(out) == len(units):
        return False
    for i, u in enumerate(out, 1):
        u["id"] = i
    job.data["units"] = out
    job.save()
    return True


def _has_text(t):
    return bool(re.sub(r"[\W_]+", "", t or ""))


def split_dhikr(job: Job, log=print, s: Settings = None):
    """Dhikr kept in Arabic, as one continuous stretch of the original. The translator marks each formula
    {{Arabic|meaning}} in the English; the words are found in the original by Whisper's word timings, and every run
    of dhikr (across lines, with nothing English between) becomes ONE line played from the original audio as it is,
    from its first word to its last, with the video at normal speed. The English before and after becomes lines of
    its own. A formula that can't be found stays in its line and its meaning is voiced."""
    from . import align
    s = s or Settings.load()
    lang = target_language(direction(job))
    source_lines = list(job.units)          # their aligned words give each piece its exact text
    out, changed, lead_words, carried = [], False, {}, set()

    def carry(text, start_out):
        """Words with no time of their own join the English said before them in this line (meaning first)."""
        for idx in range(len(out) - 1, start_out - 1, -1):
            if out[idx][0] == "en":
                x = out[idx]
                out[idx] = (x[0], x[1], x[2], x[3], _join_words(x[4], text))
                carried.add((id(x[1]), x[2]))
                return True
        return False

    for u in job.units:
        if u.get("keep_original") and DHIKR_RE.search(u.get("en") or ""):
            # a split recitation's English is its plain meaning; marks in it mean the line was translated again
            # since, and the old flag would play the whole line (narration too) in Arabic
            u.pop("keep_original")
        if u.get("keep_original") or not DHIKR_RE.search(u.get("en") or ""):
            out.append(("line", u))
            continue
        parts = dhikr_parts(u["en"])
        floor = last_ar_end(out)                       # recitations only ever move forward
        # The next formula is looked for after the previous one's last WORD (raw), not after its cut, which may
        # reach into the pause and the next word: recitations that touch then join into one stretch.
        spans, cursor = [], max(u["start"] - 0.6, last_ar_end(out, raw=True))
        # A recitation that opens or closes its line runs to the line's own edge, which follows the voice (Whisper's
        # last word can stop well before the verse does: job 231450-2 at 2:30), then to the pause beyond it, but
        # never into the neighbouring line.
        k = job.units.index(u)
        prev_end = job.units[k - 1]["end"] if k > 0 else 0.0
        next_start = job.units[k + 1]["start"] if k + 1 < len(job.units) else (job.data.get("duration") or u["end"] + 2)
        recitations = job.data.get("recitations") or []   # a kept piece never runs into a recitation beside it
        prev_end = max([prev_end] + [r["end"] for r in recitations if r["end"] <= u["start"] + 0.3])
        next_start = min([next_start] + [r["start"] for r in recitations if r["start"] >= u["end"] - 0.3])
        aligned = align.has_words(u)
        ars = [i for i, (kind, _, _) in enumerate(parts) if kind == "ar"]
        source_tokens = [_ar_key(w) for w in u["ar"].split() if _ar_key(w)]
        first_formula = [_ar_key(w) for w in parts[ars[0]][1].split() if _ar_key(w)] if ars else []
        last_formula = [_ar_key(w) for w in parts[ars[-1]][1].split() if _ar_key(w)] if ars else []
        opens = (ars and not any(_has_text(t) for kind, t, _ in parts[:ars[0]])
                 and source_tokens[:len(first_formula)] == first_formula)
        closes = (ars and not any(_has_text(t) for kind, t, _ in parts[ars[-1] + 1:])
                  and source_tokens[-len(last_formula):] == last_formula)
        for pi, (kind, text, _) in enumerate(parts):   # in order: each formula is looked for after the one before
            span = dhikr_span(job, u, text, cursor) if kind == "ar" else None
            if span:
                t0, t1, lo_w, hi_w = span
                # Whisper's timings ran early: the end, and the next word, too. Aligned words are measured from the
                # voice itself and have no lag to correct.
                lag = 0.0 if aligned else word_lag(job, t0)
                t1, hi_w = t1 + lag, hi_w + lag
                if opens and pi == ars[0]:
                    t0, lo_w = min(t0, u["start"]), min(lo_w, max(prev_end, u["start"] - SNAP_REACH_S))
                if closes and pi == ars[-1]:
                    t1, hi_w = max(t1, u["end"]), max(hi_w, next_start - 0.05)
                span = snap_to_pauses(job, t0, t1, lo=max(floor, lo_w), hi=min(hi_w, next_start - 0.05)) + (span[1],)
                cursor = span[2]
            spans.append(span)
        if not any(spans):
            out.append(("line", u))
            continue
        start_out = len(out)
        en, t = "", u["start"]
        for (kind, text, meaning), span in zip(parts, spans):
            if kind == "ar" and span:
                s0 = max(span[0], floor)               # word timings of neighbours overlap by a few ms
                if _has_text(en):
                    s0 = max(s0, t)
                if _has_text(en) and _too_short_to_voice(en, s0 - t, s, lang):
                    # No time to say it: its Arabic plays with the kept piece («مهين» before the dua), and its
                    # meaning moves to the English said before it in this line; only with none does the Arabic
                    # carry it ("So His saying," then «فقوله تعالى»), the subtitle still showing it
                    lead = _said(job, source_lines, u.get("speaker", "S1"), t, s0, lead_words)
                    text = f"{lead} {text}".strip()
                    if not carry(spoken(en), start_out):
                        meaning = f"{spoken(en).strip()} {meaning}".strip()
                    s0, en = t, ""
                if _has_text(en) and (s0 - t >= MIN_EN_GAP_S or len(en.split()) > 2):
                    s0 = max(s0, t + MIN_EN_GAP_S)     # real narration is never dropped: it gets its moment
                    out.append(("en", u, t, s0, en))
                elif _has_text(en):
                    # A connector with no room in the audio ("then" between two verses): the original already says
                    # it (ثم), so the recitations join and the English word is left out.
                    log(f"Dhikr: left out \u201c{en.strip()[:40]}\u201d between two recitations (no room for it)")
                out.append(("ar", u, s0, max(span[1], s0), text, meaning, span[2]))
                en, t = "", max(span[1], s0)
                floor = t
            else:
                en += (" " + meaning + " ") if kind == "ar" else text
        if (_has_text(en) and len(out) > start_out and out[-1][0] == "ar" and out[-1][1] is u
                and _too_short_to_voice(en, u["end"] - t, s, lang)):
            # "said:" after صلى الله عليه وسلم with no time of its own: the original's «قال» plays on
            m = out[-1]
            tail = _said(job, source_lines, u.get("speaker", "S1"), t, u["end"], lead_words)
            moved = carry(spoken(en), start_out)
            out[-1] = ("ar", u, m[2], max(m[3], u["end"]), f"{m[4]} {tail}".strip(),
                       m[5] if moved else f"{m[5]} {spoken(en).strip()}", m[6])
            en = ""
        if _has_text(en):
            out.append(("en", u, t, u["end"], en))
        if any(x[0] == "en" and x[3] - x[2] < MIN_EN_GAP_S and len(language_words(spoken(x[4]))) > 2
               for x in out[start_out:]):
            # A missed/repeated formula must not put a full translated phrase in
            # the last few milliseconds. Keep every word in its parent interval.
            del out[start_out:]
            out.append(("line", u))
            log(f"Dhikr: line {u['id']} has no safe room for a partial split; keeping its full translation for review")
            continue
        changed = True
    if not changed:
        return False
    merged = []
    for x in out:                                      # one run of dhikr = one line
        if x[0] == "ar" and merged and merged[-1][0] == "ar" and x[2] - merged[-1][3] <= 2.0:
            m = merged[-1]
            merged[-1] = ("ar", m[1], m[2], max(m[3], x[3]), m[4] + " " + x[4], m[5] + " " + x[5], x[6])
        else:
            merged.append(x)
    ledgers = {speaker: _source_word_ledger(job, speaker) for speaker in {u.get("speaker", "S1") for u in job.units}}
    corrected = {}

    def corrected_words(parent):
        identity = (parent["speaker"], parent["start"], parent["end"], parent["ar"])
        if identity not in corrected:
            timed = [(w["start"], w["end"], "".join(n for _, n in _norm_words(w["word"])))
                     for w in ledgers[parent["speaker"]]]
            corrected[identity] = _align_words(dict(parent, text=parent["ar"]), timed)
        return corrected[identity]

    def heard(a, b, speaker):
        words = ledgers[speaker]
        return " ".join(w["word"].strip() for w in words if a <= (w["start"] + w["end"]) / 2 < b)

    drop = ("tts", "place", "dub_end", "speedup", "say", "say_for", "segs", "en_before_shorten", "keep_original")
    units = []
    for x in merged:
        if x[0] == "line":
            units.append(x[1])
            continue
        base = {k: v for k, v in x[1].items() if k not in drop}
        if x[0] == "en":
            a, b = x[2], x[3]
            said = align.words_between(source_lines, a, b, base.get("speaker", "S1")) if align.has_words(x[1]) else []
            en = re.sub(r"^[\s.,;:!?،]+", "", re.sub(r"\s{2,}", " ", x[4])).strip()
            proofed = (" ".join(w[2] for w in said) if said else
                       " ".join(w["word"].strip() for w in corrected_words(x[1]) if a <= (w["start"] + w["end"]) / 2 < b))
            piece = dict(base, start=round(a, 3), end=round(b, 3), en=en, ar=proofed or x[1]["ar"],
                         ar_asr=heard(a, b, base["speaker"]) or x[1].get("ar_asr", ""), warnings=[])
            if (id(x[1]), x[2]) in carried:
                piece["carried"] = True            # words moved in: smooth_carried rewrites it to read naturally
        else:
            a, b = max(0.0, x[2]), x[3]
            said = align.words_between(source_lines, a, b, base.get("speaker", "S1")) if align.has_words(x[1]) else []
            piece = dict(base, start=round(a, 3), end=round(b, 3), ar=" ".join(w[2] for w in said) or x[4],
                         ar_asr=heard(a, b, base["speaker"]), en=x[5], keep_original=True, warnings=[])
        align.set_words(piece, said)
        units.append(piece)
    # Safety net: lines must run forward in time. Small overlaps from word timings are clamped; a piece that would
    # still run backwards is dropped if it is English, and only a kept recitation that can't be placed goes back to
    # being voiced as its meaning (never the whole video).
    fixed = []
    for x in units:
        if fixed and x["start"] < fixed[-1]["start"]:
            if x["start"] < fixed[-1]["start"] - 0.5:
                if x.get("keep_original"):
                    log(f"Dhikr: couldn't place \u201c{x['ar'][:30]}\u201d in order; its meaning is voiced instead")
                    x = dict(x, keep_original=False, en=x["en"])
                else:
                    continue
            x = dict(x, start=fixed[-1]["start"])
        x["end"] = max(x["end"], x["start"])
        if not x.get("keep_original") and x["end"] - x["start"] < 0.05 and fixed:
            continue                                   # an English piece with no time left: dropped
        fixed.append(x)
    units = fixed
    for i, u in enumerate(units, 1):
        u["id"] = i
        if u.get("keep_original") and i < len(units):
            u["end"] = round(min(u["end"], units[i]["start"]), 3)     # never runs into the next line
    job.data["units"] = units
    job.save()
    kept = [u for u in units if u.get("keep_original")]
    log("Dhikr kept in Arabic: " + ", ".join(f"{u['start']:.1f}-{u['end']:.1f}s" for u in kept))
    return True


def _wav_at_sr(wav_bytes, job: Job):
    a, sr = sf.read(io.BytesIO(wav_bytes), dtype="float32")
    if a.ndim > 1:
        a = a.mean(axis=1)
    if sr != SR:
        src, out = job.path("work", "rs_in.wav"), job.path("work", "rs_out.wav")
        sf.write(src, a, sr)
        ffmpeg("-i", src, "-ar", SR, "-ac", 1, out)
        a = sf.read(out, dtype="float32")[0]
    return a


LEVEL_VOICED_DB = 30.0     # frames this far under a piece's loudest are its pauses, not its speech
LEVEL_MAX_GAIN_DB = 12.0   # a kept piece is raised at most this much


def _to_level(a):
    """One piece of a line at the same speech level as the others, so Arabic and English pieces match. Measured on
    its speech only and raised at most LEVEL_MAX_GAIN_DB: a kept «بصير» of 0.5 s in a 1.75 s cut was mostly
    denoised silence, its 70th percentile sat in that silence, and it came out 39 dB up with a peak of 45; the
    whole dub track was then turned down to fit that peak and played almost silent (job youtube_com_20261105-223406,
    run 16)."""
    fr = int(SR * 0.05)
    n = len(a) // fr
    if n < 2:
        return a
    db = 20 * np.log10(np.sqrt((a[:n * fr].reshape(n, fr) ** 2).mean(1) + 1e-12))
    voiced = db[db >= db.max() - LEVEL_VOICED_DB]
    gain = min(LEVEL_MAX_GAIN_DB, LEVEL_DB - float(np.percentile(voiced, 70)))
    return a * 10 ** (gain / 20)


CHUNK_LETTERS = 60         # Chatterbox gets a long line in sentence-chunks of about this many letters


def _chunks(text):
    """A long line cut at its sentence breaks into chunks of about CHUNK_LETTERS letters (tashkeel not counted).
    Chatterbox loses its voice towards the end of long text and whispers it (job 20261020-165619, line 2)."""
    letters = lambda t: len(re.sub(r"[\W\d_ً-ْٰ]", "", t))
    if letters(text) <= CHUNK_LETTERS * 1.3:
        return [text]
    sents = [x for x in re.split(r"(?<=[.!?؟،,;:۔])\s+|(?<=[。！？；，])", text.strip()) if x.strip()]   # 。 has no space after
    out = []
    for x in sents:
        if out and letters(out[-1]) + letters(x) <= CHUNK_LETTERS:
            out[-1] += " " + x
        else:
            out.append(x)
    return out


def steady_tones(wav_bytes):
    """Frequencies (Hz) of steady whines in a take: a narrow band standing 15 dB above its neighbours (+-150 Hz) in
    over half the take and in 90% of its pauses. Speech harmonics glide and stop in pauses; a whine does neither.
    Higgs turned a faint hum in the voice sample into a loud ~490 Hz tone on job 20261019-201357, line 3; none of
    200 normal takes from the batch were flagged."""
    try:
        a, sr = sf.read(io.BytesIO(wav_bytes), dtype="float32")
    except RuntimeError:
        return []
    a = a.mean(axis=1) if a.ndim > 1 else a
    n, hop = 2048, 1024
    if len(a) < n * 8:
        return []
    frames = np.stack([a[k:k + n] * np.hanning(n) for k in range(0, len(a) - n, hop)])
    spec = 20 * np.log10(np.abs(np.fft.rfft(frames, axis=1)) + 1e-9)
    fq = np.fft.rfftfreq(n, 1 / sr)
    k = int(150 / (sr / n))
    kern = np.ones(2 * k + 1) / (2 * k + 1)
    local = np.apply_along_axis(lambda r: np.convolve(np.pad(r, k, mode="edge"), kern, mode="valid"), 1, spec)
    on = (spec - local) > 15
    level = 20 * np.log10(np.sqrt((frames ** 2).mean(1)) + 1e-9)
    quiet = level < np.percentile(level, 30)
    hits = [int(fq[b]) for b in np.flatnonzero((fq > 300) & (fq < 6000))
            if on[:, b].mean() > 0.5 and quiet.any() and on[quiet, b].mean() > 0.9]   # a whine never stops in pauses
    merged = []
    for h in hits:
        if not merged or h - merged[-1] > 40:
            merged.append(h)
    return merged


# The take checks are kept loose on purpose: each was found on one clip, and they must only catch clear failures,
# not shape every voice to that clip.
MAX_WHISPER_S = 2.5       # a take whispering this long (at a stretch) is voiced again


def whispered_run(wav_bytes):
    """Seconds of the longest run of whispered speech in a take: quarter-seconds clearly quieter than its normal speech
    (12-32 dB below) but not silent. Voice engines now and then whisper the end of a line (Chatterbox, job
    20261020-165619 line 2: 9 s of it), which levelling then turns into a loud, muffled mumble."""
    try:
        a, sr = sf.read(io.BytesIO(wav_bytes), dtype="float32")
    except RuntimeError:
        return 0.0
    a = a.mean(axis=1) if a.ndim > 1 else a
    fr = int(sr * 0.25)
    n = len(a) // fr
    if n < 8:
        return 0.0
    db = 20 * np.log10(np.sqrt((a[:n * fr].reshape(n, fr) ** 2).mean(1)) + 1e-9)
    speech = np.percentile(db, 75)
    best = run = 0
    for weak in (db < speech - 12) & (db > speech - 32):
        run = run + 1 if weak else 0
        best = max(best, run)
    return best * 0.25


# Voice match: Resemble VoiceEncoder similarity of a take to the speaker's own voice. On job 20261019-185523 good
# Higgs clones scored 0.79-0.90 and the take that came out in another voice 0.63.
VOICE_MATCH_MIN = 0.68
LINE_ONLY_MAX_S = 20.0         # Chatterbox "strongest emotion": at most this much of the line's own audio
LINE_ONLY_MIN_S = 2.5          # ... and a line shorter than this is too little to clone the voice from
# "Follow each line's emotion", every engine: each line is voiced from that line's own Arabic alone, at its real
# loudness, with its Arabic transcript. The blended sample (usual calm sample + the line's end, loudness matched) made
# Fish average toward calm: the crying after 1:00 in job 20261027-190621 came out at the usual level; voiced from the
# line alone it followed him (Manaf: "much better", run #13). Only a line too short to clone from gets the blend.
LINE_MIN_S = 1.5
LINE_REF_MAX_S = 10.0          # Higgs per-line reference: at most this much of the line's own audio
VOICE_TAKES = 3


FOREIGN_WORDS_MIN = 0.3     # share of a non-English line's words a take must be heard saying
ENGLISH_WORDS_MIN = 0.6     # a take the language guess calls Arabic is still English if heard saying this much of its line
WORDS_SAID_FLOOR = 0.5      # ... when no take reaches that, the fullest is kept if it said at least this much
WORDS_SAID_MIN = 0.75      # share of its line's words a Latin-script take must be heard saying, or it left words out


def fitting_size(text, lang):
    """Timing budgets use characters when whitespace cannot identify spoken words."""
    if lang in ("zh", "ja", "th"):
        return max(1, sum(c.isalpha() for c in spoken(text)))
    return max(1, len(language_words(text)))


def language_words(text):
    """Unicode words, ignoring accents/diacritics without dropping Urdu or Arabic letters."""
    import unicodedata
    text = "".join(c for c in unicodedata.normalize("NFKD", (text or "").lower())
                   if not unicodedata.combining(c))
    return re.findall(r"[^\W\d_]+", text, flags=re.UNICODE)


def words_said(expected, heard, language=""):
    """Share of the expected line's words (3+ letters, accents and quotes ignored) that were heard, matching on the
    first 4 letters so a small Whisper's spelling slips still count."""
    def words(t):
        tokens = language_words(t)
        if language == "ur":
            # Whisper mixes Arabic and Urdu spellings, especially in religious phrases.
            # Compare equivalent yeh/heh forms, preserving distinct Urdu letters such as ے and ھ.
            forms = str.maketrans({"ی": "ي", "ى": "ي", "ہ": "ه"})
            tokens = [w.translate(forms) for w in tokens]
        return [w for w in tokens if len(w) >= 3]
    exp, got = words(spoken(expected)), {w[:4] for w in words(heard)}
    if len(exp) < 3:            # too few words to judge (a small Whisper misses a word in three)
        return 1.0
    return sum(w[:4] in got for w in exp) / len(exp)


URDU_LETTERS_MIN = 0.6      # Urdu, Chinese: how closely the letters heard follow the line's letters (0-1)
LETTER_CHECKED = ("ur", "zh", "ja", "ko", "th", "fa", "bn", "hi")
# Chinese: 3 Higgs takes 0.50-0.87, the same lines' Arabic heard as Chinese 0.00-0.11 (the checker garbles names)
LETTERS_MIN = {"ur": URDU_LETTERS_MIN, "zh": 0.35, "ja": 0.35, "ko": 0.35,
               "th": 0.35, "fa": 0.6, "bn": 0.35, "hi": 0.35}
_UR_FORMS = str.maketrans({"ی": "ي", "ى": "ي", "ے": "ي", "ہ": "ه", "ۀ": "ه", "ة": "ه", "ھ": "ه", "ک": "ك", "گ": "ك",
                           "أ": "ا", "إ": "ا", "آ": "ا", "ٰ": "", "ؤ": "و", "ئ": "ي"})


def letters_said(expected, heard):
    """0-1: how closely the letters heard (spaces ignored) follow the line's letters, in order. For Urdu, where the
    small Whisper runs words together ("کسات" for "کے ساتھ", "مداخل" for "میں داخل"), so a word match fails good
    takes. Calibrated on 12 Urdu takes (0.72-1.0) against the same lines' Arabic heard as Urdu (0.11-0.50): a take
    where Higgs repeats its Arabic sample scores low."""
    import difflib
    e = "".join(language_words(spoken(expected))).translate(_UR_FORMS)
    h = "".join(language_words(heard)).translate(_UR_FORMS)
    if len(e) < 8:              # too short to judge
        return 1.0
    # autojunk off: over 200 letters it drops every common letter as "junk", and in Urdu that is nearly all of them
    # (a 292-letter line said word for word scored 0.10; job youtube_com_20261029-000850 line 2)
    return difflib.SequenceMatcher(None, e, h, autojunk=False).ratio() if h else 0.0


# Latin-script languages: the letters heard, in order, against the line's. Bosnian takes that said their line were
# heard as "Allahom až, denem dalje postljedim…" (word match 11-33%, letters 0.69-0.78); the line's Arabic du'a heard
# as Bosnian scored 0.41-0.42 (youtube_com_20261029-004716 line 1).
LATIN_LETTERS_MIN = 0.6


def latin_letters_said(expected, heard):
    import difflib
    e = "".join(_latin(w) for w in language_words(spoken(expected)))
    h = "".join(_latin(w) for w in language_words(heard))
    if len(e) < 8:
        return 1.0
    return difflib.SequenceMatcher(None, e, h, autojunk=False).ratio() if h else 0.0


RUN_ON_S = 2.0         # a take with this much voice after its line's last words keeps talking: cut there
RUN_ON_WORDS = 2        # ... or with this many words heard after a pause that aren't in the line
RUN_ON_PAUSE_S = 0.5    # (a mishearing of the last words follows on at once; an echo or babble comes after a pause)
RUN_ON_KEEP_S = 0.35    # ... keeping this much after the last word
RUN_ON_LANGS = ("en", "fr", "es", "pt", "de", "bs")     # Latin-script words the checker's timings can be matched on


def _latin(w):
    import unicodedata
    w = "".join(c for c in unicodedata.normalize("NFKD", w.lower()) if not unicodedata.combining(c))
    return re.sub(r"[^a-z]", "", w)


def run_on_cut(wav_bytes, expected, words):
    """Where to cut a take that keeps talking after its line (Higgs sometimes runs on into babble, carried by the
    speaker's Arabic sample: job 20261019-232624-3 line 2, 6 s of "Sayyid al-Raka…" after "…Allah loves you").
    words: the checker's [(start, end, word)]. None when the take stops with its line or the last words aren't
    found. Calibrated on 215 English takes: 2 s or more of voice after the line, or 2+ words after a pause that
    aren't in the line, flagged 4, all real faults: babble, the line's last Arabic word echoed («لماذا» x4, job
    20261019-232631 line 2), part of the line said again, a take of the wrong line. Mishearings of the last words
    ("All-Wise" heard as "always") follow on without a pause and are left alone."""
    tail_words = [_latin(x) for x in spoken(expected).split() if len(_latin(x)) >= 2][-3:]
    if not tail_words or not words:
        return None
    end = next((e for s_, e, w in reversed(words) if _latin(w)[:4] in {t[:4] for t in tail_words}), None)
    if end is None:
        return None
    in_line = {w[:4] for w in (_latin(x) for x in spoken(expected).split()) if w}
    extra = [w for s_, e_, w in words if s_ >= end + RUN_ON_PAUSE_S and _latin(w) and _latin(w)[:4] not in in_line]
    if len(extra) >= RUN_ON_WORDS:
        return end + RUN_ON_KEEP_S
    y, sr = sf.read(io.BytesIO(wav_bytes), dtype="float32")
    y = y.mean(axis=1) if y.ndim > 1 else y
    hop = int(0.02 * sr)
    db = 20 * np.log10(np.array([np.sqrt(np.mean(y[i:i + hop] ** 2) + 1e-12) for i in range(0, len(y) - hop, hop)]) + 1e-12)
    if not len(db):
        return None
    gate = max(-45.0, float(np.percentile(db, 90)) - 25)
    voiced_after = float((db[int(end / 0.02):] > gate).sum()) * 0.02
    return end + RUN_ON_KEEP_S if voiced_after >= RUN_ON_S else None


def _cut_wav(wav_bytes, at):
    y, sr = sf.read(io.BytesIO(wav_bytes), dtype="float32")
    y = y[:int(at * sr)].copy()
    fade = min(len(y), int(0.08 * sr))
    if fade:
        y[-fade:] *= np.linspace(1, 0, fade, dtype=np.float32)[:, None] if y.ndim > 1 else np.linspace(1, 0, fade, dtype=np.float32)
    buf = io.BytesIO()
    sf.write(buf, y, sr, format="WAV", subtype="FLOAT")
    return buf.getvalue()


def follows_line(v):
    """Whether this voice is cloned line by line from each line's own audio (for its emotion): every engine, on
    unless "Follow each line's emotion" is switched off."""
    return v.get("follow_line", True) is not False


class Voicer:
    """Voices lines with IndexTTS / Chatterbox / Breeze, preparing each speaker's voice sample once.

    voice "anchor" (the default): the speaker's voice speaking native English. A stock English voice (base_voice)
    reads ANCHOR_TEXT and voice conversion gives it the speaker's timbre; the engine clones from that "anchor",
    so it copies the speaker's sound but English pronunciation, not the Arabic accent. final_vc converts each line
    to the speaker's clean voice afterwards as well (closer timbre, slightly less natural).
    voice "clone" copies the speaker from the video, accent included. voice "clone_neutral" voices the line with
    a stock English voice and converts it to the speaker's timbre afterwards."""

    def __init__(self, job: Job, s: Settings, log=print):
        from . import engines
        self.job, self.s, self.log, self.engines = job, s, log, engines
        self.sw = SpeechWorker(s.speech_url)
        self.clones, self.urls, self.ref_text = {}, {}, ""
        self.cleans, self.anchors = {}, {}

    def voice_of(self, u):
        voice = next(iter(self.s.voices.values()))      # one setting for every speaker; clone_of keeps each one's voice
        target = target_language(direction(self.job))
        voice_engine(target, voice.get("engine"))
        if voice.get("lang") != target:
            voice = {**voice, "lang": target}
        return voice

    def clone_of(self, u):
        if u["speaker"] not in self.clones:
            self.clones[u["speaker"]] = clone_reference(self.job, u["speaker"], src=self.ref_source())
        return self.clones[u["speaker"]]

    def ref_source(self):
        """The audio the voice samples are cut from (voice_source): voice-only when the sample is to be clean."""
        if not hasattr(self, "_ref_source"):
            settings = getattr(self, "s", None)
            self._ref_source = (voice_source(self.job, settings, getattr(self, "log", print)) if settings
                                else self.job.path("work", "audio24k.wav"))
        return self._ref_source

    def line_ref_path(self, u, base):
        """Reference caches follow the exact source span, audio and speaker sample."""
        source = self.ref_source()
        stat = source.stat()
        signature = (stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns)
        cached = getattr(self, "_line_ref_source", None)
        if cached is None or cached[0] != signature:
            digest = hashlib.sha256()
            with source.open("rb") as audio:
                while chunk := audio.read(1024 * 1024):
                    digest.update(chunk)
            cached = self._line_ref_source = (signature, digest.hexdigest())
        identity = [u["speaker"], u["start"], u["end"], LINE_REF_MAX_S, cached[1],
                    hashlib.sha256(base.read_bytes()).hexdigest()]
        key = hashlib.sha256(json.dumps(identity).encode()).hexdigest()[:20]
        return self.job.path("work", f"ref_line_{u['id']:04d}_{key}.wav")

    def line_ref(self, u):
        """Higgs "follow each line's emotion": the speaker's usual voice sample, a short pause, then this line's own
        original Arabic (its last LINE_REF_MAX_S seconds). Higgs has no emotion setting and carries on most from
        the end of its reference, so it picks up the energy and pace of this moment while the long sample keeps the
        voice. Falls back to the usual sample when the line can't be cut."""
        base, base_text = self.clone_of(u)
        try:
            out = self.line_ref_path(u, base)
        except OSError as e:
            self.log(f"  line {u['id']}: couldn't check its source reference ({str(e)[:100]}), using the usual one")
            return base, base_text
        if not out.exists():
            try:
                a, sr = sf.read(base, dtype="float32")
                if a.ndim > 1:
                    a = a.mean(axis=1)
                t0 = max(u["start"], u["end"] - LINE_REF_MAX_S)
                line = original_slice(self.job, t0, u["end"], src=self.ref_source())
                if sr != SR:
                    line = np.interp(np.arange(0, len(line), SR / sr), np.arange(len(line)), line).astype(np.float32)
                line = line * (np.sqrt((a ** 2).mean()) / max(1e-6, np.sqrt((line ** 2).mean())))   # same loudness
                sf.write(out, np.concatenate([a, np.zeros(int(0.3 * sr), dtype=np.float32), line]), sr)
            except Exception as e:  # noqa: BLE001 - the usual sample still works
                self.log(f"  line {u['id']}: couldn't build its own reference ({str(e)[:100]}), using the usual one")
                return base, base_text
        t0 = max(u["start"], u["end"] - LINE_REF_MAX_S)
        said = u["ar"] if t0 <= u["start"] else " ".join(
            w["word"].strip() for w in _asr_words(self.job) if t0 - 0.05 <= w["start"] < u["end"])   # the words in the cut
        return out, f"{base_text} {said or u['ar']}".strip()

    def line_only_ref(self, u, min_s=None):
        """Chatterbox "strongest emotion": the voice sample is this line's own original audio alone (its last
        LINE_ONLY_MAX_S seconds, voice-only when the sample is to be clean), so the English carries that moment's
        crying, urgency or softness. On the crying sermon (job 20261024-022025) this scored 8.1 on the emotion
        measure against 3.6 for Higgs (original 10.6), voice match 0.83. A line too short to clone from uses the
        blended sample instead."""
        if u["end"] - u["start"] < (LINE_ONLY_MIN_S if min_s is None else min_s):
            return self.line_ref(u)
        src = self.ref_source()
        a = max(u["start"], u["end"] - LINE_ONLY_MAX_S)
        out = self.job.path("work", f"ref_lineonly_{u['id']:04d}_{a:.2f}_{u['end']:.2f}_{pathlib.Path(src).stem}.wav")
        if not out.exists():
            sf.write(out, original_slice(self.job, a, u["end"], src=src), SR)
        return out, u["ar"]

    def clean_of(self, u):
        """The speaker's clean voice (timbre target), or their raw clone sample if it can't be separated."""
        if u["speaker"] not in self.cleans:
            self.cleans[u["speaker"]] = speaker_clean(self.job, self.s, u["speaker"], self.log) or self.clone_of(u)[0]
        return self.cleans[u["speaker"]]

    def anchor_of(self, u, v):
        """The speaker's timbre speaking native English, made once per speaker and base voice."""
        base = v.get("base_voice") or "bm_lewis"
        k = (u["speaker"], base)
        if k not in self.anchors:
            out = self.job.path("work", f"anchor_{u['speaker']}_{base}.wav")
            if not out.exists():
                clean = speaker_clean(self.job, self.s, u["speaker"], self.log)
                if clean is None:           # too little of this speaker to copy: the stock voice itself
                    self.anchors[k] = anchor_base(self.sw, base)
                    return self.anchors[k]
                self.log(f"Building {u['speaker']}'s English voice sample…")
                out.write_bytes(self.convert(anchor_base(self.sw, base).read_bytes(), clean))
            self.anchors[k] = out
        return self.anchors[k]

    def refs(self, u, v, plain=False):
        """(voice sample, emotion sample). plain: the usual sample even when the line's own would be used."""
        if v.get("voice") == "anchor":
            voice_ref, self.ref_text = self.anchor_of(u, v), ANCHOR_TEXT
        elif v.get("voice") == "clone" and follows_line(v) and not plain:
            voice_ref, self.ref_text = self.line_only_ref(u, LINE_MIN_S)
        elif v.get("voice") == "clone":
            voice_ref, self.ref_text = self.clone_of(u)
        else:
            stock = v.get("base_voice") or "bm_lewis" if v.get("voice") == "clone_neutral" else v.get("voice") or "bm_lewis"
            voice_ref, self.ref_text = stock_voice_reference(self.sw, stock), VOICE_REF_TEXT
        follow = v.get("engine") == "indextts" and v.get("emotion_from_original", True)
        return voice_ref, (emotion_reference(self.job, u) if follow else None)

    def text_for(self, u, v):
        """(what the engine reads, Breeze instruction). Breeze is directed by the tone MOSS-Audio heard in the
        original line, when 'Follow the heard tone' is on."""
        text = spoken_text(u)
        direction = u["tone"] if v.get("engine") == "breeze" and v.get("follow_tone", True) and u.get("tone") else ""
        if v.get("engine") == "breeze" and v.get("brisk"):
            direction = (direction + " " if direction else "") + "Speak at a brisk, quick pace, with no long pauses."
        return text, direction

    def voice_url(self, engine):
        """The URL of the engine that voices the dub. The first time in a dub, the other voice engines are unloaded
        from the GPU first (engines.make_room_for). Helper calls (voice check, conversion) use url()."""
        if engine not in self.urls:
            self.engines.make_room_for(engine, self.s.speech_url)
        return self.url(engine)

    def url(self, engine):
        if engine not in self.urls:
            if not self.engines.running(engine):        # already up (kept warm, or warmed up after Transcribe): say nothing
                self.log(f"Starting the {engine} voice engine…")
            self.urls[engine] = self.engines.ensure_sidecar(engine, self.s)
        return self.urls[engine]

    def line(self, u, seed=11, v=None):
        """WAV bytes for one line (a dhikr formula still marked in it is voiced as its meaning)."""
        return self._checked(u, seed, v or self.voice_of(u))

    def prefetch_boson(self, units, on_stage=_noop_stage):
        """Prepare references serially, then overlap only Boson's initial network requests."""
        from . import boson
        if not any(v.get("engine") == "boson" for v in self.s.voices.values()):
            return
        key = boson.api_key(self.s)
        if not key:
            raise boson.BosonError("Boson needs an API key (Settings → Services).")
        specs = []
        for index, u in enumerate(units):
            on_stage("tts", 0.)
            if u.get("use_original") or (u.get("keep_original") and self.s.keep_dhikr):
                continue
            v = self.voice_of(u)
            if v["engine"] != "boson":
                continue
            cache = self.key(u, v)
            own = (u.get("tts") or {}).get("wav", "")
            if self.job.path("tts", f"{u['id']:04d}_{cache}.wav").exists() or (
                    own.startswith(f"tts/{u['id']:04d}_{cache}_r") and (self.job.dir / own).exists()):
                continue
            reference, _ = self.refs(u, v)
            specs.append({"id": u["id"], "text": self.text_for(u, v)[0],
                          "language": LANGUAGES[v["lang"]]["iso3"], "reference": reference,
                          "reference_text": self.ref_text,
                          "path": self.job.path("tts", f"{u['id']:04d}_{cache}_boson_raw.wav")})
            if (index + 1) % 16 == 0:
                self.log(f"  preparing Boson voice references: {index + 1}/{len(units)}")
        if specs:
            self.log(f"Boson (Cloud Higgs 3): {len(specs)} line(s), up to {boson.CONCURRENCY} simultaneous requests; completed audio is cached")
            self._boson_batch = boson.Batch(key, specs, heartbeat=lambda: on_stage("tts"))

    def prefetch_boson_retakes(self, units, seed, on_stage=_noop_stage):
        """One extra candidate per remaining line, downloaded together before serial checks."""
        from . import boson
        previous = getattr(self, "_boson_batch", None)
        if previous:
            previous.close()
            self._boson_batch = None
        specs, planned = [], {}
        for unit in units:
            on_stage("tts")
            voice = self.voice_of(unit)
            key = self.key(unit, voice)
            path = self.job.path("tts", f"{unit['id']:04d}_{key}_r{seed}.wav")
            planned[unit["id"]] = (voice, key, path)
            if path.exists():
                continue
            reference, _ = self.refs(unit, voice)
            specs.append({"id": unit["id"], "text": self.text_for(unit, voice)[0],
                          "language": LANGUAGES[voice["lang"]]["iso3"], "reference": reference,
                          "reference_text": self.ref_text, "path": path.with_name(path.stem + "_boson_raw.wav")})
        if specs:
            self.log(f"Boson timing takes: {len(specs)} line(s) together, up to {boson.CONCURRENCY} simultaneous requests")
            self._boson_batch = boson.Batch(boson.api_key(self.s), specs, heartbeat=lambda: on_stage("tts"))
        return planned

    def _checked(self, u, seed, v, text=None):
        """One line (or one English piece of it), checked before it is used:
        - it must be English. A clone copies an Arabic sample, and Higgs with the line's own Arabic at the end of its
          sample sometimes just repeats that Arabic (job 20261019-213330, line 1). Such a take is voiced again; the
          last try uses the usual sample, without the line's Arabic.
        - it must sound like the speaker: a take that drifted into another voice (seen with Higgs on short lines) is
          voiced again with other seeds, up to VOICE_TAKES takes, and the take closest to the speaker is kept.
        self.last_sim is the kept take's voice match."""
        self.last_sim = None
        if not self.s.check_takes:            # checks switched off: the first take is used as it comes
            try:
                return self._take(u, seed, v, text)
            except RuntimeError as error:
                from .boson import BosonError
                if isinstance(error, BosonError):
                    raise
                if v.get("voice") != "clone" or not follows_line(v):
                    raise
                self.log(f"  line {u['id']}: generation failed with its own short sample; retrying with the speaker's usual sample")
                return self._take(u, seed + 1000, v, text, plain=True)
        target = self.clone_of(u)[0] if v.get("voice") in ("clone", "anchor", "clone_neutral") else None
        check_lang = v.get("voice") == "clone"
        follows = check_lang and follows_line(v)
        tries = (VOICE_TAKES if target else 1) + (1 if follows else 0)
        best, last, least, fullest = None, None, None, None
        for k in range(tries):
            plain = follows and k == tries - 1
            try:
                wav = self._take(u, seed + 1000 * k, v, text, plain)
            except RuntimeError as e:
                from .boson import BosonError
                if isinstance(e, BosonError):
                    raise
                if not follows or plain:
                    raise
                # the engine refused the line's own sample (e.g. Higgs: "frame counts do not match" on a very short
                # one): this line uses the usual sample
                self.log(f"  line {u['id']}: the voice engine refused this line's own sample ({str(e)[:80]}); "
                         "using the usual one")
                plain = True
                wav = self._take(u, seed + 1000 * k, v, text, plain)
            last = wav
            if check_lang and not self.right_language(wav, v.get("lang") or "en", text or self.text_for(u, v)[0]):
                action = ("no verified take after all attempts" if k + 1 == tries else
                          "retrying with the usual voice sample" if follows and k + 1 == tries - 1 else
                          "trying another take")
                self.log(f"  line {u['id']}: take {k + 1} did not pass the "
                         f"{LANGUAGES[v.get('lang') or 'en']['name']} speech check; {action}")
                continue
            if check_lang and (v.get("lang") or "en") in RUN_ON_LANGS:
                expected = text or self.text_for(u, v)[0]
                heard = self.heard_words(wav, v.get("lang") or "en")
                said = words_said(expected, " ".join(w for _s, _e, w in heard), v.get("lang") or "en") if heard is not None else 1.0
                if fullest is None or said > fullest[0]:
                    fullest = (said, wav)
                if said < WORDS_SAID_MIN:
                    self.log(f"  line {u['id']}: take {k + 1} left words out ({said:.0%} of the line heard); "
                             "voicing it again")
                    continue
                cut = run_on_cut(wav, expected, heard) if heard else None
                if cut:
                    self.log(f"  line {u['id']}: take {k + 1} kept talking after the line; cut at {cut:.1f}s")
                    wav = last = _cut_wav(wav, cut)
            tones = steady_tones(wav)
            if tones:
                self.log(f"  line {u['id']}: take {k + 1} has a steady whine at {tones} Hz; voicing it again")
                if least is None:
                    least = (99.0, wav)       # kept only if every try fails; the whine is notched out when levelled
                continue
            whisper = whispered_run(wav)
            if least is None or whisper < least[0]:
                least = (whisper, wav)
            if whisper >= MAX_WHISPER_S:
                self.log(f"  line {u['id']}: take {k + 1} turns into a whisper for {whisper:.1f}s; voicing it again")
                continue
            sim = self.similarity(wav, target) if target else None
            if sim is None:
                return wav
            if best is None or sim > best[0]:
                best = (sim, wav)
            if sim >= VOICE_MATCH_MIN:
                break
            self.log(f"  line {u['id']}: take {k + 1} doesn't sound like the speaker (match {sim:.2f}), voicing it again")
        if best is None:
            if least is None and fullest and fullest[0] >= WORDS_SAID_FLOOR:
                # every take passed the language check but "left words out": on a long line the small checker
                # hears a weak language (Bosnian) at 54-72% of good takes; Arabic repeated scores under 0.3
                self.log(f"  line {u['id']}: kept the fullest take ({fullest[0]:.0%} of the line heard); check this line")
                return fullest[1]
            if least is None and check_lang and v.get("lang") not in (None, "en", "ar", "fr"):
                raise RuntimeError(f"Line {u['id']}: the voice did not produce a verified {LANGUAGES[v['lang']]['name']} "
                                   f"take after {tries} attempts. Retry this line.")
            self.log(f"  line {u['id']}: no clean take after {tries} tries; check this line")
            return least[1] if least else fullest[1] if fullest else last
        self.last_sim = best[0]
        return best[1]

    def run_on(self, wav_bytes, lang, expected):
        """Where to cut the take if it keeps talking after its line (run_on_cut), else None. Never fails a dub."""
        heard = self.heard_words(wav_bytes, lang)
        return run_on_cut(wav_bytes, expected, heard) if heard else None

    def heard_words(self, wav_bytes, lang):
        """The checker's [(start, end, word)] for a take, or None when it can't tell (an older speech engine
        without /lang, or a hiccup): the checks that use it then let the take through."""
        tmp = self.job.path("work", "runon_check.wav")
        tmp.write_bytes(wav_bytes)
        try:
            return self.sw.heard_words(tmp, lang)
        except Exception as e:  # noqa: BLE001 - a safeguard; never fail the dub over it
            if not getattr(self, "_heard_warned", False):
                self._heard_warned = True
                self.log(f"  word check unavailable ({str(e)[:120]}); takes aren't checked for left-out words")
            return None
        finally:
            tmp.unlink(missing_ok=True)

    def right_language(self, wav_bytes, lang, expected=""):
        """The take is in the dub's language: English (no more than 25% Arabic letters heard), Arabic, or another
        language (French): heard as that language, it says at least FOREIGN_WORDS_MIN of the line's words. The
        language guess alone calls French full of Arabic names ("Al-Boukhari et Mouslim…") Arabic; a take where
        Higgs repeats its Arabic sample says none of the French words."""
        if lang not in ("ar", "en") and expected:
            tmp = self.job.path("work", "lang_check.wav")
            tmp.write_bytes(wav_bytes)
            try:
                heard = self.sw.heard_as(tmp, lang)
            except Exception:  # noqa: BLE001 - a safeguard; never fail the dub over it
                return True
            finally:
                tmp.unlink(missing_ok=True)
            if lang in LETTER_CHECKED:       # no spaces (Chinese) or words run together (Urdu): letters, in order
                matched, need, what = letters_said(expected, heard), LETTERS_MIN[lang], "letter match"
            else:
                matched, need, what = words_said(expected, heard, language=lang), FOREIGN_WORDS_MIN, "word match"
                if matched < need and latin_letters_said(expected, heard) >= LATIN_LETTERS_MIN:
                    matched = need      # the small checker misspells a weak language word by word (Bosnian)
            if matched < need:
                self.log(f"  {LANGUAGES[lang]['name']} speech check: {matched:.0%} {what} "
                         f"({need:.0%} required). Heard: {heard[:240] or '[no words recognized]'}")
            return matched >= need
        if lang != "ar":
            return self.is_english(wav_bytes, expected)
        tmp = self.job.path("work", "lang_check.wav")
        tmp.write_bytes(wav_bytes)
        try:
            heard = self.sw.language(tmp)
        except Exception:  # noqa: BLE001 - a safeguard; never fail the dub over it
            return True
        finally:
            tmp.unlink(missing_ok=True)
        if not heard:
            return True
        return heard[2] >= 0.5 if len(heard) > 2 and heard[2] is not None else heard[0] == "ar"

    def is_english(self, wav_bytes, expected=""):
        """False when the take is in Arabic. Asked of the speech engine's small CPU Whisper (/lang), which leaves the
        GPU recogniser loaded; an older engine without it transcribes the take instead. True if unsure.
        The language guess goes by the accent: a clone that keeps the sheikh's Arabic accent was called Arabic
        (Fish, job 20261027-190621: 7 of 9 good English takes rejected, every line voiced 2-3 times). So a take
        called Arabic is heard again as English and passes when it says ENGLISH_WORDS_MIN of its line: the takes
        were heard saying 92-100% of their words, the speaker's Arabic itself 0-31%."""
        tmp = self.job.path("work", "lang_check.wav")
        tmp.write_bytes(wav_bytes)
        try:
            heard = self.sw.language(tmp)
            if heard is not None:
                if len(heard) > 2 and heard[2] is not None:
                    english = heard[2] <= 0.25     # Arabic letters in what was said; names in English letters are fine
                else:
                    english = not (heard[0] == "ar" and heard[1] >= 0.5)
                if not english and expected:
                    english = words_said(expected, self.sw.heard_as(tmp, "en"), "en") >= ENGLISH_WORDS_MIN
                return english
            text = self.sw.transcribe_text(tmp, language=None) or ""
        except Exception as e:  # noqa: BLE001 - a safeguard; never fail the dub over it
            self.log(f"  language check unavailable ({str(e)[:120]})")
            return True
        finally:
            tmp.unlink(missing_ok=True)
        arabic = len(re.findall(r"[\u0600-\u06ff]", text))
        latin = len(re.findall(r"[A-Za-z]", text))
        return arabic <= 0.3 * (arabic + latin) if arabic + latin else True

    def similarity(self, wav_bytes, target):
        """0-1, how much the take sounds like the speaker (Chatterbox engine's /voice-sim); None if unavailable."""
        import requests
        try:
            with open(target, "rb") as ref:
                r = requests.post(f"{self.url('chatterbox')}/voice-sim", timeout=120,
                                  files={"audio": ("line.wav", wav_bytes, "audio/wav"), "ref_audio": ref})
            r.raise_for_status()
            return r.json()["sim"]
        except Exception as e:  # noqa: BLE001 - the check is a safeguard; never fail the dub over it
            self.log(f"  voice match check unavailable ({str(e)[:120]})")
            return None

    def _take(self, u, seed, v, text=None, plain=False):
        """One take of a line (or of the given English piece of it)."""
        voice_ref, emo_ref = self.refs(u, v, plain)
        line_text, instruction = self.text_for(u, v)
        text = text or line_text
        chunks = _chunks(text) if v["engine"] == "chatterbox" else [text]
        if v["engine"] == "boson":
            from . import boson
            batch = getattr(self, "_boson_batch", None)
            wav = batch.take(u["id"]) if batch and not plain and text == line_text else None
            if wav is None:
                wav = boson.speak(boson.api_key(self.s), text, LANGUAGES[v.get("lang") or "en"]["iso3"],
                                  voice_ref, self.ref_text)
        elif len(chunks) == 1:
            wav = _expressive(self.voice_url(v["engine"]), v["engine"], text, v, voice_ref, emo_ref, seed,
                              ref_text=self.ref_text, instruction=instruction, log=self.log,
                              reference_fallback=v.get("voice") == "clone" and follows_line(v) and not plain)
        else:                  # long line: each sentence-chunk voiced on its own, joined with a short breath
            parts = [_wav_at_sr(_expressive(self.voice_url(v["engine"]), v["engine"], c, v, voice_ref, emo_ref, seed,
                                            ref_text=self.ref_text, instruction=instruction, log=self.log), self.job) for c in chunks]
            gap = np.zeros(int(0.18 * SR), dtype=np.float32)
            buf = io.BytesIO()
            sf.write(buf, np.concatenate([x for p in parts for x in (p, gap)][:-1]), SR, format="WAV", subtype="FLOAT")
            wav = buf.getvalue()
        if v.get("voice") == "clone_neutral" or (v.get("voice") == "anchor" and v.get("final_vc")):
            wav = self.convert(wav, self.clean_of(u))
        speed = float(v.get("speed") or 1.0)
        if v["engine"] != "indextts" and abs(speed - 1.0) > 0.01:     # only IndexTTS has its own speed control
            wav = self.stretch(wav, speed)
        return squeeze_pauses(wav, arabic_pause_cap(u)) if self.s.squeeze_pauses else wav

    def stretch(self, wav_bytes, speed):
        """Faster or slower without changing the pitch (ffmpeg atempo, 0.5-2x)."""
        src, out = self.job.path("work", "stretch_in.wav"), self.job.path("work", "stretch_out.wav")
        src.write_bytes(wav_bytes)
        ffmpeg("-i", src, "-filter:a", f"atempo={max(0.5, min(2.0, speed)):.3f}", out)
        data = out.read_bytes()
        src.unlink(missing_ok=True)
        out.unlink(missing_ok=True)
        return data

    def convert(self, wav_bytes, target):
        """Chatterbox voice conversion: same words and delivery, the target's voice."""
        import requests
        with open(target, "rb") as ref:
            r = requests.post(f"{self.url('chatterbox')}/vc", files={"audio": ("line.wav", wav_bytes, "audio/wav"),
                                                                     "ref_audio": ref}, timeout=900)
        if r.status_code >= 400:
            raise RuntimeError(f"voice conversion: {r.text[:300]}")
        return r.content

    def key(self, u, v):
        """Cache key: changes when the text, the voice settings or either sample changes."""
        voice_ref, emo_ref = self.refs(u, v)
        emotion_key = hashlib.sha256(emo_ref.read_bytes()).hexdigest() if emo_ref else False
        knobs = [hashlib.sha1(voice_ref.read_bytes()).hexdigest()[:8], emotion_key, self.s.squeeze_pauses]
        if v.get("engine") == "boson":
            from .boson import MODEL
            knobs.extend([MODEL, self.ref_text, "normalize:false"])
        if self.s.keep_dhikr and DHIKR_RE.search(u["en"]):
            knobs.append(u["en"])                     # which words play from the original
        if v.get("voice") == "clone_neutral" or (v.get("voice") == "anchor" and v.get("final_vc")):
            knobs.append(hashlib.sha1(self.clean_of(u).read_bytes()).hexdigest()[:8])
        return hashlib.sha1(json.dumps([self.text_for(u, v), v, knobs], sort_keys=True).encode()).hexdigest()[:10]

    def close(self):
        batch = getattr(self, "_boson_batch", None)
        if batch:
            batch.close()
            self._boson_batch = None
        if self.s.free_vram_between_stages:
            self.sw.unload()
            if self.urls:
                self.engines.unload_sidecars()


def revoice_line(job: Job, s: Settings, uid, log=print):
    """Voice one line again with fresh seeds (still checked against the speaker), for a take that sounds wrong.
    The new take is saved next to the old one and used from now on; the track needs a re-render to include it."""
    import random
    u = next(x for x in job.units if x["id"] == int(uid))
    vo = Voicer(job, s, log)
    v = vo.voice_of(u)
    seed = random.randint(1, 10 ** 6)
    wav = job.path("tts", f"{u['id']:04d}_{vo.key(u, v)}_r{seed}.wav")
    wav.write_bytes(vo.line(u, seed=seed, v=v))
    old = (u.get("tts") or {}).get("wav")
    u["tts"] = {"id": u["id"], "wav": wav.relative_to(job.dir).as_posix(), "sim": vo.last_sim}
    job.save()
    vo.close()
    log(f"line {u['id']}: new take" + (f", voice match {vo.last_sim:.2f}" if vo.last_sim is not None else "")
        + (f" (was {old})" if old else ""))
    return u["tts"]


MAX_JOIN_S = 30.0          # lines joined so a sentence is voiced in one take stay under this long


def _ends_sentence(text):
    return bool(re.search(r"[.?!…؟۔。？！।॥][\"'”’)\]」』）》]*\s*$", (text or "").strip()))


def join_split_sentences(job: Job, log=print):
    """A line that ends mid-sentence is joined with the next one before voicing, again and again until the sentence
    is complete (same speaker, no kept recitation, together under MAX_JOIN_S). Voiced apart, the first half ends on a
    finished-sounding fall and the second starts afresh: an audible snap (job 20261019-201357: "...You have done
    well, or" / "he said: You have done right"). About 1 line in 5 ended mid-sentence in the overnight batch."""
    if target_language(direction(job)) == "th":
        # Thai normally separates sentences with spacing, not full stops.
        # A missing Latin stop cannot establish that the source line is incomplete.
        return False
    units, out, joined = job.units, [], 0
    for u in units:
        prev = out[-1] if out else None
        if (prev and not _ends_sentence(prev["en"]) and prev["speaker"] == u["speaker"]
                and not prev.get("keep_original") and not u.get("keep_original")
                and not prev.get("use_original") and not u.get("use_original")
                and not any(r["start"] < u["start"] and r["end"] > prev["end"] - .2
                            for r in job.data.get("recitations") or [])
                and u["end"] - prev["start"] <= MAX_JOIN_S and spoken(u["en"])):
            say = ((prev.get("say") or prev["en"]) + " " + (u.get("say") or u["en"])) if (prev.get("say") or u.get("say")) else ""
            from . import align
            words = (prev["words"] + u["words"]) if align.has_words(prev) and align.has_words(u) else None
            prev.update(end=u["end"], ar=f"{prev['ar']} {u['ar']}".strip(), en=f"{prev['en']} {u['en']}".strip(),
                        ar_asr=f"{prev.get('ar_asr', '')} {u.get('ar_asr', '')}".strip(),
                        ar_in=f"{prev.get('ar_in', prev['ar'])} {u.get('ar_in', u['ar'])}".strip(),
                        segs=joined_segs(prev, u),
                        low_conf=(prev.get("low_conf") or []) + (u.get("low_conf") or []), warnings=[])
            prev["say"], prev["say_for"] = say, prev["en"]
            align.set_words(prev, words)
            for k in ("tts", "place", "dub_end", "speedup"):
                prev.pop(k, None)
            joined += 1
        else:
            out.append(dict(u))
    if not joined:
        return False
    for i, u in enumerate(out, 1):
        u["id"] = i
    job.data["units"] = out
    job.save()
    log(f"Joined {joined} line(s) that ended mid-sentence, so each sentence is voiced in one take")
    return True


def synthesize(job: Job, s: Settings, log=print, on_stage=_noop_stage, prepare_lines=True):
    if prepare_lines:
        from . import align
        align.align_lines(job, s, log)       # lines without word times for their text (older jobs, edits)
        if s.keep_dhikr:
            split_dhikr(job, log, s)
            absorb_short_leadins(job, log, s)
            smooth_carried(job, s, log)
        join_split_sentences(job, log)
    vo = Voicer(job, s, log)
    try:
        # Lines with no words at all (only "♫" for music or a reciter, which the recogniser writes instead of speech)
        # are not voiced. A video with nothing else has nothing to dub.
        todo = [u for u in job.units if u.get("use_original")
                or (spoken(u["en"]) and re.search(r"[^\W\d_]", re.sub(r"\[S\d+\]", "", u.get("ar") or "")))]
        if not todo and not job.data.get("recitations"):
            raise RuntimeError("Nothing to dub: the transcript has no speech, only music or recitation (♫).")
        voiced = {id(u) for u in todo}
        for u in job.units:
            if id(u) not in voiced and u.get("tts"):
                # A line whose text was cleared keeps no take from an earlier run: its old English would still be
                # rendered (job 20261024-102717: Surat al-Asr deleted, its English recitation kept playing).
                u["tts"] = None
        vo.prefetch_boson(todo, on_stage)
        for k, u in enumerate(todo):
            on_stage("tts", k / max(1, len(todo)))
            if u.get("use_original") or (u.get("keep_original") and s.keep_dhikr):
                # "Play the original here" (set by the reviewer on a line, every language), or dhikr: the speaker's own
                # audio, exactly as it was
                # (with "Recitation in the speaker's own voice" off, such a line is voiced in English like any other: its
                # English is the meaning of the recitation)
                original_take(job, u)
                log(f"  line {u['id']}: the speaker's own Arabic ({u['end'] - u['start']:.1f}s)")
                continue
            v = vo.voice_of(u)
            key = vo.key(u, v)
            wav = job.path("tts", f"{u['id']:04d}_{key}.wav")
            sim = (u.get("tts") or {}).get("sim")
            own = (u.get("tts") or {}).get("wav", "")
            if own.startswith(f"tts/{u['id']:04d}_{key}_r") and (job.dir / own).exists():
                wav = job.dir / own                  # a re-take made with "Re-voice" for these same settings: keep it
            elif not wav.exists():
                try:
                    wav.write_bytes(vo.line(u, v=v))
                except BaseException:
                    job.save()  # keep completed takes attached even when a later line fails
                    raise
                sim = vo.last_sim
            need = sf.info(wav).duration / slot_of(job, u)
            note = ""
            if s.fast_retake and need > 1.05 and v["engine"] in ("indextts", "breeze"):
                # Too long for its time even without pauses: voice it again with the engine itself speaking faster
                # (sounds natural), and let the track's speed-up handle only what is left.
                fast = dict(v, brisk=True) if v["engine"] == "breeze" else                 dict(v, speed=round(float(v.get("speed") or 1.0) * min(need, s.max_natural_speed), 3))
                wav2 = job.path("tts", f"{u['id']:04d}_{vo.key(u, fast)}.wav")
                if not wav2.exists():
                    wav2.write_bytes(vo.line(u, v=fast))
                if sf.info(wav2).duration < sf.info(wav).duration:
                    note = f", faster take ({sf.info(wav).duration:.1f}s -> {sf.info(wav2).duration:.1f}s for {slot_of(job, u):.1f}s)"
                    wav = wav2
            u["tts"] = {"id": u["id"], "wav": wav.relative_to(job.dir).as_posix(), "sim": sim}
            if v["engine"] == "boson":
                from .boson import MODEL
                u["tts"].update(provider="boson", model=MODEL)
            who = "own voice" if v.get("voice") == "clone" else v.get("voice")
            log(f"  line {u['id']}: {v['engine']} {who}{note}")
        job.data["stage"] = "synthesized"
        job.save()
    finally:
        vo.close()


# Evens out each voiced line before it goes on the track. Voice-cloning engines (Higgs especially) start a line
# loud and fade over the next seconds, some end on a short loud tail, and every line carries the hiss / room tone
# of its reference clip: heard as volume and noise rising at each line and dropping in the gaps between lines.
# afftdn removes the hiss and short fades remove edge clicks. A line that starts loud and decays gets a straight
# gain tilt (fitted to its speech frames, at most +-10 dB) that flattens the trend, then the whole line gets one fixed
# gain that puts its speech at LEVEL_DB. Nothing reacts moment to moment: rider / gate filters (dynaudnorm, agate)
# were tried and were themselves heard as the volume sinking and swelling around every line.
# Measured on job 20261019-170822: line-to-line spread 0.3 dB, start-to-end drop on the worst lines 9-11 -> ~3 dB.
LEVEL_FILTER = "afftdn=nr=24:nf=-40:tn=1,afade=t=in:d=0.015,areverse,afade=t=in:d=0.04,areverse"
LEVEL_DB = -18.0              # speech level of every line (70th percentile of 50 ms frames, dBFS)
MAX_PAUSE_S, PAUSE_TO_S = 1.0, 0.6   # a pause inside an English take longer than this is cut down to PAUSE_TO_S
LEVEL_TAG = hashlib.sha1(f"{LEVEL_FILTER}|{LEVEL_DB}|tilt|{MAX_PAUSE_S}|notch|voiced12".encode()).hexdigest()[:6]   # a change re-levels lines


def _cap_pauses(wav, sr):
    """Long silences inside a voiced English line cut down to PAUSE_TO_S. Voice clones copy dramatic pauses from
    their sample (2.6 s after "By Allah," on job 231450-2), which in English only sounds like the dub stalled.
    Applied whatever "Shorten long pauses" says; never to the speaker's own kept Arabic."""
    fr = int(sr * 0.02)
    db = _frame_db(wav, fr)
    if len(db) < 10:
        return wav
    quiet = db < max(np.percentile(db, 70) - 30, -60)
    keep, k, n = [], 0, len(db)
    while k < n:
        j = k
        while j < n and quiet[j] == quiet[k]:
            j += 1
        a, b = k * fr, j * fr if j < n else len(wav)
        if quiet[k] and 0 < k and j < n and (j - k) * 0.02 > MAX_PAUSE_S:
            half = int(PAUSE_TO_S * sr / 2)
            keep += [wav[a:a + half], wav[b - half:b]]   # the pause's two ends, so the breath in/out stays
        else:
            keep.append(wav[a:b])
        k = j
    return np.concatenate(keep) if keep else wav


def _frame_db(wav, fr):
    n = len(wav) // fr
    return 20 * np.log10(np.sqrt((wav[:n * fr].reshape(n, fr) ** 2).mean(1) + 1e-12))


def _level_line(wav, sr):
    fr = int(sr * 0.05)
    db = _frame_db(wav, fr)
    if len(db) < 4:
        return wav
    speech = db > np.percentile(db, 70) - 15
    if speech.sum() >= 8:
        n = len(db)
        k, c = np.polyfit(np.flatnonzero(speech), db[speech], 1)
        corr = np.clip(np.median(db[speech]) - (k * np.arange(n) + c), -10, 10)
        wav = wav * np.interp(np.arange(len(wav)), np.arange(n) * fr + fr / 2, 10 ** (corr / 20))
        db = _frame_db(wav, fr)
    return wav * 10 ** ((LEVEL_DB - np.percentile(db, 70)) / 20)


ENHANCER = pathlib.Path(__file__).resolve().parent.parent / "services" / "enhance_voice.py"


def _enhanced_path(job: Job, u):
    src = job.dir / u["tts"]["wav"]
    return src.with_name(f"{src.stem}_re.wav")


def enhance_takes(job: Job, s: Settings, log=print):
    """"Clean the dubbed voice": every voiced line's take through Resemble Enhance (services/enhance_voice.py), once
    per take, in one process for the whole video. Higgs copies the room of its sample, so the English carried the
    original's echo and hiss (job x_com_20261027-153957: sound took as long to fade as in the Arabic, 100-200 ms);
    the afftdn in LEVEL_FILTER and the pop filter can't take that out. A take that fails keeps its raw sound."""
    if not s.enhance_voice or not pathlib.Path(s.enhancer_python).exists():
        return
    todo = []
    for u in job.units:
        t = u.get("tts") or {}
        if not t.get("wav") or t.get("original"):
            continue
        src, dst = job.dir / t["wav"], _enhanced_path(job, u)
        if src.exists() and (not dst.exists() or dst.stat().st_mtime < src.stat().st_mtime):
            todo.append([str(src), str(dst)])
    if not todo:
        return
    log(f"Cleaning the dubbed voice (echo, hiss, clicks) on {len(todo)} line(s)…")
    pairs = job.path("work", "enhance_pairs.json")
    pairs.write_text(json.dumps(todo), encoding="utf-8")
    flags = subprocess.CREATE_NO_WINDOW if hasattr(subprocess, "CREATE_NO_WINDOW") else 0
    p = subprocess.run([s.enhancer_python, str(ENHANCER), str(pairs)], capture_output=True, text=True,
                       encoding="utf-8", errors="replace", creationflags=flags)
    failed = [ln for ln in (p.stdout or "").splitlines() if ln.startswith("fail ")]
    if p.returncode != 0 or failed:
        log(f"  {len(failed) or len(todo)} line(s) kept their raw sound: {(failed[:1] or [(p.stderr or '')[-300:]])[0]}")


def _levelled(job: Job, u, s: Settings = None):
    src = job.dir / u["tts"]["wav"]
    tag = LEVEL_TAG
    clean = _enhanced_path(job, u)
    enhanced = (s is not None and s.enhance_voice and not (u.get("tts") or {}).get("original")
                and clean.exists() and clean.stat().st_mtime >= src.stat().st_mtime)
    if enhanced:                                  # already free of hiss: only the edge fades, no afftdn
        src, tag = clean, f"{LEVEL_TAG}re"
    out = (job.dir / u["tts"]["wav"]).with_name(f"{pathlib.Path(u['tts']['wav']).stem}_lv{tag}.wav")
    if not out.exists() or out.stat().st_mtime < src.stat().st_mtime:
        af = LEVEL_FILTER.split(",", 1)[1] if enhanced else LEVEL_FILTER
        if not (u.get("tts") or {}).get("original"):
            tones = steady_tones(src.read_bytes())    # a whine a voice engine left under the speech: notched out
            af = ",".join([f"bandreject=f={f}:width_type=h:w=40" for f in tones] + [af])
        ffmpeg("-i", src, "-af", af, "-ar", SR, "-ac", 1, out)
        wav, sr = sf.read(out, dtype="float32")
        wav = _to_level(wav) if (u.get("tts") or {}).get("original") else _level_line(_cap_pauses(wav, sr), sr)
        sf.write(out, wav.astype(np.float32), sr, subtype="FLOAT")   # float: peaks over 1 survive
    return out


def _read_line_audio(job: Job, u, s: Settings = None):
    wav, sr = sf.read(_levelled(job, u, s), dtype="float32")
    if wav.ndim > 1:
        wav = wav.mean(axis=1)
    return wav


def _tempo(wav, speed, job: Job):
    if abs(speed - 1.0) < 0.005:
        return wav
    src, out = job.path("work", "fit_in.wav"), job.path("work", "fit.wav")
    sf.write(src, wav, SR)
    ffmpeg("-i", src, "-filter:a", f"atempo={speed:.4f}", "-ar", SR, out)
    return sf.read(out, dtype="float32")[0]


TRACK_PEAK = 1.6           # the dub track's samples stay within this (the render's limiter takes it from there)


def _write_track(job: Job, track):
    """Lines are already at LEVEL_DB, so the track keeps that level. A stretch that would peak far over full scale
    is turned down on its own (half-second windows), never the whole track: scaling everything to the single loudest
    peak made the dub ~6 dB quieter for one sharp transient, and 29 dB quieter (inaudible) for one wrongly levelled
    piece (job youtube_com_20261105-223406, run 16)."""
    over = np.abs(track) > TRACK_PEAK
    if over.any():
        win = int(SR * 0.5)
        n = (len(track) + win - 1) // win
        padded = np.zeros(n * win, dtype=np.float32)
        padded[:len(track)] = track
        peaks = np.abs(padded).reshape(n, win).max(axis=1)
        gain = np.minimum(1.0, TRACK_PEAK / np.maximum(peaks, 1e-9))
        smooth = np.interp(np.arange(n * win), (np.arange(n) + 0.5) * win, gain)[:len(track)]
        smooth = np.minimum(smooth, np.repeat(gain, win)[:len(track)])    # never over within a window
        track = track * smooth
    sf.write(job.path("work", "dub_track.wav"), track.astype(np.float32), SR, subtype="FLOAT")


def depop(wav, sr, cut_hz=150.0, rumble_hz=70.0, over_db=6.0, max_cut_db=18.0):
    """Pop filter: tame plosive thumps ("p", "b") without thinning the voice. The line is split at cut_hz (a soft
    FFT crossover that adds back up exactly) and the low band is turned down only where it bursts more than over_db
    above its own typical level, up to max_cut_db, with a 15 ms hold and 40 ms release; rumble under rumble_hz goes.
    Lines are levelled to LEVEL_DB first, so the same numbers fit every video (on 8 Higgs lines, job 215926: thumps
    2-6 dB lower, typical low end and overall level within 0.2 dB). An ffmpeg adynamicequalizer with its adaptive
    threshold was tried first: it cut the whole low band by 15 dB on some lines and left others untouched."""
    n = len(wav)
    F = np.fft.rfft(wav)
    f = np.fft.rfftfreq(n, 1 / sr)
    F[f < rumble_hz] *= np.clip((f[f < rumble_hz] - 40) / (rumble_hz - 40), 0, 1)
    lo_mask = np.clip((cut_hz * 1.25 - f) / (cut_hz * 0.5), 0, 1)
    low, high = np.fft.irfft(F * lo_mask, n), np.fft.irfft(F * (1 - lo_mask), n)
    fr = max(1, int(0.005 * sr))
    m = n // fr
    if m < 10:
        return (low + high).astype(np.float32)
    db = 20 * np.log10(np.sqrt((low[: m * fr].reshape(m, fr) ** 2).mean(1)) + 1e-9)
    voiced = db > db.max() - 40
    base = np.median(db[voiced]) if voiced.any() else db.max()
    g = np.clip(base + over_db - db, -max_cut_db, 0)
    g = np.minimum.reduce([np.roll(g, k) for k in range(-3, 4)])        # hold the cut around each burst
    rel, cur, out = np.exp(-0.005 / 0.04), 0.0, np.empty_like(g)
    for i, v in enumerate(g):
        cur = v if v < cur else v + (cur - v) * rel
        out[i] = cur
    gain = np.interp(np.arange(n), np.arange(m) * fr + fr / 2, 10 ** (out / 20))
    return (low * gain + high).astype(np.float32)


def _place_clip(job: Job, track, u, wav, place, shift_ok=True, pop=False):
    """Put one line's fitted take on the track with its timeline edits (trim, volume, mute, delete, move). The take
    before edits is kept in work/clips/<lang>/ for the Output timeline, and its automatic place in place_raw /
    dub_end_raw (what the next line is laid out after, and what the gap fill follows). pop: the pop filter (depop)
    first, so the timeline plays it too."""
    if pop and not (u.get("tts") or {}).get("original"):     # the speaker's own voice is left as recorded
        wav = depop(wav, SR)
    clip = job.path("work", "clips", timeline.lang(job), f"{u['id']}.wav")
    clip.parent.mkdir(parents=True, exist_ok=True)
    sf.write(clip, wav.astype(np.float32), SR, subtype="FLOAT")
    u["place_raw"], u["dub_end_raw"] = round(place, 3), round(place + len(wav) / SR, 3)
    e = timeline.clip_edit(u)
    u.pop("dub_deleted", None)
    w, moved = timeline.edit_wav(wav, SR, e)
    if w is None:                                  # muted (subtitle stays) or deleted (subtitle goes too)
        if e.get("delete"):
            u["dub_deleted"] = True
        u["place"], u["dub_end"] = u["place_raw"], u["place_raw"]
        return track
    at = max(0.0, place + moved + (float(e.get("shift") or 0) if shift_ok else 0.0))
    i0 = int(at * SR)
    if i0 + len(w) > len(track):
        track = np.concatenate([track, np.zeros(i0 + len(w) - len(track) + SR, dtype=np.float32)])
    track[i0:i0 + len(w)] += w
    u["place"], u["dub_end"] = round(at, 3), round(at + len(w) / SR, 3)
    return track


def build_flex_track(job: Job, s: Settings):
    """HeyGen-style timing: the English keeps its natural pace and the VIDEO adapts around it.

    The video is cut into one segment per line (from the line's start to the next line's start, plus the lead-in
    before the first line). A segment whose English needs more time plays slower, up to max_video_stretch; one with
    time to spare plays at normal speed, never faster (video_shrink is ignored: it sped 13 of 17 segments of job
    20261027-152721 up to 1.5x, 5:05 -> 4:29, and the speaker looked rushed). Only what still
    doesn't fit is sped up in the audio (max_speedup), and as a last resort the segment's last frame is held.
    The plan (segment, video factor, hold) is saved in job.data["flex_plan"] for render.render_flex."""
    units = track_units(job)
    duration = job.data.get("duration") or duration_of(job.source)
    gap = 0.25
    plan, lines = [], []
    if units and units[0]["start"] > 0.05:
        plan.append({"a": 0.0, "b": units[0]["start"], "f": 1.0, "hold": 0.0})
    for i, u in enumerate(units):
        a = u["start"]
        b = units[i + 1]["start"] if i + 1 < len(units) else duration
        seg = max(0.3, b - a)
        wav = _read_line_audio(job, u, s)
        if s.follow_pauses and not (u.get("tts") or {}).get("original") and len(wav) / SR + gap < seg:
            # A take with time to spare pauses where the speaker pauses, instead of finishing early and leaving him
            # talking in silence (job x_com_20261102-195659 line 5: English done at 37.7 s, Arabic ran to 42.3 s)
            wav = follow_pauses(job, u, wav, seg - gap)
        need = len(wav) / SR + gap
        f, speed, hold = 1.0, 1.0, 0.0
        if (u.get("tts") or {}).get("original"):
            pass                                 # the original voice with its own video, untouched
        elif need > seg:
            f = min(need / seg, s.max_video_stretch)
            if need > seg * f:
                speed = min(s.max_speedup, (len(wav) / SR) / max(0.3, seg * f - gap))
                wav = _tempo(wav, speed, job)
                hold = max(0.0, len(wav) / SR + gap - seg * f)
        plan.append({"a": round(a, 3), "b": round(b, 3), "f": round(f, 4), "hold": round(hold, 3)})
        lines.append((u, wav, speed))
    # new timeline: each segment lasts (b - a) * f + hold
    t, starts = 0.0, []
    for p in plan:
        starts.append(t)
        t += (p["b"] - p["a"]) * p["f"] + p["hold"]
    new_duration = t
    track = np.zeros(int((new_duration + 2) * SR), dtype=np.float32)
    offset = 1 if plan and plan[0]["a"] == 0.0 and units and units[0]["start"] > 0.05 else 0
    for k, (u, wav, speed) in enumerate(lines):
        track = _place_clip(job, track, u, wav, starts[k + offset], shift_ok=False, pop=s.pop_filter)   # the video follows each line
        u["speedup"] = round(speed, 3)
    _write_track(job, track[: int(new_duration * SR)])
    job.data["flex_plan"] = plan
    job.save()
    stretched = sum(1 for p in plan if p["f"] > 1.001)
    shrunk = sum(1 for p in plan if p["f"] < 0.999)
    job.data["flex_note"] = (f"video {duration:.1f}s -> {new_duration:.1f}s; {stretched} segment(s) slowed, "
                             f"{shrunk} tightened, {sum(1 for p in plan if p['hold'])} held")
    job.save()
    return units, new_duration, 0.0


def build_track(job: Job, s: Settings):
    """Place each line on the timeline without overlaps; speed up long lines up to max_speedup.
    With video_flex on, the video adapts to the English instead (build_flex_track)."""
    enhance_takes(job, s)
    if s.video_flex and not render.audio_only(job):
        return build_flex_track(job, s)
    job.data.pop("flex_plan", None)
    units = track_units(job)
    duration = job.data.get("duration") or duration_of(job.source)
    track = np.zeros(int((duration + 30) * SR), dtype=np.float32)
    prev_end = None
    for i, u in enumerate(units):
        wav = _read_line_audio(job, u, s)
        gap = min(0.12, max(0., u["start"] - units[i-1]["end"])) if i else 0.
        place = max(u["start"], prev_end + gap) if prev_end is not None else u["start"]
        slot_end = units[i + 1]["start"] if i + 1 < len(units) else duration
        next_gap = min(0.12, max(0., slot_end - u["end"])) if i + 1 < len(units) else 0.
        slot = max(0.05, slot_end - place - next_gap)
        if s.follow_pauses and not (u.get("tts") or {}).get("original"):
            wav = follow_pauses(job, u, wav, slot, place - u["start"])
        speed = 1.0
        # Sped up past the speaker's own time (with its tolerance), not only when it would hit the next line
        own = slot if (u.get("tts") or {}).get("original") else max(0.05, min(slot, u["start"] + line_room(job, u)[0] - place))
        if not (u.get("tts") or {}).get("original") and len(wav) / SR > own:
            speed = min(s.max_speedup, (len(wav) / SR) / own)
            fitted = job.path("work", "fit.wav")
            ffmpeg("-i", _levelled(job, u, s), "-filter:a", f"atempo={speed:.4f}", "-ar", SR, fitted)
            wav, _ = sf.read(fitted, dtype="float32")
        elif not (u.get("tts") or {}).get("original"):
            # English shorter than the speaker: slow the take gently (never below FILL_TAIL_MIN_SPEED) so he is not
            # left talking over silence. follow_pauses only lengthens the pauses it finds, so a line 0.3-1 s short of
            # the speaker used to leave that much dead air (job 08: 22 s over 10 lines).
            cover = min(slot, max(0.0, u["end"] - place))
            taken = len(wav) / SR
            if cover - taken >= FILL_TAIL_MIN_S:
                slow = max(FILL_TAIL_MIN_SPEED, taken / cover)
                if slow < 0.995:
                    speed = slow
                    wav = _tempo(wav, speed, job)
        track = _place_clip(job, track, u, wav, place, pop=s.pop_filter)     # grows the track for a long, late-running dub
        u["speedup"] = round(speed, 3)
        prev_end = u["dub_end_raw"]               # timeline edits never push the next line
    tail = max(0.0, max([prev_end or 0.] + [u["dub_end"] for u in units]) - duration)
    _write_track(job, track[: int((duration + tail) * SR)])
    job.save()
    return units, duration, tail


def fit_speed(s: Settings):
    """The most speed-up the line fitting counts on before it rewords a line: a gentle one (comfortable_speed), never
    more than the placement's last-resort max_speedup."""
    return max(1.0, min(float(getattr(s, "comfortable_speed", s.max_speedup) or 1.0), s.max_speedup))


def overflowing(job: Job, s: Settings):
    """Lines whose voiced English won't fit before the next line starts, even at max speed-up.
    Returns {id: max words that would fit}, from the voice's own speaking rate on that line."""
    units = [u for u in job.units if u.get("tts")]
    duration = job.data.get("duration") or duration_of(job.source)
    out = {}
    for i, u in enumerate(units):
        slot_end = units[i + 1]["start"] if i + 1 < len(units) else duration
        slot = max(0.6, slot_end - u["start"] - 0.12)
        secs = sf.info(job.dir / u["tts"]["wav"]).duration
        if secs > slot * fit_speed(s) * 1.02:
            words_now = fitting_size(u["en"], target_language(direction(job)))
            out[u["id"]] = max(3, int(words_now * slot * fit_speed(s) / secs * 0.95))
    return out


FIT_SHORT = 0.88      # English under this share of the speaker's time leaves him talking in silence: written fuller
FIT_SHORT_S = 1.0     # ... when that silence is at least this long
FILL_TAIL_MIN_S = 0.30    # English still short of the speaker by this much: the take is slowed to cover him (see
FILL_TAIL_MIN_SPEED = 0.90   # build_track). Never slower than this, so a short line never sounds dragged. Fitting
#                              only rewrites the text when it is 12% short over a full second, so every 0.3-1 s
#                              miss between those bounds stayed silence under a talking speaker (job 08: 10 gaps,
#                              22 s; u#10 left 0.9 s of Arabic unspoken, u#17 0.8 s, u#71 0.7 s).
FIT_LONG_S = 0.5      # a line this little over its time is left to the placement's speed-up, not rewritten (job
                      # 20261031-160553: 3 more rounds, ~2 min, swinging one line between 19 and 20 words for 0.3 s)
FIT_ROUNDS = 0        # rewrite + re-voice rounds. 0: a line keeps the wording the translator gave it, is placed in its
                      # own stamp and only sped up (max_speedup, 1.5x) when the English runs long -- the rest of the
                      # overrun goes into the pause after it. Each round was an LLM rewrite plus a fresh take of every
                      # line it touched; in a 22-language batch that is the bulk of the voice stage (job 08 run 4:
                      # rounds 1-2 took 04:12:43-04:15:32 of a 3-minute voice stage). Short lines need no round at all
                      # (build_track slows the take); long ones are handled by the speed-up.
# Job x_com_20261027-153957 (19 lines), 2 rounds at 0.8: every line complete at 1x, the video its own length, but 12 s
# of the speaker talking over silence, mostly in lines left at 0.67-0.81 of his time.


def _fit_budget(seen, want):
    """Words for the next version of a line, from its versions so far [(words, seconds)]: between the longest that
    came out too short and the shortest that came out too long once there are both (the model over-corrects: job
    x_com_20261027-153957 line 13 swung 9 s -> 14-18 s -> 9 s against 13 s), else at the line's own speaking rate.
    None when the two are a word apart and nothing in between can be asked for."""
    under = [n for n, t in seen if t < want]
    over = [n for n, t in seen if t > want]
    if under and over:
        lo, hi = max(under), min(over)
        return (lo + hi) // 2 if hi - lo >= 2 else None
    n, t = seen[-1]
    return int(round(n * want / max(t, 0.1)))


def _fit_identity(unit):
    """Wording history belongs to a source span, never a renumbered display line."""
    return (unit.get("speaker", "S1"), unit["start"], unit["end"], unit.get("ar", ""))


def _fit_overrun_tolerance(job, unit):
    """A small overrun can use real silence, but must not push a touching next phrase."""
    following = [u["start"] for u in job.units if u["start"] > unit["start"]]
    following += [r["start"] for r in job.data.get("recitations", []) if r["start"] > unit["start"]]
    edge = min(following, default=job.data.get("duration") or unit["end"])
    return max(.03, min(FIT_LONG_S, edge - unit["end"]))


def _timing_rooms(job, settings, audio_seconds=None):
    """Budget against the actual preceding audio, including immutable original passages.

    Small per-line errors must not accumulate across a chain of touching phrases.
    The next generated line accounts for delay already carried into its slot.
    """
    units = track_units(job)
    audio_seconds = {} if audio_seconds is None else audio_seconds
    duration = job.data.get("duration") or duration_of(job.source)
    rooms, previous_end = {}, None
    for index, unit in enumerate(units):
        gap = min(.12, max(0., unit["start"]-units[index-1]["end"])) if index else 0.
        at = max(unit["start"], previous_end+gap) if previous_end is not None else unit["start"]
        edge = units[index+1]["start"] if index+1 < len(units) else duration
        next_gap = min(.12, max(0., edge-unit["end"])) if index+1 < len(units) else 0.
        slot = max(.05, edge-at-next_gap)
        audio_key = (unit["id"], unit["start"], unit["end"], repr(unit.get("tts")))
        if audio_key not in audio_seconds:
            audio_seconds[audio_key] = len(_read_line_audio(job, unit, settings))/SR
        seconds = audio_seconds[audio_key]
        if (unit.get("tts") or {}).get("original"):
            previous_end = at+seconds
            continue
        own, _spoken = line_room(job, unit)
        room = max(.05, min(slot, unit["start"]+own-at))
        rooms[unit["id"]] = room
        previous_end = at+max(min(seconds, room), seconds/settings.max_speedup)
    return rooms


def _timing_rewrites(job, settings, long_, short_, glossary, log):
    model = job.data.get("translation_model") or settings.llm_model
    if not long_ or not short_ or is_local(model):
        if long_:
            shorten(job, settings, set(long_), log, glossary=glossary, budgets=long_)
        if short_:
            lengthen(job, settings, short_, log, glossary=glossary)
        return
    # Both requests see the same context. Only the coordinator edits the live job.
    snapshot = copy.deepcopy(job.data)

    def ask(task):
        name, budgets = task
        view = copy.copy(job)
        view.data = copy.deepcopy(snapshot)
        view.save = lambda: None
        view.path = lambda *parts: job.path(*parts[:-1], f"fit_{name}_{parts[-1]}")
        notes = []
        if name == "shorten":
            shorten(view, settings, set(budgets), notes.append, glossary=glossary, budgets=budgets)
        else:
            lengthen(view, settings, budgets, notes.append, glossary=glossary)
        return {u["id"]: u for u in view.units if u["id"] in budgets}, notes

    log("Requesting shorter and fuller wording at the same time…")
    results = ordered_requests(ask, [("shorten", long_), ("lengthen", short_)], model, log, "timing adjustment")
    for changes, notes in results:
        for note in notes:
            log(note)
        for unit in job.units:
            proposal = changes.get(unit["id"])
            if proposal and _fit_identity(proposal) == _fit_identity(unit):
                for key in ("en", "en_before_shorten"):
                    if key in proposal:
                        unit[key] = proposal[key]
    job.save()


def fit_lengths(job: Job, s: Settings, log=print, on_stage=_noop_stage):
    """Keep the video and the voice at 1x and fit the WORDS instead: a line too long for its time before the next
    line is shortened, one that ends while the speaker is still talking is written fuller, and both are voiced
    again. Lengths are of the takes as placed (levelled, long pauses capped).

    With FIT_ROUNDS = 0 nothing here runs: the wording stays as translated, placement speeds a long line up to
    max_speedup and lets the rest of the overrun run into the pause after it, and build_track slows a short line to
    cover the speaker. That also skips _closer_takes(), which re-voices every line still off its time with three
    more seeds -- the other half of the voice stage's cost across 22 languages."""
    if FIT_ROUNDS <= 0:
        log("Word fitting off: each line keeps its wording, is placed in its own time, sped up to 1.5x at most.")
        return
    tried = {}            # line id -> [(miss, en, say, say_for, tts)]: every version voiced, the best one is kept
    seen = {}             # line id -> [(words, seconds)] of each version, for the next word budget
    for rnd in range(FIT_ROUNDS + 1):
        rooms = _timing_rooms(job, s)
        long_, short_ = {}, {}
        for u in job.units:
            if not u.get("tts") or u["tts"].get("original") or not u["en"].strip():
                continue
            secs = len(_read_line_audio(job, u, s)) / SR
            (room, spoken_s), n = line_room(job, u), fitting_size(u["en"], target_language(direction(job)))
            room = min(room, rooms.get(u["id"], room))
            target = min(spoken_s, room)
            # Rewording before a big speed-up: a line is reworded once it would need more than comfortable_speed,
            # so the English keeps a natural pace; max_speedup is only the placement's last resort for what the
            # rounds can't fit. Speed-up first rushed the English into every kept verse (job
            # youtube_com_20261105-223406: 24 lines at 1.35-1.5x, 20 of them next to original Arabic).
            fast = room * fit_speed(s)
            over = secs - fast
            needs_shorter = over > _fit_overrun_tolerance(job, u) * fit_speed(s)
            miss = over * 10 + 100 if needs_shorter else max(0.0, target * FILL_TAIL_MIN_SPEED - secs)
            identity = _fit_identity(u)
            tried.setdefault(identity, []).append((miss, u["en"], u.get("say"), u.get("say_for"), copy.deepcopy(u["tts"])))
            seen.setdefault(identity, []).append((n, secs))
            if needs_shorter:
                budget = _fit_budget(seen[identity], fast * 0.95)
                if budget and budget < n:
                    long_[u["id"]] = max(SHORTEST_WORDS, budget)
            elif secs < FILL_TAIL_MIN_SPEED * spoken_s and spoken_s - secs >= FIT_SHORT_S:
                # A line this short is now covered by slowing the take (build_track, down to FILL_TAIL_MIN_SPEED):
                # rewording it fuller only bought a whole rewrite + re-voice round per language for a gap the
                # placement closes for free. Rewrite only what the slowdown cannot cover (job 08 run 4: 7 lines
                # "too short" -> 0, one fewer round in all 22 languages).
                budget = _fit_budget(seen[identity], target * 0.97)
                if budget and budget > n:
                    short_[u["id"]] = budget
        if rnd == FIT_ROUNDS or not long_ and not short_:
            break
        unit = "characters" if target_language(direction(job)) in ("zh", "ja", "th") else "words"
        log(f"  round {rnd + 1}: " + ", ".join(f"line {i} -> {b} {unit}" for i, b in sorted({**long_, **short_}.items())))
        log(f"Fitting the words to the speaker's time: {len(long_)} line(s) too long, {len(short_)} too short…")
        glossary = checks.load_glossary()
        before_wording = {_fit_identity(u): u["en"] for u in job.units}
        _timing_rewrites(job, s, long_, short_, glossary, log)
        if all(before_wording.get(_fit_identity(u)) == u["en"] for u in job.units):
            log("  timing rewrite kept the same wording; keeping its take instead of repeating the request")
            break
        # Recitation splits and sentence joins were settled before the first takes.
        # Rewrites must not merge/renumber lines or move the meaning of a saved version.
        synthesize(job, s, log, on_stage, prepare_lines=False)
    for u in job.units:          # a later round can overshoot: each line ends on the version that fit best
        versions = tried.get(_fit_identity(u))
        if versions and len(versions) > 1:
            best = min(versions, key=lambda x: x[0])
            if best[1] != u["en"]:
                u["en"], u["tts"] = best[1], best[4]
                u["tts"]["id"] = u["id"]
                for k, val in (("say", best[2]), ("say_for", best[3])):
                    if val is None:
                        u.pop(k, None)
                    else:
                        u[k] = val
                log(f"  line {u['id']}: kept an earlier wording that fits its time better")
    job.save()
    _closer_takes(job, s, log, on_stage)


FIT_SEEDS = (23, 37, 51)   # extra takes for a line still off its time: Higgs's length for the same words varies a lot
                           # (line 13 of job x_com_20261027-153957: ~40 words came out anywhere from 10 s to 14 s)


def _closer_boson_takes(job, settings, todo, miss, log, on_stage):
    voicer = Voicer(job, settings, log)
    best = {_fit_identity(u): (miss(u), copy.deepcopy(u["tts"])) for u in todo}
    try:
        for seed in FIT_SEEDS:
            # Earlier lines can now fit better, giving later lines back their full slot.
            best = {_fit_identity(u): (miss(u), copy.deepcopy(u["tts"])) for u in todo}
            remaining = [u for u in todo if best[_fit_identity(u)][0] > 0]
            if not remaining:
                break
            planned = voicer.prefetch_boson_retakes(remaining, seed, on_stage)
            for unit in remaining:
                on_stage("tts")
                identity = _fit_identity(unit)
                best[identity] = (miss(unit), copy.deepcopy(unit["tts"]))
                voice, key, path = planned[unit["id"]]
                sim = None
                if not path.exists():
                    try:
                        path.write_bytes(voicer.line(unit, seed=seed, v=voice))
                    except RuntimeError as error:
                        log(f"  line {unit['id']}: no extra timing take ({str(error)[:100]}); keeping its best audio")
                        continue
                    sim = voicer.last_sim
                unit["tts"] = {"id": unit["id"], "wav": path.relative_to(job.dir).as_posix(), "sim": sim,
                               "provider": "boson", "model": "higgs-tts-3"}
                try:
                    distance = miss(unit)
                    if distance < best[identity][0]:
                        best[identity] = (distance, copy.deepcopy(unit["tts"]))
                finally:
                    unit["tts"] = copy.deepcopy(best[identity][1])
                job.save()
        for unit in todo:
            distance, unit["tts"] = best[_fit_identity(unit)]
            log(f"  line {unit['id']}: " + ("a take that fits its time" if distance == 0 else
                                          f"closest take, still {distance:.1f}s off its time"))
    finally:
        voicer.close()
        job.save()


def _closer_takes(job: Job, s: Settings, log=print, on_stage=_noop_stage):
    """For lines still outside their time after the rewrites, voice the kept wording again with other seeds and use
    the take whose length is closest (named like a Re-voice take, so later runs keep it)."""
    audio_seconds = {}  # Re-evaluate carried delay without decoding every take for every candidate.
    def miss(u):
        secs = len(_read_line_audio(job, u, s)) / SR
        room, spoken = line_room(job, u)
        room = min(room, _timing_rooms(job, s, audio_seconds).get(u["id"], room))
        target = min(spoken, room)
        room *= fit_speed(s)                     # what a gentle speed-up fits without new words
        if secs - room > _fit_overrun_tolerance(job, u) * fit_speed(s):
            return secs - room
        return max(0.0, target * FIT_SHORT - secs) if target - secs >= FIT_SHORT_S else 0.0

    todo = [u for u in job.units if u.get("tts") and not u["tts"].get("original") and u["en"].strip() and miss(u) > 0]
    if not todo:
        return
    if all((voice or {}).get("engine") == "boson" for voice in s.voices.values()):
        return _closer_boson_takes(job, s, todo, miss, log, on_stage)
    vo = Voicer(job, s, log)
    try:
        for u in todo:
            v = vo.voice_of(u)
            best = (miss(u), u["tts"])
            for seed in FIT_SEEDS:
                wav = job.path("tts", f"{u['id']:04d}_{vo.key(u, v)}_r{seed}.wav")
                sim = None
                if not wav.exists():
                    try:
                        wav.write_bytes(vo.line(u, seed=seed, v=v))
                    except RuntimeError as e:
                        # only a better take was wanted: the line keeps the one it has (job x_com_20261102-114559,
                        # Higgs never ended one seed's take and the whole dub stopped)
                        log(f"  line {u['id']}: no extra take with seed {seed} ({str(e)[:80]})")
                        continue
                    sim = vo.last_sim
                u["tts"] = {"id": u["id"], "wav": wav.relative_to(job.dir).as_posix(), "sim": sim}
                m = miss(u)
                if m < best[0]:
                    best = (m, u["tts"])
                if m == 0:
                    break
            u["tts"] = best[1]
            log(f"  line {u['id']}: " + ("a take that fits its time" if best[0] == 0 else
                                        f"closest take, still {best[0]:.1f}s off its time"))
    finally:
        vo.close()
    job.save()


FOLLOW_PAUSE_S = 0.35     # a pause of the speaker's at least this long is one the English pauses at too
EN_PAUSE_S = 0.12         # a quiet stretch in the English take at least this long is a place it can pause
FOLLOW_PAUSE_PAD_S = 0.6  # an English pause matched to one of the speaker's grows to at most his pause + this
FOLLOW_BREATH_S = 0.3     # ... the rest of the wait goes to the English pauses before it, at most this much each


def _pauses(db, quiet, min_frames, step=0.02):
    """[(start, end)] seconds of quiet runs at least min_frames long, not touching either edge."""
    out, k, n = [], 0, len(db)
    while k < n:
        if db[k] < quiet:
            j = k
            while j < n and db[j] < quiet:
                j += 1
            if k > 0 and j < n and j - k >= min_frames:
                out.append((k * step, j * step))
            k = j
        else:
            k += 1
    return out


def follow_pauses(job: Job, u, wav, room, late=0.0):
    """Make the English pause where the speaker pauses: for each pause in the original line, the English pause
    nearest to the same point of the line (by share of speech before it) is lengthened so the English starts again
    when the speaker does. Only silence is added, never speech sped up, and never past `room` seconds.
    late: how far after the line's start the take is placed."""
    try:
        db, quiet = _frame_db_of(job)
    except (OSError, RuntimeError):
        return wav
    a0, a1 = int(u["start"] / 0.02), int(u["end"] / 0.02)
    ar = _pauses(db[a0:a1], quiet, int(FOLLOW_PAUSE_S / 0.02))
    if not ar:
        return wav
    fr = int(SR * 0.02)
    edb = _frame_db(wav, fr)
    if len(edb) < 10:
        return wav
    en = _pauses(edb, max(np.percentile(edb, 70) - 25, -60), int(EN_PAUSE_S / 0.02))
    if not en:
        return wav
    ar_speech = (u["end"] - u["start"]) - sum(b - a for a, b in ar)
    en_speech = len(wav) / SR - sum(b - a for a, b in en)
    if ar_speech <= 0 or en_speech <= 0:
        return wav

    def shares(ps, total):
        out, quiet_before = [], 0.0
        for a, b in ps:
            out.append((a - quiet_before) / total)
            quiet_before += b - a
        return out

    ar_at, en_at = shares(ar, ar_speech), shares(en, en_speech)
    slack = room - len(wav) / SR
    add = [0.0] * len(en)          # silence added at each English pause
    used = -1
    for (pa, pb), at in zip(ar, ar_at):
        cands = [i for i in range(used + 1, len(en)) if abs(en_at[i] - at) <= 0.15]
        if not cands:
            continue
        i = min(cands, key=lambda i: abs(en_at[i] - at))
        need = min(pb - late - (en[i][1] + sum(add)), slack - sum(add))
        # the matched pause grows to about the speaker's own pause; what is still missing is spread as short breaths
        # over the English pauses since the last match, so the English never stops for long while he is still
        # talking (job x_com_20261027-153957 line 13: one 2.7 s gap where the English had finished a phrase early)
        here = min(need, max(0.0, (pb - pa) + FOLLOW_PAUSE_PAD_S - (en[i][1] - en[i][0])))
        if here >= 0.05:
            add[i] += here
            need -= here
        for k in range(i - 1, used, -1):
            if need < 0.05:
                break
            step = min(need, FOLLOW_BREATH_S)
            add[k] += step
            need -= step
        used = i
    inserts = [(int((a + b) / 2 * SR), int(x * SR)) for (a, b), x in zip(en, add) if x >= 0.05]
    if not inserts:
        return wav
    parts, k = [], 0
    for at, n in inserts:
        parts += [wav[k:at], np.zeros(n, dtype=wav.dtype)]
        k = at
    parts.append(wav[k:])
    return np.concatenate(parts)


def free_local_llm(s: Settings):
    """A local proofread / translation model a step left loaded (proofread keeps it for the same translator) gives
    its VRAM back before the voices load."""
    if is_local(s.llm_model) or is_local(proof_model(s)):
        ChatLLM.for_settings(s).unload()


def original_take(job: Job, u):
    """A kept line's take: the speaker's own audio from its start to its end, as it is."""
    wav = job.path("tts", f"{u['id']:04d}_orig_{u['start']:.2f}_{u['end']:.2f}.wav")
    sf.write(wav, original_slice(job, u["start"], u["end"]), SR)
    u["tts"] = {"id": u["id"], "wav": wav.relative_to(job.dir).as_posix(), "sim": None, "original": True}
    return u["tts"]


def settle_lead_ins(job: Job, s: Settings, log=print):
    """After voicing and fitting, on the real takes: an English line beside the speaker's kept Arabic that still can't
    be said in its time at max_speedup, though already as short as the shortening goes (SHORTEST_WORDS), plays in the
    speaker's own Arabic with the kept piece instead of pushing it out of sync with the video. The split's
    _too_short_to_voice only estimates the English; this measures it."""
    if not s.keep_dhikr:
        return False
    from . import align
    units, recitations, out, changed, revoice = job.units, job.data.get("recitations") or [], [], False, []
    for k, u in enumerate(units):
        en = spoken(u.get("en") or "")
        if (u.get("keep_original") or u.get("use_original") or not u.get("tts") or (u.get("tts") or {}).get("original")
                or not en or len(language_words(en)) > SHORTEST_WORDS):
            out.append(u)
            continue
        if len(_read_line_audio(job, u, s)) / SR <= line_room(job, u)[0] * s.max_speedup:
            out.append(u)
            continue
        nxt = units[k + 1] if k + 1 < len(units) else None
        prev = out[-1] if out else None
        verse = next((r for r in recitations if 0 <= r["start"] - u["end"] < MIN_EN_GAP_S
                      and (nxt is None or r["start"] < nxt["start"])), None)
        kept_next = nxt and nxt.get("keep_original") and 0 <= nxt["start"] - u["end"] < MIN_EN_GAP_S
        kept_prev = prev and prev.get("keep_original") and 0 <= u["start"] - prev["end"] < MIN_EN_GAP_S
        if not (kept_next or verse or kept_prev):
            out.append(u)
            continue
        moved = _carry_back(out, u, en)                 # meaning first: the English before says these words
        if moved and moved not in revoice:
            revoice.append(moved)
        if kept_next:
            words = (u["words"] + nxt["words"]) if align.has_words(u) and align.has_words(nxt) else None
            nxt.update(start=u["start"], ar=f"{u.get('ar', '')} {nxt.get('ar', '')}".strip(),
                       en=nxt.get("en", "") if moved else f"{en} {nxt.get('en', '')}".strip())
            align.set_words(nxt, words)
            original_take(job, nxt)
        elif verse:
            verse.setdefault("found_start", verse["start"])
            verse.setdefault("found_end", verse["end"])
            verse.update(start=u["start"], text=f"{u.get('ar', '')} {verse.get('text', '')}".strip())
        else:
            words = (prev["words"] + u["words"]) if align.has_words(prev) and align.has_words(u) else None
            prev.update(end=u["end"], ar=f"{prev.get('ar', '')} {u.get('ar', '')}".strip(),
                        en=prev.get("en", "") if moved else f"{prev.get('en', '')} {en}".strip())
            align.set_words(prev, words)
            original_take(job, prev)
        changed = True
        log(f"  line {u['id']}: \u201c{en[:30]}\u201d can't be said in its time: the speaker's Arabic plays there"
            + (f", its English joins line {moved['id']}" if moved else ""))
    if changed:
        for i, u in enumerate(out, 1):
            u["id"] = i
        job.data["units"] = out
        job.save()
        smooth_carried(job, s, log)
        for line in revoice:                            # its English is longer now: voiced again
            voice_line(job, s, line, log)
    return changed


def voice_line(job: Job, s: Settings, u, log=print):
    """Voice one line for its current text (a take for this text and voice is reused)."""
    vo = Voicer(job, s, log)
    try:
        v = vo.voice_of(u)
        wav = job.path("tts", f"{u['id']:04d}_{vo.key(u, v)}.wav")
        sim = None
        if not wav.exists():
            wav.write_bytes(vo.line(u, v=v))
            sim = vo.last_sim
        u["tts"] = {"id": u["id"], "wav": wav.relative_to(job.dir).as_posix(), "sim": sim}
        if v["engine"] == "boson":
            from .boson import MODEL
            u["tts"].update(provider="boson", model=MODEL)
        job.save()
        log(f"  line {u['id']}: voiced again for its longer English")
    finally:
        vo.close()
    return u["tts"]


QA_QUIET_DB = -35.0     # a voiced line quieter than this on the dub track is a fault (run 16 of job
                        # youtube_com_20261105-223406: one mis-levelled piece turned the whole dub down to -48 dB)
QA_SILENT_DB = -50.0    # the dub track this quiet counts as silent ...
QA_GAP_S = 1.5          # ... and silent this long while the speaker talks is a fault (11:00-11:09: 8.6 s)
QA_LATE_S = 0.1         # the speaker's own audio placed this much after its own time is out of sync with the video


def quality_check(job: Job, s: Settings, units, outs=(), log=print):
    """After every dub, what the listener gets, measured: every voiced line audible on the dub track, no stretch
    where the speaker talks and the dub is silent, the speaker's own audio in sync with the video, and the
    rendered file's loudness. Faults go into job.data["qa"], onto the lines' warnings and into the log."""
    faults = []
    try:
        track, sr = sf.read(job.path("work", "dub_track.wav"), dtype="float32")
    except (OSError, RuntimeError):
        return None
    if track.ndim > 1:
        track = track.mean(axis=1)

    def level(a, b):
        x = track[max(0, int(a * sr)):max(0, int(b * sr))]
        return 20 * np.log10(np.sqrt(np.mean(x ** 2)) + 1e-9) if len(x) else -120.0

    for u in units:
        if u.get("recitation") or not u.get("tts"):
            continue
        a, b = u.get("place", u["start"]), u.get("dub_end", u["end"])
        if b - a > 0.3 and level(a, b) < QA_QUIET_DB:
            faults.append(("quiet", u, f"barely audible on the dub track ({level(a, b):.0f} dB)"))
    for u in units:
        own = u.get("recitation") or u.get("keep_original") or (u.get("tts") or {}).get("original")
        if own and u.get("place", u["start"]) - u["start"] > QA_LATE_S:
            faults.append(("late", u, f"the speaker's own audio plays {u['place'] - u['start']:.2f}s after its time"))
    try:
        db, quiet = _frame_db_of(job)
    except (OSError, RuntimeError):
        db = None
    if db is not None:
        step, run = 0.1, None
        n = int(min(len(db) * 0.02, len(track) / sr) / step)
        # only where the transcript has speech (a line or a recitation): an intro with a sung or untranscribed
        # voice and no line is not a fault
        spans = sorted((u["start"], u["end"]) for u in units)
        for i in range(n + 1):
            t = i * step
            inside = any(a <= t < b for a, b in spans)
            talking = inside and i < n and float(np.max(db[int(t / 0.02):int((t + step) / 0.02)] if int((t + step) / 0.02) > int(t / 0.02) else [-120])) >= quiet
            if talking and level(t, t + step) < QA_SILENT_DB:
                run = t if run is None else run
                continue
            if run is not None and t - run >= QA_GAP_S:
                line = next((u for u in units if u["start"] - 0.5 <= run < u["end"]), None)
                faults.append(("silent", line, f"the dub is silent for {t - run:.1f}s at {int(run // 60)}:{run % 60:04.1f} "
                                               "while the speaker talks"))
            run = None
    video = next((job.dir / o for o in (outs or []) if str(o).endswith((".mp4", ".mp3", ".m4a", ".wav"))), None)
    if video and pathlib.Path(video).exists():
        r = subprocess.run(["ffmpeg", "-hide_banner", "-i", str(video), "-map", "0:a:0", "-af", "volumedetect",
                            "-f", "null", "-"], capture_output=True, text=True)
        m = re.search(r"mean_volume: (-?[\d.]+) dB", r.stderr or "")
        if m and float(m.group(1)) < QA_QUIET_DB:
            faults.append(("render", None, f"the rendered file is near silent ({float(m.group(1)):.0f} dB)"))
    by_line = {}
    for kind, u, text in faults:
        if u is not None and not u.get("recitation"):
            u.setdefault("warnings", [])
            if f"QA: {text}" not in u["warnings"]:
                u["warnings"].append(f"QA: {text}")
        by_line.setdefault(kind, []).append(text)
    job.data["qa"] = {"faults": [{"kind": k, "line": (u or {}).get("id"), "text": t} for k, u, t in faults]}
    job.save()
    if faults:
        log("Quality check: " + "; ".join(f"{len(v)} {k}" for k, v in by_line.items()) + " \u2014 "
            + " | ".join(t for _, _, t in faults[:6]))
    else:
        log("Quality check: every line audible, no silence while the speaker talks, the speaker's audio in sync")
    return faults


def dub(job: Job, s: Settings, log=print, on_stage=_noop_stage):
    free_local_llm(s)
    if any(v.get("engine") == "breeze" for v in s.voices.values()):
        hear_tone(job, s, log)          # lines split, merged or retimed since translation
    log("Synthesizing voices…")
    synthesize(job, s, log, on_stage)
    if s.fit_lengths and (not s.video_flex or render.audio_only(job)):
        fit_lengths(job, s, log, on_stage)
    settle_lead_ins(job, s, log)
    on_stage("mix")
    if not render.audio_only(job):
        ensure_background(job, s, log)
    log(f"Building the {LANGUAGES[target_language(direction(job))]['name']} track…")
    units, duration, tail = build_track(job, s)
    on_stage("render")
    log("Writing output files and subtitles…")
    outs = render.render(job, s, units, duration, tail)
    job.data["stage"] = "done"
    job.data["outputs"] = [p.relative_to(job.dir).as_posix() for p in outs]
    quality_check(job, s, units, job.data["outputs"], log)
    mark_step(job, "voice", ", ".join(f"{sp} {v.get('engine')} {v.get('voice')}" for sp, v in s.voices.items()))
    job.save()
    late = max((u["place"] - u["start"] for u in units), default=0)
    log(f"Done. Max drift {late:.1f}s." + (f" The dub runs {tail:.1f}s past the original's end." if tail else ""))
    return outs
