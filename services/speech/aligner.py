"""Forced alignment: where each word of a known transcript is said, measured from the sound.

A wav2vec2 CTC model per language (the ones WhisperX aligns with) gives, for every 20 ms frame, how likely each letter
is; torchaudio's forced_align finds the most likely path through the transcript's own letters, and each word's span
is the frames of its letters. The timing comes from the audio itself, to about a frame. Whisper's word times are
estimated from its decoder's attention instead: they ran 0.2-0.4 s early and once put 10 s of speech into its first
1.5 s (job youtube_com_20261105-223406), which cut kept Arabic into the neighbouring word and left the dub silent.

Windows are aligned one by one: (start, end, words) -> per word [start_s, end_s, score] or None (a word with no
letter the model knows, or a window too short for its letters). score is the mean probability of the word's letters.
"""
import gc
import re

import torch
import torchaudio

SR = 16000
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
MODELS = {
    "ar": "jonatasgrosman/wav2vec2-large-xlsr-53-arabic",   # Apache-2.0, Common Voice Arabic (WhisperX's Arabic aligner)
    "en": "facebook/wav2vec2-base-960h",                    # Apache-2.0, LibriSpeech (WhisperX's English aligner)
}
MAX_WINDOW_S = 75.0      # one window at most this long (self-attention memory grows with its square)
STRAY_GAP_S = 0.25       # a word's first / last letter further than this from the rest of it wasn't voiced
DIACRITICS = re.compile(r"[ؐ-ًؚ-ٰٟۖ-ۭـ]")
ARABIC_FOLD = str.maketrans({"ٱ": "ا", "ی": "ي", "ک": "ك", "ە": "ه", "ۀ": "ه"})
_state = {}


def languages():
    return sorted(MODELS)


def loaded():
    return bool(_state)


def load(lang):
    if lang not in MODELS:
        raise ValueError(f"no aligner for language {lang!r} (have: {', '.join(languages())})")
    if lang not in _state:
        from transformers import Wav2Vec2ForCTC, Wav2Vec2Processor
        proc = Wav2Vec2Processor.from_pretrained(MODELS[lang])
        model = Wav2Vec2ForCTC.from_pretrained(MODELS[lang]).to(DEVICE).eval()
        _state[lang] = (proc, model, proc.tokenizer.get_vocab())
    return _state[lang]


def unload():
    if _state:
        _state.clear()
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


SUN_LETTERS = set("تثدذرزسشصضطظلن")
ARTICLE = re.compile(r"^([وفبك]?)ال(.)")


def spoken_arabic(word):
    """An Arabic word as it is pronounced in connected speech, for alignment: the alef of «ال» and of other
    connecting words is silent («فجاءَ النبيُّ» is said fa-jā'a-n-nabiyy), and before a sun letter so is the «ل».
    Aligned as written, those silent letters landed on the end of the word before, and the cut of «النبي صلى الله
    عليه وسلم» took «فجاء» with it (job youtube_com_20261102-183855). «النبي» -> «نبي», «الله» -> «له», «والله» ->
    «وله», «القمر» -> «لقمر»."""
    m = ARTICLE.match(word)
    if m and len(word) > len(m.group(1)) + 2:
        prefix, rest = m.group(1), word[len(m.group(1)) + 2:]
        return prefix + ("" if m.group(2) in SUN_LETTERS else "ل") + rest
    if word.startswith("ا") and len(word) > 2:      # any other connecting alef (hamzat al-wasl): «اسم», «ابن»
        return word[1:]
    return word


def letters(word, vocab, lang):
    """The word as the model's letters: Arabic as pronounced (spoken_arabic), without tashkeel or tatweel; English
    in the vocabulary's case."""
    if lang == "ar":
        word = spoken_arabic(DIACRITICS.sub("", word.translate(ARABIC_FOLD)))
    else:
        upper = any(k.isalpha() and k.isupper() for k in vocab if len(k) == 1)
        word = word.upper() if upper else word.lower()
    return [c for c in word if c in vocab and c != "|"]


def trim_stray(marks, gap, most=2):
    """A word's letters as (start_frame, end_frame, score). Letters that aren't voiced (the «ال» of «السلام» in
    connected speech, a final «ة» at a pause) are still put somewhere, on any frame: «السلام» got its «ال» 5 s early, on
    a sung intro. Up to `most` letters at either end, further than `gap` frames from the rest, don't set the word's
    edges."""
    for i in range(1, most + 1):
        if i < len(marks) and marks[i][0] - marks[i - 1][1] > gap:
            marks = marks[i:]
            break
    for i in range(1, most + 1):
        if i < len(marks) and marks[-i][0] - marks[-i - 1][1] > gap:
            marks = marks[:-i]
            break
    return marks


def align(audio, windows, lang):
    proc, model, vocab = load(lang)
    blank = vocab[proc.tokenizer.pad_token]
    sep = vocab.get("|")
    total = len(audio) / SR
    out = []
    for window in windows:
        words = [str(w) for w in window.get("words") or []]
        result = [None] * len(words)
        a = max(0.0, float(window["start"]))
        b = min(total, float(window["end"]), a + MAX_WINDOW_S)
        tokens, owner = [], []
        for k, word in enumerate(words):
            chars = letters(word, vocab, lang)
            if not chars:
                continue
            if tokens and sep is not None:
                tokens.append(sep)
                owner.append(-1)
            for c in chars:
                tokens.append(vocab[c])
                owner.append(k)
        clip = audio[int(a * SR):int(b * SR)]
        if not tokens or len(clip) < SR // 5:
            out.append(result)
            continue
        inputs = proc(clip, sampling_rate=SR, return_tensors="pt").input_values.to(DEVICE)
        with torch.inference_mode():
            log_probs = torch.log_softmax(model(inputs).logits.float(), dim=-1)
        frames = log_probs.shape[1]
        repeats = sum(1 for i in range(1, len(tokens)) if tokens[i] == tokens[i - 1])
        if len(tokens) + repeats > frames:          # more letters than the clip has frames for: not this clip's text
            out.append(result)
            continue
        targets = torch.tensor([tokens], dtype=torch.int32, device=log_probs.device)
        path, scores = torchaudio.functional.forced_align(log_probs, targets, blank=blank)
        spans = torchaudio.functional.merge_tokens(path[0], scores[0].exp(), blank=blank)
        step = (len(clip) / SR) / frames
        per_word = {}
        for span, k in zip(spans, owner):
            if k >= 0:
                per_word.setdefault(k, []).append((span.start, span.end, float(span.score)))
        gap = max(1, round(STRAY_GAP_S / step))
        for k, marks in per_word.items():
            marks = trim_stray(marks, gap)
            result[k] = [round(a + marks[0][0] * step, 3), round(a + marks[-1][1] * step, 3),
                         round(sum(m[2] for m in marks) / len(marks), 3)]
        out.append(result)
    return out
