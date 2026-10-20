"""Fast offline tests for the warning logic (no GPU or services needed).  Run:  python tests/test_checks.py"""
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

from dubber import checks, crosscheck, render  # noqa: E402
from dubber.config import Settings  # noqa: E402
from dubber.pipeline import group_segments  # noqa: E402

G = checks.load_glossary()


def line(ar, en, start=0.0, end=5.0, **kw):
    return dict(id=1, start=start, end=end, ar=ar, ar_asr=ar, en=en, **kw)


def warns(u):
    return " | ".join(checks.check_line(u, G))


def test_lost_negation_is_flagged():
    assert "NEGATION LOST" in warns(line("فلا تطلب الكمالية المطلقة", "Demand absolute perfection."))


def test_kept_negation_is_clean():
    assert "NEGATION" not in warns(line("فلا تطلب الكمالية المطلقة", "Do not demand absolute perfection."))


def test_question_ma_is_not_a_negation():
    assert "NEGATION" not in warns(line("ما معنى ذلك", "What does that mean?"))


def test_negation_without_arabic_negation_points_at_asr():
    # Whisper heard «للكمالية» where the speaker said «لا الكمالية»: English says "not", Arabic shows none.
    w = warns(line("بمطلق الكمالية للكمالية المطلقة", "With a measure of perfection, not absolute perfection."))
    assert "misheard" in w


def test_beware_must_stay_a_warning():
    assert "إياك" in warns(line("فإياك أن تطلب الكمالية المطلقة", "Beware that you demand absolute perfection."))
    assert "إياك" not in warns(line("فإياك أن تطلب الكمالية المطلقة", "Beware of demanding absolute perfection."))


def test_glossary_term_pair():
    w = warns(line("ومن خصائص الدنيا مطلق الكمالية فقط", "This world has only absolute perfection."))
    assert "مطلق الكمالية" in w


def test_oath_must_not_become_subject():
    assert "والله" in warns(line("والله ما يعيش مرتاحا", "Allah does not live at ease."))
    assert "والله" not in warns(line("والله ما يعيش مرتاحا", "By Allah, he does not live at ease."))


def test_too_long_line():
    assert "English long" in warns(line("قال", "x " * 80, 0, 1.0))


def test_asr_disagreement_ignores_spelling_variants():
    u = line("في شؤون دنيا والله", "", 0, 3)
    seg = [{"start": 0, "end": 3, "text": "في شؤون الدنيا والله", "words": []}]
    assert crosscheck.asr_disagreements(u, seg) == []


def test_asr_disagreement_reports_real_difference():
    u = line("ينبغي أن تتعامل بمطلق الكمالية للكمالية المطلقة وهذا", "", 0, 4)
    seg = [{"start": 0, "end": 4, "text": "ينبغي أن تتعامل بمطلق الكمالية لا الكمالية المطلقة وهذا", "words": []}]
    assert crosscheck.asr_disagreements(u, seg)


def test_grouping_splits_on_pause_and_speaker():
    s = Settings()
    segs = [{"start": 0, "end": 2, "text": "سؤال"}, {"start": 2.1, "end": 4, "text": "يعني"},
            {"start": 6, "end": 9, "text": "جواب"}]
    assert len(group_segments(segs, s)) == 2                       # pause before the third
    assert len(group_segments(segs, s, ["S2", "S1", "S1"])) == 3    # speaker change splits too


def test_subtitle_chunks_cover_all_words():
    text = "one two three, four five six seven. eight nine ten eleven twelve"
    parts = render.chunks(text, 3)
    assert " ".join(p for p in parts if p).split() == text.split()


if __name__ == "__main__":
    fails = 0
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            try:
                fn()
                print("ok  ", name)
            except AssertionError as e:
                fails += 1
                print("FAIL", name, e)
    sys.exit(1 if fails else 0)
