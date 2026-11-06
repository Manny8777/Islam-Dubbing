"""Word alignment (dubber/align.py) and what reads it: line edges, kept-Arabic cuts, recitation edges, the speaker's
time, the post-fit lead-in rule and the quality check."""
import copy
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import soundfile as sf

from dubber import align, pipeline
from dubber.config import Settings

# where each word is really said (the engine's answer); line 2's recorded end (4.5) is wrong, as at 11:00 of
# job youtube_com_20261105-223406: its words run to 12.0
SAID = {"لا": (0.1, 0.3), "زلنا": (0.35, 0.8), "في": (0.85, 1.0), "التفسير": (1.05, 1.9),
        "وصف": (3.0, 3.4), "الرزق": (3.5, 4.1), "بالنزول": (4.2, 5.0), "يعني": (6.0, 6.5), "الثمار": (8.0, 9.0),
        "تنبت": (10.0, 12.0), "الأنعام": (12.6, 13.4), "تعيش": (13.5, 14.0), "على": (14.1, 14.3), "الأرض": (14.4, 15.0)}


class FakeWorker:
    calls = 0

    def __init__(self, url):
        pass

    def health(self):
        return {"aligner": ["ar"]}

    def align(self, audio, windows, language):
        FakeWorker.calls += 1
        out = []
        for w in windows:
            row = []
            for word in w["words"]:
                t = SAID.get(pipeline._skeleton(word).strip())
                row.append([t[0], t[1], 0.9] if t and w["start"] <= t[0] and t[1] <= w["end"] else None)
            out.append(row)
        return out


class NoAligner(FakeWorker):
    def health(self):
        return {}


def make_job(directory):
    job = pipeline.Job(directory)
    job.path("work", "audio16k.wav").parent.mkdir(parents=True, exist_ok=True)
    sf.write(job.path("work", "audio16k.wav"), np.zeros(16000, dtype=np.float32), 16000)
    job.data = {"direction": "ar-en", "duration": 20.0, "units": [
        {"id": 1, "start": 0.0, "end": 2.0, "speaker": "S1", "ar": "لا زلنا في التفسير", "en": ""},
        {"id": 2, "start": 3.0, "end": 4.5, "speaker": "S1", "ar": "وصف الرزق بالنزول لا يعني الثمار تنبت", "en": ""},
        {"id": 3, "start": 12.5, "end": 15.0, "speaker": "S1", "ar": "الأنعام تعيش على الأرض", "en": ""}]}
    return job


class AlignLinesTests(unittest.TestCase):
    def test_a_line_whose_recorded_end_is_wrong_gets_its_true_edges_and_words(self):
        with tempfile.TemporaryDirectory() as directory:
            job = make_job(directory)
            with patch.object(pipeline, "SpeechWorker", FakeWorker):
                self.assertEqual(align.align_lines(job, Settings(), log=lambda *_: None), 3)
            line = job.units[1]
            self.assertAlmostEqual(line["end"], 12.0 + align.EDGE_PAD_S, places=3)
            self.assertTrue(align.has_words(line))
            self.assertEqual([w[2] for w in line["words"]], line["ar"].split())
            self.assertGreater(pipeline.speech_time(line), 6.0)           # not the 1.5 s the recorded edges gave

    def test_a_changed_text_is_aligned_again_and_an_unchanged_one_is_not(self):
        with tempfile.TemporaryDirectory() as directory:
            job = make_job(directory)
            with patch.object(pipeline, "SpeechWorker", FakeWorker):
                align.align_lines(job, Settings(), log=lambda *_: None)
                job.units[2]["ar"] = "الأنعام تعيش"                        # proofread / edited
                self.assertFalse(align.has_words(job.units[2]))
                self.assertEqual(align.align_lines(job, Settings(), log=lambda *_: None), 1)
            self.assertTrue(align.has_words(job.units[2]))

    def test_an_engine_without_the_aligner_leaves_the_old_timings(self):
        with tempfile.TemporaryDirectory() as directory:
            job = make_job(directory)
            before = copy.deepcopy(job.units)
            with patch.object(pipeline, "SpeechWorker", NoAligner):
                self.assertEqual(align.align_lines(job, Settings(), log=lambda *_: None), 0)
            self.assertEqual(job.units, before)

    def test_a_recitation_stops_before_the_first_word_after_it(self):
        with tempfile.TemporaryDirectory() as directory:
            job = make_job(directory)
            job.data["recitations"] = [{"start": 2.0, "end": 3.2, "text": "ولو بسط"}]   # ran into «وصف» (3.0)
            with patch.object(pipeline, "SpeechWorker", FakeWorker):
                align.align_lines(job, Settings(), log=lambda *_: None)
            r = job.data["recitations"][0]
            self.assertAlmostEqual(r["end"], 3.0 - align.GUARD_S, places=3)
            self.assertEqual(r["found_end"], 3.2)


class InOrderWorker(FakeWorker):
    """Like CTC: words are placed in order, each at its first place said after the word before it."""
    places = {}

    def align(self, audio, windows, language):
        out = []
        for w in windows:
            row, t = [], w["start"]
            for word in w["words"]:
                spot = next(((a, b) for a, b in self.places.get(pipeline._skeleton(word).strip(), [])
                             if a >= t and b <= w["end"]), None)
                row.append([spot[0], spot[1], 0.9] if spot else None)
                t = spot[1] if spot else t
            out.append(row)
        return out


class WindowTests(unittest.TestCase):
    def test_a_line_that_fits_its_time_does_not_reach_into_an_intro_without_a_line(self):
        InOrderWorker.places = {"ا": [(0.1, 0.3)], "السلام": [(8.5, 9.0), (13.45, 13.9)], "عليكم": [(9.1, 9.5), (14.0, 14.5)],
                                "ورحمة": [(14.6, 15.0)], "الله": [(15.05, 15.35)], "لا": [(16.0, 16.2)],
                                "زلنا": [(16.3, 16.8)], "في": [(16.9, 17.0)], "التفسير": [(17.1, 17.9)]}
        with tempfile.TemporaryDirectory() as directory:
            job = make_job(directory)
            job.data["units"] = [
                {"id": 1, "start": 0.0, "end": 0.44, "speaker": "S1", "ar": "ا", "en": ""},
                {"id": 2, "start": 13.4, "end": 15.4, "speaker": "S1", "ar": "السلام عليكم ورحمة الله", "en": ""},
                {"id": 3, "start": 16.0, "end": 18.0, "speaker": "S1", "ar": "لا زلنا في التفسير", "en": ""}]
            with patch.object(pipeline, "SpeechWorker", InOrderWorker):
                align.align_lines(job, Settings(), log=lambda *_: None)
            self.assertAlmostEqual(job.units[1]["start"], 13.45 - align.EDGE_PAD_S, places=3)   # not 8.5 in the intro

    def test_two_neighbours_claiming_the_same_speech_are_aligned_together(self):
        # A's text needs ~4 s but was recorded as 1 s; B starts at 5 s. Alone, B's first word «الأرض» would be found
        # where A says it (3.5 s); aligned together, each «الأرض» goes to its own line.
        InOrderWorker.places = {"تنبت": [(0.2, 1.0)], "الثمار": [(1.2, 2.0)], "من": [(2.2, 3.0)],
                                "الأرض": [(3.5, 4.0), (5.0, 5.5)], "تعيش": [(5.6, 6.0)], "الأنعام": [(6.2, 7.0)],
                                "عليها": [(7.2, 9.0)]}
        with tempfile.TemporaryDirectory() as directory:
            job = make_job(directory)
            job.data["units"] = [
                {"id": 1, "start": 0.0, "end": 1.0, "speaker": "S1", "ar": "تنبت الثمار من الأرض", "en": ""},
                {"id": 2, "start": 3.2, "end": 9.0, "speaker": "S1", "ar": "الأرض تعيش الأنعام عليها", "en": ""}]
            with patch.object(pipeline, "SpeechWorker", InOrderWorker):
                align.align_lines(job, Settings(), log=lambda *_: None)
            a, b = job.units
            self.assertLessEqual(a["end"], b["start"])
            self.assertEqual(align.timed(b)[0][0], 5.0)


class RecitationWallTests(unittest.TestCase):
    def test_a_line_never_reaches_over_a_verse_that_starts_inside_its_span(self):
        # «تعالى» said 7.6-7.9; a verse recorded from 7.76; the same word heard again 9.3-10.5 inside the verse
        InOrderWorker.places = {"كما": [(6.1, 6.3)], "في": [(6.35, 6.4)], "قوله": [(6.5, 6.7)],
                                "تعالى": [(9.3, 10.5)], "لولا": [(11.3, 11.6)], "اي": [(11.7, 11.8)], "هلا": [(11.9, 12.4)]}
        with tempfile.TemporaryDirectory() as directory:
            job = make_job(directory)
            job.data["recitations"] = [{"start": 7.76, "end": 11.21, "text": "لولا تستغفرون الله"}]
            job.data["units"] = [
                {"id": 1, "start": 5.99, "end": 8.0, "speaker": "S1", "ar": "كما في قوله تعالى", "en": ""},
                {"id": 2, "start": 11.21, "end": 13.0, "speaker": "S1", "ar": "لولا اي هلا", "en": ""}]
            with patch.object(pipeline, "SpeechWorker", InOrderWorker):
                align.align_lines(job, Settings(), log=lambda *_: None)
            self.assertLessEqual(job.units[0]["end"], 8.0)
            self.assertEqual(job.data["recitations"][0]["start"], 7.76)     # the verse keeps its start


FORMULA_SAID = {"ان": (0.0, 0.3), "الله": (0.32, 0.6), "سبحانه": (0.62, 1.0), "وتعالى": (1.02, 1.5), "يعلم": (1.9, 2.4)}


def formula_line():
    words = [[*FORMULA_SAID[w], w, 0.9] for w in ("ان", "الله", "سبحانه", "وتعالى", "يعلم")]
    u = {"id": 1, "start": 0.0, "end": 2.45, "speaker": "S1", "ar": "ان الله سبحانه وتعالى يعلم",
         "en": "that {{الله سبحانه وتعالى|Allah, glorified and exalted,}} knows"}
    align.set_words(u, words)
    return u


class FormulaTests(unittest.TestCase):
    def test_the_formula_span_and_its_limits_come_from_the_aligned_words(self):
        start, end, before, after = align.formula_span(formula_line(), "الله سبحانه وتعالى")
        self.assertEqual((start, end), (0.32, 1.5))
        self.assertEqual((before, after), (0.3, 1.9))          # the end of «ان», the start of «يعلم»

    def test_a_split_cuts_at_the_aligned_words_and_each_piece_keeps_its_own(self):
        with tempfile.TemporaryDirectory() as directory:
            job = pipeline.Job(directory)
            job.data = {"direction": "ar-en", "duration": 3.0, "units": [formula_line()]}
            with patch.object(pipeline, "snap_to_pauses", side_effect=lambda j, a, b, **kw: (a, b)), \
                    patch.object(pipeline, "word_lag", side_effect=AssertionError("aligned words have no lag")):
                self.assertTrue(pipeline.split_dhikr(job, log=lambda *_: None, s=Settings(max_speedup=1.5)))
            kept = [u for u in job.units if u.get("keep_original")]
            self.assertEqual(len(kept), 1)
            self.assertEqual((kept[0]["start"], kept[0]["end"]), (0.32, 1.5))
            self.assertEqual(kept[0]["ar"], "الله سبحانه وتعالى")
            self.assertTrue(all(align.has_words(u) for u in job.units))
            self.assertEqual([u["ar"] for u in job.units], ["ان", "الله سبحانه وتعالى", "يعلم"])


class MeaningFirstTests(unittest.TestCase):
    def test_words_with_no_time_join_the_english_before_them_not_the_arabic(self):
        # «عذابُ جهنم، والعياذُ بالله، مُهين. نسأل الله أن يعيذنا»: "is humiliating" has 0.3 s between two kept pieces
        said = [[0.0, 2.0, "عذاب", 0.9], [2.05, 2.8, "جهنم", 0.9], [2.9, 3.2, "والعياذ", 0.9], [3.22, 3.5, "بالله", 0.9],
                [3.52, 3.8, "مهين", 0.9], [3.85, 4.4, "نسأل", 0.9], [4.42, 4.7, "الله", 0.9], [4.72, 5.3, "ان", 0.9],
                [5.32, 6.0, "يعيذنا", 0.9]]
        u = {"id": 1, "start": 0.0, "end": 6.05, "speaker": "S1", "ar": " ".join(w[2] for w in said),
             "en": "Hell's punishment, {{والعياذ بالله|refuge is sought in Allah}}, is humiliating. "
                   "{{نسأل الله ان يعيذنا|We ask Allah to protect us}}"}
        align.set_words(u, said)
        with tempfile.TemporaryDirectory() as directory:
            job = pipeline.Job(directory)
            job.data = {"direction": "ar-en", "duration": 7.0, "units": [u]}
            with patch.object(pipeline, "snap_to_pauses", side_effect=lambda j, a, b, **kw: (a, b)):
                pipeline.split_dhikr(job, log=lambda *_: None, s=Settings(max_speedup=1.5))
        english = [x for x in job.units if not x.get("keep_original")]
        self.assertEqual(len(english), 1)
        self.assertEqual(english[0]["en"], "Hell's punishment is humiliating.")       # the meaning is still said
        kept = [x for x in job.units if x.get("keep_original")]
        self.assertIn("مهين", " ".join(k["ar"] for k in kept))                      # its Arabic plays as it was
        self.assertNotIn("humiliating", " ".join(k["en"] for k in kept))


class SmoothTests(unittest.TestCase):
    def test_a_line_that_took_moved_words_is_reworded_and_voiced_again(self):
        with tempfile.TemporaryDirectory() as directory:
            job = pipeline.Job(directory)
            job.data = {"direction": "ar-en", "translation_model": "claude-sonnet-5-5", "units": [
                {"id": 1, "start": 0, "end": 3, "speaker": "S1", "ar": "x", "en": "at the time that chose.",
                 "carried": True, "tts": {"wav": "old.wav"}},
                {"id": 2, "start": 3, "end": 6, "speaker": "S1", "ar": "y",
                 "en": "So {{قوله تعالى|His saying}} goes, in fact.", "carried": True},
                {"id": 3, "start": 6, "end": 9, "speaker": "S1", "ar": "z", "en": "untouched", "tts": {"wav": "keep.wav"}}]}
            reply = [{"id": 1, "en": "at the time He chose."},
                     {"id": 2, "en": "So His saying goes, in fact."}]          # dropped the marker: ignored
            with patch.object(pipeline, "_ask_json", return_value=reply), patch.object(pipeline.ChatLLM, "for_settings"):
                self.assertEqual(pipeline.smooth_carried(job, Settings(), log=lambda *_: None), 1)
            first, second, third = job.units
            self.assertEqual(first["en"], "at the time He chose.")
            self.assertNotIn("tts", first)                       # voiced again for the new wording
            self.assertEqual(second["en"], "So {{قوله تعالى|His saying}} goes, in fact.")
            self.assertEqual(third["tts"], {"wav": "keep.wav"})
            self.assertFalse(any("carried" in u for u in job.units))

    def test_the_translator_is_told_to_keep_the_speakers_order(self):
        task = pipeline.dhikr_task(Settings(keep_honorifics=True))
        self.assertIn("speaker's order", task)
        self.assertIn("at the time chosen by", task)


class SettleLeadInTests(unittest.TestCase):
    def test_a_short_line_that_cannot_be_said_in_its_time_plays_in_the_speakers_arabic(self):
        with tempfile.TemporaryDirectory() as directory:
            job = pipeline.Job(directory)
            job.data = {"direction": "ar-en", "duration": 5.0, "units": [
                {"id": 1, "start": 0.0, "end": 0.4, "speaker": "S1", "ar": "قال", "en": "He said,",
                 "tts": {"wav": "tts/1.wav"}},
                {"id": 2, "start": 0.4, "end": 2.0, "speaker": "S1", "ar": "تعالى", "en": "the Exalted",
                 "keep_original": True, "tts": {"wav": "tts/2.wav", "original": True}}]}
            with patch.object(pipeline, "_read_line_audio", return_value=np.zeros(pipeline.SR, dtype=np.float32)), \
                    patch.object(pipeline, "line_room", return_value=(0.4, 0.3)), \
                    patch.object(pipeline, "original_slice", return_value=np.zeros(10, dtype=np.float32)):
                job.path("tts", "x").parent.mkdir(parents=True, exist_ok=True)
                self.assertTrue(pipeline.settle_lead_ins(job, Settings(max_speedup=1.5), log=lambda *_: None))
            self.assertEqual(len(job.units), 1)
            kept = job.units[0]
            self.assertEqual((kept["start"], kept["end"], kept["ar"]), (0.0, 2.0, "قال تعالى"))
            self.assertTrue(kept["tts"]["original"])


class QualityCheckTests(unittest.TestCase):
    def test_silence_while_the_speaker_talks_a_quiet_line_and_a_late_kept_piece_are_found(self):
        with tempfile.TemporaryDirectory() as directory:
            job = pipeline.Job(directory)
            job.path("work", "x").parent.mkdir(parents=True, exist_ok=True)
            sr = pipeline.SR
            track = (np.random.default_rng(0).standard_normal(sr * 20) * 0.1).astype(np.float32)
            track[sr * 5:sr * 9] = 0.0                       # the dub silent 5-9 s ...
            track[sr * 12:sr * 14] *= 0.001                   # ... and one line barely audible
            sf.write(job.path("work", "dub_track.wav"), track, sr, subtype="FLOAT")
            db = np.full(20 * 50, -10.0)                     # ... while the speaker talks all along
            units = [{"id": 1, "start": 0.0, "end": 10.0, "place": 0.0, "dub_end": 5.0, "tts": {"wav": "a"}, "en": "x"},
                     {"id": 2, "start": 12.0, "end": 14.0, "place": 12.0, "dub_end": 14.0, "tts": {"wav": "b"}, "en": "y"},
                     {"id": 3, "start": 15.0, "end": 16.0, "place": 15.4, "dub_end": 16.4, "keep_original": True,
                      "tts": {"wav": "c", "original": True}, "en": "z"}]
            job.data = {"direction": "ar-en", "units": units}
            with patch.object(pipeline, "_frame_db_of", return_value=(db, -30.0)):
                faults = pipeline.quality_check(job, Settings(), units, log=lambda *_: None)
            kinds = sorted({k for k, _, _ in faults})
            self.assertEqual(kinds, ["late", "quiet", "silent"])
            self.assertTrue(any(w.startswith("QA:") for w in units[0]["warnings"]))


if __name__ == "__main__":
    unittest.main()
