import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import soundfile as sf

from dubber import pipeline
from dubber.config import Settings


class SourceRecoveryTests(unittest.TestCase):
    def test_fitting_receives_speaker_context_and_original_meaning(self):
        units = [{"id": 1, "speaker": "S1", "ar": "هذا تحذير", "en": "This is a warning."},
                 {"id": 2, "speaker": "S2", "ar": "من شاء فليفعل", "en": "Do it.",
                  "en_before_shorten": "Whoever wishes may do so."},
                 {"id": 3, "speaker": "S1", "ar": "ثم يأتي الجزاء", "en": "Then comes the consequence."}]
        job = SimpleNamespace(units=units, data={"direction": "ar-en"}, save=lambda:None)
        with tempfile.TemporaryDirectory() as directory:
            job.path=lambda *p:Path(directory).joinpath(p[-1])
            from unittest.mock import MagicMock
            llm=MagicMock()
            llm.chat.return_value='[{"id":2,"en":"Whoever wishes may do so."}]'
            with patch.object(pipeline.ChatLLM,"for_settings",return_value=llm), patch.object(pipeline,"gpu_for_llm"):
                pipeline._rewrite(job,Settings(),{2:3},pipeline.SHORTEN,"max {} words","Shortening","shortened",lambda *_:None,[],None)
            system,user=llm.chat.call_args.args[1:3]
            self.assertIn("Meaning takes priority over the word budget",system)
            self.assertIn("[S2]",user)
            self.assertIn("context only [S1]",user)
            self.assertIn("Original meaning before fitting: Whoever wishes may do so.",user)

    def test_preserved_audio_is_never_sped_up_to_fill_a_short_slot(self):
        units = [{"id": 1, "start": 0., "end": 1., "tts": {"original": True}},
                 {"id": 2, "start": .7, "end": 1.7, "tts": {"original": True}}]
        job = SimpleNamespace(data={"duration": 2.}, save=lambda: None)
        def place(job, track, unit, wav, position, **kwargs):
            unit.update(place=position, dub_end=position+len(wav)/pipeline.SR, dub_end_raw=position+len(wav)/pipeline.SR)
            return track
        with patch.object(pipeline, "enhance_takes"), patch.object(pipeline, "track_units", return_value=units), \
                patch.object(pipeline, "_read_line_audio", return_value=np.zeros(pipeline.SR)), \
                patch.object(pipeline, "_place_clip", side_effect=place), patch.object(pipeline, "_write_track"), \
                patch.object(pipeline, "ffmpeg", side_effect=AssertionError("original audio was accelerated")):
            pipeline.build_track(job, Settings())
        self.assertEqual([u["speedup"] for u in units], [1., 1.])

    def test_voicing_never_joins_narration_across_a_preserved_quote(self):
        with tempfile.TemporaryDirectory() as directory:
            job = pipeline.Job(directory)
            job.data = {"recitations": [{"start": 2., "end": 4.}], "units": [
                {"id": 1, "start": 0., "end": 2., "speaker": "S1", "ar": "قال", "en": "He said:"},
                {"id": 2, "start": 4., "end": 6., "speaker": "S1", "ar": "ثم", "en": "Then he continued."}]}
            self.assertFalse(pipeline.join_split_sentences(job, lambda *_: None))
            self.assertEqual(len(job.units), 2)

    def test_mixed_proofread_quote_is_preserved_before_translation_without_llm_tags(self):
        with tempfile.TemporaryDirectory() as directory:
            job = pipeline.Job(directory)
            text = "اسمع يا أخي هل جزاء الإحسان إلا الإحسان ثم اعمل بهذا"
            words = [{"word": w, "start": k*.5, "end": k*.5+.4} for k,w in enumerate(text.split())]
            job.data = {"direction": "ar-en", "duration": 10., "pieces": [{"speaker": "S1", "words": words}],
                        "units": [{"id": 1, "start": 0., "end": 6., "speaker": "S1", "ar": text, "ar_asr": text, "en": ""}]}
            pipeline._preserve_proofread_recitations(job, Settings(), lambda *_: None)
            self.assertEqual(len(job.data["recitations"]), 1)
            self.assertEqual(job.data["recitations"][0]["verse"], "55:60")
            self.assertEqual([u["ar"] for u in job.units], ["اسمع يا أخي", "ثم اعمل بهذا"])


    def test_partial_formula_match_uses_a_more_complete_single_cache(self):
        with tempfile.TemporaryDirectory() as directory:
            job = pipeline.Job(directory)
            job.data = {"pieces": [{"speaker": "S1", "words": [
                {"word": "سبحان", "start": 1., "end": 1.5},
                {"word": "خطأ", "start": 1.5, "end": 2.}]}]}
            alternate = [{"word": "سبحان", "start": 1., "end": 1.5},
                         {"word": "الله", "start": 1.5, "end": 2.}]
            with patch.object(pipeline, "_line_words", return_value=alternate):
                self.assertEqual(pipeline.dhikr_span(job, {"speaker": "S1", "start": 1., "end": 2.}, "سبحان الله")[:2], (1., 2.))


    def test_formula_uses_full_whisper_timings_without_recognizing_a_crop_again(self):
        with tempfile.TemporaryDirectory() as directory:
            job = pipeline.Job(directory)
            job.path("work", "asr.json").write_text(json.dumps({"segments": [{"text": "سبحان الله"}]}), encoding="utf-8")
            job.path("work", "asr_words.json").write_text(json.dumps({"segments": [{"words": [
                {"word": "سبحان", "start": 1., "end": 1.5},
                {"word": "الله", "start": 1.5, "end": 2.}]}]}), encoding="utf-8")
            with patch.object(pipeline, "_line_words", side_effect=AssertionError("unnecessary second recognition")):
                self.assertEqual(pipeline.dhikr_span(job, {"start": 1., "end": 2.}, "سبحان الله")[:2], (1., 2.))

    def test_independent_transcript_context_excludes_unrelated_audio(self):
        segments = [{"start": 1., "end": 2., "text": "before"},
                    {"start": 2., "end": 3., "text": "reply"},
                    {"start": 3., "end": 4., "text": "after"}]
        self.assertEqual(pipeline._timing_context(segments, {"start": 2., "end": 3.}), "[2.00-3.00] reply")

    def test_grouping_preserves_speaker_at_an_overlapping_boundary(self):
        pieces = [{"id": 1, "start": 1., "end": 3., "speaker": "S2", "text": "reply"},
                  {"id": 2, "start": 2.9, "end": 3., "speaker": "S1", "text": "next"}]
        job = SimpleNamespace(data={"pieces": pieces}, units=[
            {"start": 1., "end": 3., "speaker": "S2"},
            {"start": 2.9, "end": 3.5, "speaker": "S1"}])
        with patch.object(pipeline, "gpu_for_llm"), patch.object(pipeline.ChatLLM, "for_settings"), \
                patch.object(pipeline, "_ask_json", return_value=[{"pieces": [1]}, {"pieces": [2]}]):
            self.assertTrue(pipeline._group_sentences(job, Settings(), "test", lambda *_: None))
        self.assertEqual([u["speaker"] for u in job.data["units"]], ["S2", "S1"])

    def test_dhikr_split_does_not_duplicate_caches_or_mix_simultaneous_speakers(self):
        with tempfile.TemporaryDirectory() as directory:
            job = pipeline.Job(directory)
            words = [{"word": w, "start": a, "end": b} for w, a, b in
                     [("قل", 0., .8), ("سبحان", 1., 1.8), ("الله", 2., 2.8),
                      ("ثم", 3.2, 3.8), ("تابع", 4., 4.8)]]
            job.data = {"duration": 5., "pieces": [
                {"speaker": "S1", "words": words},
                {"speaker": "S2", "words": [{"word": "نعم", "start": 2.1, "end": 2.5}]}], "units": [
                {"id": 1, "start": 0., "end": 5., "speaker": "S1", "ar": "قل سبحان الله ثم تابع",
                 "ar_asr": "قل سبحان الله ثم تابع", "en": "Say {{سبحان الله|Glory be to Allah}} then continue"}]}
            for name in ("words_0_5.json", "words_0_6.json", "words_0_7.json"):
                job.path("work", name).write_text(json.dumps(words), encoding="utf-8")
            with patch.object(pipeline, "dhikr_span", return_value=(1., 3., .9, 3.1)), \
                    patch.object(pipeline, "word_lag", return_value=0.), \
                    patch.object(pipeline, "snap_to_pauses", side_effect=lambda job, a, b, **kw: (a, b)):
                pipeline.split_dhikr(job, log=lambda *_: None)
            self.assertEqual([u["ar_asr"] for u in job.units], ["قل", "سبحان الله", "ثم تابع"])
            self.assertTrue(job.units[1]["keep_original"])

    def test_cache_crops_cannot_triple_source_words_or_remove_real_repetitions(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "work").mkdir()
            word = {"word": "اختر", "start": 1.0, "end": 1.2}
            for name in ("words_0_2.json", "words_0_3.json", "words_0_4.json"):
                (root / "work" / name).write_text(json.dumps([word]), encoding="utf-8")
            repeated = {"word": "اختر", "start": 1.3, "end": 1.5}
            job = SimpleNamespace(dir=root, data={"pieces": [{"words": [word, repeated]}]},
                                  path=lambda *p: root.joinpath(*p), units=[])
            with patch.object(pipeline, "_asr_words", return_value=[]):
                ledger = pipeline._source_word_ledger(job)
            self.assertEqual(ledger, [word, repeated])

    def test_secondary_turn_survives_even_when_primary_activity_is_one(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "work").mkdir()
            sf.write(root / "work/audio16k.wav", np.zeros(64000), 16000)

            def path(*parts):
                p = root.joinpath(*parts)
                p.parent.mkdir(parents=True, exist_ok=True)
                return p

            job = SimpleNamespace(dir=root, data={}, path=path)
            fine = {"source": "nemotron", "names": ["S1", "S2"], "t": (np.arange(100)+.5)*.04,
                    "sim": np.array([[1.0, .99 if 25 <= k < 50 else .01] for k in range(100)])}
            words = [{"word": "قبل", "start": .2, "end": .4},
                     {"word": "حديث", "start": 1.2, "end": 1.5},
                     {"word": "بعد", "start": 2.8, "end": 3.0}]
            pieces = [{"start": .2, "end": 3., "text": "قبل حديث بعد", "words": words}]
            s = Settings()
            with patch.object(pipeline, "asr", return_value={"segments": [{"text": "لكن الوعد قدام"}]}):
                result, labels = pipeline.recover_overlap_turns(job, pieces, ["S1"], fine, s, log=lambda *_: None)
            self.assertIn("S2", labels)
            self.assertEqual([p["text"] for p, label in zip(result, labels) if label == "S2"], ["لكن الوعد قدام"])
            # Different simultaneous primary words are preserved, not deleted
            # just because a secondary voice is also active.
            self.assertIn("حديث", " ".join(p["text"] for p, label in zip(result, labels) if label == "S1"))
            with patch.object(pipeline, "asr", side_effect=AssertionError("cached turn called ASR again")):
                pipeline.recover_overlap_turns(job, pieces, ["S1"], fine, s, log=lambda *_: None)


if __name__ == "__main__":
    unittest.main()
