"""Offline checks for sequential language generation and pre-render output history."""
import copy
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from dubber import pipeline, runs, tracks
from dubber.config import Settings


class Job:
    def __init__(self, directory, direction="ar-en"):
        self.dir = Path(directory)
        self.data = {"direction": direction, "duration": 5, "units": [
            {"id": 1, "speaker": "S1", "start": 0, "end": 3, "ar": "ذكر الله", "en": "English."}],
                     "outputs": []}
    @property
    def units(self):
        return self.data["units"]
    def path(self, *parts):
        result = self.dir.joinpath(*parts)
        result.parent.mkdir(parents=True, exist_ok=True)
        return result
    def save(self):
        pass


class BatchPreservationTests(unittest.TestCase):
    def output(self, job, content=b"finished-video", subtitle="Saved captions"):
        target = job.data["direction"].split("-")[1]
        video = job.path("output", target, "dubbed_burned.mp4")
        captions = job.path("output", target, f"subs_{target}.srt")
        video.write_bytes(content)
        captions.write_text(subtitle, encoding="utf-8")
        job.data["outputs"] = [p.relative_to(job.dir).as_posix() for p in (video, captions)]
        return video, captions

    def test_archives_untracked_language_even_when_another_language_has_runs(self):
        with tempfile.TemporaryDirectory() as temp:
            job = Job(temp, "ar-fr")
            job.data["runs"] = [{"id": 1, "direction": "ar-en", "status": "done", "outputs": []}]
            video, _ = self.output(job)
            saved = runs.ensure_working_archive(job, Settings())
            self.assertEqual(saved["id"], 2)
            self.assertEqual(saved["direction"], "ar-fr")
            self.assertEqual(job.data["active_run"], 2)
            self.assertEqual((job.dir / saved["outputs"][0]).read_bytes(), video.read_bytes())
            self.assertEqual(saved["subtitle_naming"], "language")

    def test_unchanged_complete_archive_is_not_duplicated(self):
        with tempfile.TemporaryDirectory() as temp:
            job = Job(temp)
            self.output(job)
            first = runs.ensure_working_archive(job, Settings())
            self.assertIsNone(runs.ensure_working_archive(job, Settings()))
            self.assertEqual(len(job.data["runs"]), 1)
            self.assertEqual(job.data["active_run"], first["id"])

    def test_changed_working_bytes_are_preserved_without_touching_old_archive(self):
        with tempfile.TemporaryDirectory() as temp:
            job = Job(temp)
            video, _ = self.output(job, b"old-video")
            first = runs.ensure_working_archive(job, Settings())
            video.write_bytes(b"new-video")   # same length, so size alone must not count as a match
            second = runs.ensure_working_archive(job, Settings())
            self.assertEqual((job.dir / first["outputs"][0]).read_bytes(), b"old-video")
            self.assertEqual((job.dir / second["outputs"][0]).read_bytes(), b"new-video")

    def test_matching_archive_repairs_stale_active_run_for_failure_restore(self):
        with tempfile.TemporaryDirectory() as temp:
            job = Job(temp, "ar-fr")
            self.output(job)
            saved = runs.ensure_working_archive(job, Settings())
            job.data["active_run"] = None
            self.assertIsNone(runs.ensure_working_archive(job, Settings()))
            self.assertEqual(job.data["active_run"], saved["id"])
            self.assertEqual(len(job.data["runs"]), 1)

    def test_changed_working_lines_are_preserved_even_when_output_bytes_match(self):
        with tempfile.TemporaryDirectory() as temp:
            job = Job(temp)
            self.output(job)
            first = runs.ensure_working_archive(job, Settings())
            job.units[0]["en"] = "Reviewed translation."
            second = runs.ensure_working_archive(job, Settings())
            self.assertNotEqual(first["id"], second["id"])
            self.assertIn("Reviewed translation.",
                          (job.dir / "runs" / str(second["id"]) / "units.json").read_text(encoding="utf-8"))

    def test_missing_saved_lines_and_mutable_history_paths_do_not_count_as_safe(self):
        with tempfile.TemporaryDirectory() as temp:
            job = Job(temp)
            self.output(job)
            first = runs.ensure_working_archive(job, Settings())
            (job.dir / "runs" / str(first["id"]) / "units.json").unlink()
            second = runs.ensure_working_archive(job, Settings())
            second["outputs"] = list(job.data["outputs"])
            third = runs.ensure_working_archive(job, Settings())
            self.assertEqual(third["id"], 3)

    def test_reset_from_shared_source_does_not_mutate_saved_track_or_source(self):
        with tempfile.TemporaryDirectory() as temp:
            job = Job(temp)
            job.units[0].update(tts={"wav": "tts/old.wav"}, keep_original=True, place=0)
            tracks.remember_source(job)
            source = copy.deepcopy(job.data["base_units"])
            original = copy.deepcopy(job.units)
            self.output(job)
            saved = runs.ensure_working_archive(job, Settings())
            tracks.switch(job, "ar-fr")
            job.data["units"] = copy.deepcopy(job.data["base_units"])
            job.units[0]["en"] = "Français."
            self.assertEqual(job.data["base_units"], source)
            self.assertNotIn("tts", job.units[0])
            self.assertNotIn("keep_original", job.units[0])
            tracks.switch(job, "ar-en")
            self.assertEqual(job.units, original)
            self.assertTrue((job.dir / saved["outputs"][0]).is_file())

    def test_line_reference_cache_uses_exact_span_source_and_speaker_sample(self):
        with tempfile.TemporaryDirectory() as temp:
            job = Job(temp)
            source = job.path("work", "audio24k.wav")
            source.write_bytes(b"source-one")
            base = job.path("work", "ref_S1.wav")
            base.write_bytes(b"speaker-reference")
            voicer = pipeline.Voicer.__new__(pipeline.Voicer)
            voicer.job = job
            line = job.units[0]
            first = voicer.line_ref_path(line, base)
            first.write_bytes(b"saved-reference")
            self.assertEqual(first, voicer.line_ref_path(line, base))
            changed_end = voicer.line_ref_path({**line, "end": 4}, base)
            self.assertNotEqual(first, changed_end)
            source.write_bytes(b"source-two-longer")
            changed_source = voicer.line_ref_path(line, base)
            self.assertNotEqual(first, changed_source)
            base.write_bytes(b"different-speaker-reference")
            self.assertNotEqual(changed_source, voicer.line_ref_path(line, base))
            self.assertEqual(first.read_bytes(), b"saved-reference")

    def test_tts_cache_stays_separate_even_if_two_targets_have_identical_text(self):
        with tempfile.TemporaryDirectory() as temp:
            job = Job(temp)
            reference = job.path("work", "reference.wav")
            reference.write_bytes(b"same-source-speaker")
            voicer = pipeline.Voicer.__new__(pipeline.Voicer)
            voicer.s = Settings()
            voicer.refs = lambda u, v: (reference, None)
            voicer.text_for = lambda u, v: ("Allah", "")
            voice = {"engine": "higgs", "voice": "clone"}
            english = voicer.key(job.units[0], {**voice, "lang": "en"})
            french = voicer.key(job.units[0], {**voice, "lang": "fr"})
            self.assertNotEqual(english, french)

    def test_source_refresh_removes_only_label_bound_work_references(self):
        with tempfile.TemporaryDirectory() as temp:
            job = Job(temp)
            removed = [job.path("work", name) for name in ("speaker_clean_S1.wav", "anchor_S2_bm_lewis.wav")]
            kept = [job.path("work", name) for name in ("audio24k.wav", "vocals44.wav", "ref_line_0001_hash.wav")]
            kept += [job.path("tts", "0001_hash.wav"), job.path("output", "en", "dubbed.mp4"),
                     job.path("runs", "1", "output", "dubbed.mp4")]
            for file in removed + kept:
                file.write_bytes(b"preserved-media")
            pipeline.invalidate_speaker_references(job)
            self.assertTrue(all(not file.exists() for file in removed))
            self.assertTrue(all(file.read_bytes() == b"preserved-media" for file in kept))

    def test_tts_cache_changes_when_only_the_emotion_audio_changes(self):
        with tempfile.TemporaryDirectory() as temp:
            job = Job(temp)
            reference = job.path("work", "reference.wav")
            reference.write_bytes(b"same-source-speaker")
            emotion = job.path("work", "emo", "0001.wav")
            emotion.write_bytes(b"tone-one")
            voicer = pipeline.Voicer.__new__(pipeline.Voicer)
            voicer.s = Settings()
            voicer.refs = lambda u, v: (reference, emotion)
            voicer.text_for = lambda u, v: ("Same words", "")
            voice = {"engine": "indextts", "voice": "bm_lewis", "emotion_from_original": True}
            previous = voicer.key(job.units[0], voice)
            self.assertEqual(previous, voicer.key(job.units[0], voice))
            emotion.write_bytes(b"tone-two")
            self.assertNotEqual(previous, voicer.key(job.units[0], voice))

    def test_source_refresh_never_removes_a_resolved_file_outside_work(self):
        with tempfile.TemporaryDirectory() as temp:
            job = Job(temp)
            job.path("work", "dummy.wav").write_bytes(b"work")
            outside = job.path("runs", "1", "speaker_clean_S1.wav")
            outside.write_bytes(b"saved")
            with patch.object(Path, "glob", return_value=[outside]):
                pipeline.invalidate_speaker_references(job)
            self.assertEqual(outside.read_bytes(), b"saved")


if __name__ == "__main__":
    unittest.main()
