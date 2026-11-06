"""Quran recitation found right after transcription and kept out of the lines (Recitation and dhikr on)."""
import tempfile
import pathlib
import unittest
from unittest.mock import MagicMock, patch

from dubber import pipeline, quran, render


def timed(text, start, step=0.5):
    return [{"word": w, "start": start + k * step, "end": start + k * step + step * 0.8} for k, w in enumerate(text.split())]


class FakeJob:
    def __init__(self, direction="ar-en", root=None):
        self.data = {"direction": direction, "duration": 60}
        self.dir = pathlib.Path(root or ".")
        self.units = []

    def path(self, *parts):
        return self.dir.joinpath(*parts)


class Matching(unittest.TestCase):
    def test_a_recited_verse_matches_even_with_a_misheard_word(self):
        share, verse = quran.share("إن الإنسان لفي خسر إلا الذين آمنوا وعملوا الصالحات وتواصوا")
        self.assertEqual((share, verse), (1.0, "103:2"))
        self.assertGreaterEqual(quran.share("قل جاء الحق وزهق البطل إن الباطل كان زهوقا")[0], 0.75)

    def test_ordinary_speech_and_short_formulas_do_not(self):
        self.assertLess(quran.share("طيب وش علاقتنا بالروم يا رب هذا سؤال مهم جدا")[0], 0.3)
        self.assertEqual(quran.share("إن شاء الله"), (0.0, None))

    def test_tashkeel_and_letter_shapes_are_ignored(self):
        self.assertEqual(quran.share("وَاللَّهُ لَا يَهْدِي الْقَوْمَ الْفَاسِقِينَ")[0], 1.0)


class FindInArabic(unittest.TestCase):
    def test_whole_verse_pieces_leave_and_a_verse_inside_a_piece_is_cut_out(self):
        verse = "إن الإنسان لفي خسر إلا الذين آمنوا وعملوا الصالحات"
        mixed = "قال الشيخ يا إخوة " + "وتواصوا بالحق وتواصوا بالصبر والعصر إن الإنسان" + " فهذا هو المعنى"
        pieces = [{"id": 1, "start": 0.0, "end": 4.0, "text": "السلام عليكم يا إخوة", "words": timed("السلام عليكم يا إخوة", 0.0)},
                  {"id": 2, "start": 5.0, "end": 9.5, "text": verse, "words": timed(verse, 5.0)},
                  {"id": 3, "start": 10.0, "end": 19.0, "text": mixed, "words": timed(mixed, 10.0)}]
        out, found = pipeline.find_recitations(FakeJob(), MagicMock(), pieces, None, "a16.wav", log=lambda *a: None)
        self.assertEqual([p["text"] for p in out], ["السلام عليكم يا إخوة", "قال الشيخ يا إخوة", "فهذا هو المعنى"])
        self.assertEqual([p["id"] for p in out], [1, 2, 3])
        self.assertEqual(len(found), 2)
        self.assertEqual((found[0]["start"], found[0]["end"], found[0]["verse"]), (5.0, 9.5, "103:2-3"))   # the run goes on into 103:3
        self.assertEqual(found[1]["text"], "وتواصوا بالحق وتواصوا بالصبر والعصر إن الإنسان")
        self.assertEqual((found[1]["start"], found[1]["end"]), (11.9, 15.5))      # from the word before to the word after

    def test_without_word_timings_a_mixed_piece_stays_for_the_translator(self):
        text = "قال الشيخ يا إخوة اسمعوا وتواصوا بالحق وتواصوا بالصبر فهذا هو المعنى"
        pieces = [{"id": 1, "start": 0.0, "end": 6.0, "text": text, "words": []}]
        out, found = pipeline.find_recitations(FakeJob(), MagicMock(), pieces, None, "a16.wav", log=lambda *a: None)
        self.assertEqual((len(out), found), (1, []))


class FindInEnglish(unittest.TestCase):
    def test_arabic_recited_where_english_whisper_wrote_nothing(self):
        before, after = timed("but endow us with this life", 381.4), timed("They had come", 409.4)
        pieces = [{"id": 1, "start": 381.3, "end": 410.6, "text": "but endow us with this life They had come",
                   "words": before + after}]
        worker = MagicMock()
        worker.transcribe.return_value = {"segments": [{"text": "إنا آمنا بربنا ليغفر لنا خطايانا وما أكرهتنا عليه من السحر"}]}
        with patch.object(pipeline, "SpeechWorker", return_value=worker), patch.object(pipeline, "ffmpeg"):
            out, found = pipeline.find_recitations(FakeJob("en-ar"), MagicMock(whisper_model="large-v3", speech_url=""),
                                                   pieces, [[381.3, 410.6]], "a16.wav", log=lambda *a: None)
        self.assertEqual(worker.transcribe.call_args.args[1], "ar")
        self.assertEqual(len(found), 1)
        self.assertAlmostEqual(found[0]["start"], before[-1]["end"], places=2)
        self.assertAlmostEqual(found[0]["end"], 409.4, places=2)
        self.assertEqual([p["text"] for p in out], ["but endow us with this life", "They had come"])

    def test_a_pause_with_no_quran_in_it_is_left_alone(self):
        words = timed("one two", 0.0) + timed("three four", 5.0)
        pieces = [{"id": 1, "start": 0.0, "end": 6.0, "text": "one two three four", "words": words}]
        worker = MagicMock()
        worker.transcribe.return_value = {"segments": [{"text": "موسيقى"}]}
        with patch.object(pipeline, "SpeechWorker", return_value=worker), patch.object(pipeline, "ffmpeg"):
            out, found = pipeline.find_recitations(FakeJob("en-ar"), MagicMock(whisper_model="large-v3", speech_url=""),
                                                   pieces, [[0.0, 6.0]], "a16.wav", log=lambda *a: None)
        self.assertEqual((found, len(out)), ([], 1))


class OnTheTrack(unittest.TestCase):
    def test_recitations_go_on_the_track_and_end_the_line_before(self):
        with tempfile.TemporaryDirectory() as d:
            job = FakeJob(root=d)
            job.units = [{"id": 1, "start": 0.0, "end": 3.0, "tts": {"wav": "tts/1.wav"}},
                         {"id": 2, "start": 20.0, "end": 22.0, "tts": {"wav": "tts/2.wav"}}]
            job.data["recitations"] = [{"start": 5.0, "end": 15.0, "text": "x", "verse": "103:2"}]
            with patch.object(pipeline, "original_slice", return_value=pipeline.np.zeros(10, dtype="float32")):
                units = pipeline.track_units(job)
            self.assertEqual([u["id"] for u in units], [1, "quran1", 2])
            self.assertTrue(units[1]["tts"]["original"])
            self.assertAlmostEqual(pipeline.slot_of(job, job.units[0]), 5.0 - 0.12)

    def test_no_subtitle_for_a_recitation(self):
        units = [{"place": 0.0, "dub_end": 2.0, "end": 2.0, "en": "Hello there", "ar": "مرحبا"},
                 {"place": 5.0, "dub_end": 15.0, "end": 15.0, "en": "", "ar": "x", "recitation": True}]
        cues = render.cues_for(units, MagicMock(subtitle_chunk_chars=80), 20, 0)
        self.assertEqual(len(cues), 1)
        self.assertLessEqual(cues[0][1], 5.0)

    def test_english_videos_keep_recitation_on(self):
        s = pipeline.Settings()
        s.keep_dhikr = True
        job = FakeJob("en-ar")
        with patch.object(pipeline, "validate_shared_voices"):
            self.assertTrue(pipeline.for_direction(job, s).keep_dhikr)


if __name__ == "__main__":
    unittest.main()


class WhisperLoops(unittest.TestCase):
    def test_a_phrase_said_over_and_over_is_a_loop(self):
        self.assertTrue(pipeline._repeated_phrase("Surah Al -Fatihah. Surah Al -Fatihah. Surah Al -Fatihah."))
        self.assertTrue(pipeline._repeated_phrase("Amen. Amen."))
        self.assertFalse(pipeline._repeated_phrase("Surah Al -Fatihah."))
        self.assertFalse(pipeline._repeated_phrase("Do not be afraid, do not be afraid of him."))

    def test_a_loop_over_a_recitation_does_not_hide_it(self):
        loop = timed("Surah Al Fatihah Surah Al Fatihah Surah Al Fatihah", 10.0, step=1.0)
        pieces = [{"id": 1, "start": 0.0, "end": 3.0, "text": "he said", "words": timed("he said", 0.0)},
                  {"id": 2, "start": 10.0, "end": 19.0, "text": " ".join(w["word"] for w in loop), "words": loop}]
        worker = MagicMock()
        worker.transcribe.return_value = {"segments": [{"text": "قال موسى ما جئتم به السحر إن الله سيبطله"}]}
        with patch.object(pipeline, "SpeechWorker", return_value=worker), patch.object(pipeline, "ffmpeg"):
            out, found = pipeline.find_recitations(FakeJob("en-ar"), MagicMock(whisper_model="large-v3", speech_url=""),
                                                   pieces, [[0.0, 3.0], [10.0, 19.0]], "a16.wav", log=lambda *a: None)
        self.assertEqual((len(found), [p["text"] for p in out]), (1, ["he said"]))


class MDXBackground(unittest.TestCase):
    def test_background_off_skips_separator_even_with_timeline_previews_or_cached_stems(self):
        from dubber.config import Settings
        for cached in (False, True):
            with self.subTest(cached=cached), tempfile.TemporaryDirectory() as d:
                job = pipeline.Job(d)
                job.data = {"source": "source.mp4", "units": []}
                if cached:
                    job.path("work", "background44.wav").write_bytes(b"existing background")
                with patch.object(pipeline, "mdx_background") as separate:
                    pipeline.ensure_background(job, Settings(keep_background=False, timeline_lanes=True))
                separate.assert_not_called()

    def test_background_on_separates_video_even_without_timeline_previews(self):
        from dubber.config import Settings
        with tempfile.TemporaryDirectory() as d:
            job = pipeline.Job(d)
            job.data = {"source": "source.mp4", "units": []}
            settings = Settings(keep_background=True, timeline_lanes=False)
            log = lambda *_: None
            with patch.object(pipeline, "mdx_background") as separate:
                pipeline.ensure_background(job, settings, log)
            separate.assert_called_once_with(job, settings, log)

    def test_background_on_uses_supplied_wav_stem_without_separation(self):
        from dubber.config import Settings
        with tempfile.TemporaryDirectory() as d:
            job = pipeline.Job(d)
            job.data = {"source": "source.wav", "background_source": "background.wav", "units": []}
            with patch.object(pipeline, "mdx_background") as separate:
                pipeline.ensure_background(job, Settings(keep_background=True))
            separate.assert_not_called()

    def test_missing_mdx_is_explicit_instead_of_falling_back_to_bandit(self):
        from dubber.config import Settings
        with tempfile.TemporaryDirectory() as d:
            settings = Settings(mdx_python=str(pathlib.Path(d) / "missing" / "python.exe"))
            with self.assertRaisesRegex(RuntimeError, "MDX background separator is not installed"):
                pipeline.mdx_background(FakeJob(root=d), settings, log=lambda *a: None)

    def test_legacy_background_is_replaced_but_matching_mdx_cache_is_reused(self):
        import io
        import json
        from dubber import mdx
        from dubber.config import Settings
        with tempfile.TemporaryDirectory() as d:
            root = pathlib.Path(d)
            job = pipeline.Job(root)
            job.data = {"source": "source.mp4", "duration": 60, "units": []}
            job.source.write_bytes(b"source identity")
            python = root / "python.exe"; python.write_text("")
            models = root / "models"; models.mkdir()
            (models / mdx.MODEL_FILE).write_bytes(b"model identity")
            settings = Settings(mdx_python=str(python), mdx_model_dir=str(models))
            background = job.path("work", "background44.wav")
            background.write_bytes(b"previous Bandit background")
            seen = []
            def worker(*args, **kwargs):
                command = args[0]
                seen.append(command)
                background.write_bytes(b"new MDX background")
                manifest = pathlib.Path(command[command.index("--manifest") + 1])
                key = command[command.index("--identity") + 1]
                manifest.write_text(json.dumps({"identity": key, "output_stat": mdx.output_stat(background)}))
                process = MagicMock()
                process.stdout = io.StringIO("MDX: background ready\n")
                process.wait.return_value = 0
                return process
            with patch.object(mdx.subprocess, "Popen", side_effect=worker) as launch:
                self.assertTrue(pipeline.mdx_background(job, settings, log=lambda *a: None))
                self.assertEqual(launch.call_count, 1)
                self.assertTrue(pipeline.mdx_background(job, settings, log=lambda *a: None))
                self.assertEqual(launch.call_count, 1)
                self.assertEqual(background.read_bytes(), b"new MDX background")
                self.assertTrue(any("separate_mdx.py" in value for value in seen[0]))
                self.assertFalse(any("bandit" in value.lower() for value in seen[0]))
                # A changed source invalidates the cache; the old separator is never substituted.
                job.source.write_bytes(b"changed source identity")
                self.assertTrue(pipeline.mdx_background(job, settings, log=lambda *a: None))
                self.assertEqual(launch.call_count, 2)
