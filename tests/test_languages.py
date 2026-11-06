"""Offline language routing, translation, track isolation and caption checks. No model calls."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

from dubber import checks, languages, pipeline, render, runs, tracks
from dubber.config import Settings


class Job:
    def __init__(self, directory, direction="ar-en"):
        self.dir = Path(directory)
        self.data = {"direction": direction, "duration": 10, "outputs": [], "units": [
            {"id": 1, "speaker": "S1", "start": 0, "end": 5, "ar": "لا تنس ذكر الله", "en": ""}]}
    @property
    def units(self):
        return self.data["units"]
    @property
    def source(self):
        return self.dir / "source.mp4"
    def path(self, *parts):
        path = self.dir.joinpath(*parts)
        path.parent.mkdir(parents=True, exist_ok=True)
        return path
    def save(self):
        pass


class LanguageRoutingTests(unittest.TestCase):
    def test_catalog_and_brazilian_default(self):
        required = {"bn", "en", "fr", "de", "hi", "id", "it", "ja", "ko", "ms", "no", "fa", "pt", "ru", "es", "sw", "th", "tr", "ur"}
        self.assertEqual(set(languages.DIRECTIONS), {f"ar-{c}" for c in required | {"zh", "bs"}} | {"en-ar"})
        self.assertTrue(languages.direction_info("ar-ur")["target_rtl"])
        self.assertEqual(languages.direction_info("ar-pt")["locale"], "pt-BR")
        self.assertEqual(languages.LANGUAGES["ur"]["voice_engines"], ["higgs", "boson", "omnivoice"])
        self.assertEqual(languages.LANGUAGES["pt"]["iso3"], "por")
        self.assertTrue(languages.direction_info("ar-fa")["target_rtl"])
        self.assertNotIn("am", languages.LANGUAGES)

    def test_all_new_targets_preserve_shared_voices_without_mutating_defaults(self):
        original = Settings()
        original.voices = {"S1": {"engine": "higgs", "voice": "clone", "speed": 1.12, "follow_line": False},
                           "S2": {"engine": "higgs", "voice": "bm_lewis", "speed": .94}}
        for target in (code for code in languages.LANGUAGES if code != "ar"):
            with self.subTest(target=target):
                selected = pipeline.for_direction(Job(".", f"ar-{target}"), original)
                self.assertEqual(set(selected.voices), {"S1", "S2"})
                self.assertTrue(all(v["engine"] == "higgs" and v["lang"] == target
                                    for v in selected.voices.values()))
                self.assertEqual(selected.voices["S1"]["speed"], 1.12)
                self.assertFalse(selected.voices["S1"]["follow_line"])
                self.assertEqual(selected.voices["S2"]["voice"], "bm_lewis")
                self.assertTrue(selected.keep_dhikr)
                self.assertNotIn("lang", original.voices["S1"])
        self.assertEqual(Settings().fr_voice_engine, "higgs")
        self.assertEqual(Settings().ar_voice_engine, "chatterbox")

    def test_removed_language_is_not_a_valid_direction(self):
        with self.assertRaisesRegex(ValueError, "Unknown dub direction"):
            languages.direction_codes("ar-am")

    def test_chatterbox_supported_choices_and_urdu_rejected_before_generation(self):
        settings = Settings()
        for voice in settings.voices.values():
            voice["engine"] = "chatterbox"
        for code in ("fr", "es", "pt"):
            chosen = pipeline.for_direction(Job(".", f"ar-{code}"), settings)
            self.assertEqual(chosen.voices["S1"]["engine"], "chatterbox")
            self.assertEqual(chosen.voices["S1"]["lang"], code)
        with self.assertRaisesRegex(ValueError, "Urdu cannot use chatterbox"):
            pipeline.for_direction(Job(".", "ar-ur"), settings)

    def test_english_direction_settings_are_unchanged(self):
        settings = Settings()
        routed = pipeline.for_direction(Job(".", "ar-en"), settings)
        self.assertEqual(runs.project_config_of(routed), runs.project_config_of(settings))
        self.assertEqual(routed.voices["S1"]["lang"], "en")
        self.assertNotIn("lang", settings.voices["S1"])

    def test_unsupported_engine_cannot_bypass_voice_routing(self):
        voice = pipeline.Voicer.__new__(pipeline.Voicer)
        voice.job = Job(".", "ar-ur")
        voice.s = Settings()
        voice.s.voices = {"S1": {"engine": "chatterbox", "voice": "clone", "lang": "ur"}}
        with self.assertRaisesRegex(ValueError, "Urdu"):
            voice.voice_of({"speaker": "S1"})


class TranslationTests(unittest.TestCase):
    def test_new_scripts_and_whitespace_free_timing_budgets(self):
        for code, script in (("bn", "Bengali"), ("hi", "Devanagari"), ("ja", "kanji"),
                             ("ko", "Hangul"), ("fa", "Persian Arabic"), ("th", "Thai script"), ("no", "Bokmål")):
            self.assertIn(script, pipeline.target_translation_prompt(code))
        for lang, text in (("ja", "アッラーへの感謝を決して忘れてはいけません。"),
                           ("th", "จงอย่าลืมการรำลึกถึงอัลลอฮ์"), ("zh", "不要忘记真主赐予你的一切恩典。")):
            self.assertGreater(pipeline.fitting_size(text, lang), 10)
            self.assertGreater(pipeline._higgs_word_count(text), 3)
        self.assertEqual(pipeline.fitting_size("Do not forget Allah.", "en"), 4)

    def test_unknown_negation_rules_do_not_apply_english_rules_to_other_scripts(self):
        unit = {"ar": "لا تنس الله", "en": "アッラーを忘れないでください。", "start": 0, "end": 8}
        self.assertFalse(any("NEGATION LOST" in w for w in checks.check_line(unit, [], target_language="ja")))

    def test_prompt_target_terms_script_and_dhikr_contract(self):
        for code, name in (("es", "Spanish"), ("ur", "Urdu"), ("pt", "Brazilian Portuguese")):
            prompt = pipeline.target_translation_prompt(code, keep_dhikr=True)
            self.assertIn(name, prompt)
            self.assertIn('"en":', prompt)
            self.assertIn("never English", prompt)
            self.assertIn("{{<exact Arabic words", prompt)
            self.assertIn("every negation", prompt)
        self.assertIn("never Roman Urdu", pipeline.target_translation_prompt("ur"))
        self.assertIn("dhikr", pipeline.target_translation_prompt("pt"))
        self.assertIn("le Prophète", pipeline.FR_PROMPT)

    def test_translation_preserves_target_text_and_tags_checks(self):
        samples = {"es": "No olvides el dhikr de Allah.", "ur": "اللہ کے ذکر کو کبھی نہ بھولو۔",
                   "pt": "Não se esqueça do dhikr de Allah."}
        for target, expected in samples.items():
            with self.subTest(target=target):
                job, settings = Job(".", f"ar-{target}"), Settings()
                settings.keep_dhikr = False
                fake = Mock()
                with patch.object(pipeline, "gpu_for_llm"), patch.object(pipeline.ChatLLM, "for_settings", return_value=fake), \
                        patch.object(pipeline, "_ask_json", return_value=[{"id": 1, "en": expected, "say": expected}]):
                    pipeline.translate(job, settings, log=lambda *args: None)
                self.assertEqual(job.units[0]["en"], expected)
                self.assertEqual(job.units[0]["target_language"], target)
                self.assertFalse(any("NEGATION LOST" in w for w in job.units[0]["warnings"]))

    def test_shorten_never_switches_new_language_to_english(self):
        for code, name in (("es", "Spanish"), ("ur", "Urdu"), ("pt", "Brazilian Portuguese")):
            job, settings = Job(".", f"ar-{code}"), Settings()
            job.units[0]["en"] = "Translated words"
            fake = Mock()
            fake.chat.return_value = json.dumps([{"id": 1, "en": "Shorter words"}])
            with patch.object(pipeline, "gpu_for_llm"), patch.object(pipeline.ChatLLM, "for_settings", return_value=fake):
                pipeline.shorten(job, settings, [1], log=lambda *args: None)
            self.assertIn(name, fake.chat.call_args.args[1])
            self.assertNotIn("English dubbing lines", fake.chat.call_args.args[1])

    def test_unicode_word_and_pronunciation_checks(self):
        expected = "اللہ کے ذکر سے دلوں کو سکون ملتا ہے"
        self.assertGreater(pipeline.words_said(expected, expected), .99)
        self.assertLess(pipeline.words_said(expected, "هذه كلمات عربية مختلفة تماما"), .3)
        self.assertFalse(pipeline.say_matches(expected, "Completely different English words"))
        self.assertTrue(pipeline.say_matches("Não esqueça a oração", "Nao esqueca a oracao"))
        self.assertTrue(pipeline._ends_sentence("اللہ کو کبھی نہیں بھولنا چاہیے۔"))
        self.assertFalse(pipeline._ends_sentence("اللہ کو کبھی"))

    def test_wrong_language_all_takes_cannot_be_published_as_urdu(self):
        voice = pipeline.Voicer.__new__(pipeline.Voicer)
        voice.clone_of = lambda u: (Path("unused.wav"), "original")
        voice._take = Mock(return_value=b"wrong-language-audio")
        voice.right_language = Mock(return_value=False)
        voice.text_for = lambda u, v: ("اللہ کے ذکر سے سکون ملتا ہے", "")
        voice.log = lambda *args: None
        voice.s = Settings(check_takes=True)        # the language check runs only with take checks on
        with self.assertRaisesRegex(RuntimeError, "Line 1:.*verified Urdu take after 4 attempts"):
            voice._checked({"id": 1}, 11, {"engine": "higgs", "voice": "clone", "lang": "ur"})

    def test_urdu_check_accepts_observed_mixed_script_transcript(self):
        # Captured from Ubayy line 4: base Whisper returned Arabic letter forms;
        # large-v3 independently recovered the expected Urdu sentence (apart from the last word).
        expected = "نبی صلی اللہ علیہ وسلم نے فرمایا: ہاں۔"
        heard = "نبیی صلى الله عليه وسلم نفرمیا"
        self.assertLess(pipeline.words_said(expected, heard), pipeline.FOREIGN_WORDS_MIN)
        self.assertGreaterEqual(pipeline.words_said(expected, heard, language="ur"),
                                pipeline.FOREIGN_WORDS_MIN)
        with tempfile.TemporaryDirectory() as temp:
            voice = pipeline.Voicer(Job(temp, "ar-ur"), Settings(), log=lambda *args: None)
            voice.sw.heard_as = Mock(return_value=heard)
            self.assertTrue(voice.right_language(b"diagnostic audio", "ur", expected))
            voice.sw.heard_as.return_value = "هذه كلمات عربية مختلفة تماما"
            self.assertFalse(voice.right_language(b"diagnostic audio", "ur", expected))

    def test_urdu_letter_forms_do_not_erase_distinct_letters(self):
        self.assertEqual(pipeline.words_said("نبی صلی اللہ", "نبي صلي الله", language="ur"), 1)
        # Bari yeh and aspirated heh remain distinct: these aren't spelling variants.
        self.assertLess(pipeline.words_said("پھول بھی تھے", "پہول بہی تہے", language="ur"),
                        pipeline.FOREIGN_WORDS_MIN)


class TrackAndCaptionTests(unittest.TestCase):
    def test_every_target_has_a_complete_verified_quran_translation(self):
        from dubber import quran
        for target in languages.LANGUAGES:
            with self.subTest(target=target):
                self.assertEqual(len(quran._verse_texts(target)), 6236)
                self.assertTrue(quran.verse_text((112, 1, 4), target))
        self.assertEqual(quran.verse_text((112, 1, 1), "unknown"), "")

    def test_language_switch_preserves_french_and_each_target_outputs(self):
        job = Job(".", "ar-fr")
        job.units[0]["en"] = "Texte français."
        job.data.update(outputs=["output/fr/dubbed_burned.mp4"], share={"title": "Français"})
        for target in ("es", "ur", "pt"):
            tracks.switch(job, f"ar-{target}")
            self.assertEqual(job.units[0]["en"], "")
            self.assertEqual(job.data["outputs"], [])
            job.units[0]["en"] = target
            job.data["outputs"] = [f"output/{target}/dubbed_burned.mp4"]
        tracks.switch(job, "ar-fr")
        self.assertEqual(job.units[0]["en"], "Texte français.")
        self.assertEqual(job.data["outputs"], ["output/fr/dubbed_burned.mp4"])
        self.assertEqual(job.data["share"]["title"], "Français")

    def test_new_track_clears_old_language_metadata(self):
        job = Job(".", "ar-fr")
        job.units[0].update(target_language="fr", source_language="ar")
        tracks.switch(job, "ar-ur")
        self.assertNotIn("target_language", job.units[0])

    def test_subtitles_are_written_to_language_folder_and_urdu_uses_naskh(self):
        with tempfile.TemporaryDirectory() as temp:
            settings = Settings()
            for code in ("es", "ur", "pt"):
                job = Job(temp, f"ar-{code}")
                text = "اللہ کا ذکر دل کو سکون دیتا ہے۔\nاللہ کو مت بھولو۔" if code == "ur" else "A faithful translation."
                target, source, ass = render.write_subs(job, settings, [(0, 2, text, "ذكر الله")], 480, 852)
                self.assertEqual(target.relative_to(job.dir).as_posix(), f"output/{code}/subs_{code}.srt")
                self.assertEqual(source.relative_to(job.dir).as_posix(), f"output/{code}/subs_ar.srt")
                self.assertIn(text, target.read_text(encoding="utf-8"))
                self.assertEqual(render.target_uses_ass(job), code == "ur")
                if code == "ur":
                    ass_text = ass.read_text(encoding="utf-8-sig")
                    self.assertIn("Noto Naskh Arabic", ass_text)        # clearer than Nastaliq at caption size (owner, 2026-11-02)
                    self.assertIn(r"۔\Nاللہ", ass_text)
            self.assertEqual(render.ISO3["pt"], "por")

    def test_run_voice_overrides_include_new_languages(self):
        for code in ("es", "ur", "pt"):
            self.assertIn(f"{code}_voice_engine", runs.RUN_FIELDS)

    def test_run_snapshot_records_language_subtitles_and_preserves_archived_naming(self):
        with tempfile.TemporaryDirectory() as temp:
            job = Job(temp, "en-ar")
            actual = job.path("output", "ar", "subs_ar.srt")
            actual.write_text("Arabic target", encoding="utf-8")
            job.data["outputs"] = ["output/ar/subs_ar.srt"]
            first, second = {"id": 1}, {"id": 2}
            job.data["runs"] = [first, second]
            runs.snapshot(job, first)
            self.assertEqual(first["subtitle_naming"], "language")
            job.data["outputs"] = first["outputs"]
            runs.snapshot(job, second)
            self.assertEqual(second["subtitle_naming"], "language")
            third = {"id": 3}
            job.data["runs"].append(third)
            legacy = job.path("output", "subs_en.srt")
            legacy.write_text("Legacy Arabic target", encoding="utf-8")
            job.data["outputs"] = ["output/subs_en.srt"]
            runs.snapshot(job, third)
            self.assertEqual(third["subtitle_naming"], "logical")

    def test_negation_checks_are_language_specific(self):
        for code, text in (("es", "No olvides a Allah."), ("ur", "اللہ کو مت بھولو۔"), ("pt", "Não esqueça Allah.")):
            unit = {"ar": "لا تنس الله", "en": text, "start": 0, "end": 8}
            self.assertFalse(any("NEGATION LOST" in w for w in checks.check_line(unit, [], target_language=code)))
            unit["en"] = "اللہ کو یاد کرو" if code == "ur" else "Allah"
            self.assertTrue(any("NEGATION LOST" in w for w in checks.check_line(unit, [], target_language=code)))


if __name__ == "__main__":
    unittest.main()
