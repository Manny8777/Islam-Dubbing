"""A selected-language batch must inherit exactly one project preset. No inference."""
import copy
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from dubber import languages, pipeline, runs, tracks
from dubber.config import Settings


class Job:
    def __init__(self, directory=".", direction="ar-en"):
        self.dir = Path(directory)
        self.data = {"direction": direction, "units": [{"id": 1, "speaker": "S1", "ar": "ذكر الله", "en": ""}],
                     "outputs": []}
    @property
    def units(self):
        return self.data["units"]
    def save(self):
        pass


class SharedPresetTests(unittest.TestCase):
    def test_every_target_preserves_all_selected_voice_and_general_controls(self):
        preset = Settings()
        preset.voices = {"S1": {"engine": "higgs", "voice": "clone", "speed": .91, "emotion": .83,
                                 "accent": .14, "follow_line": False, "custom_reference": "my-reference"}}
        preset.keep_dhikr = False
        preset.video_flex = False
        preset.max_speedup = 1.13
        preset.caption_scale = .87
        shared = runs.project_config_of(preset)
        for target in ("en", "fr", "es", "ur", "pt"):
            with self.subTest(target=target):
                routed = pipeline.for_direction(Job(direction=f"ar-{target}"), preset)
                self.assertEqual(runs.project_config_of(routed), shared)
                self.assertEqual(routed.voices["S1"]["lang"], target)
        self.assertNotIn("lang", preset.voices["S1"])

    def test_shared_engine_intersection_and_rejection_happen_without_switching_engines(self):
        self.assertEqual(languages.shared_voice_engines(["ar-en", "ar-fr", "ar-pt"]), ["higgs", "boson", "chatterbox", "omnivoice"])
        self.assertEqual(languages.shared_voice_engines(["ar-en", "ar-ur"]), ["higgs", "boson", "omnivoice"])
        voices = {"S1": {"engine": "higgs"}, "S2": {"engine": "chatterbox"}}
        before = copy.deepcopy(voices)
        with self.assertRaisesRegex(ValueError, "S2: Urdu.*higgs"):
            languages.validate_shared_voices(voices, ["ar-en", "ar-fr", "ar-ur"])
        self.assertEqual(voices, before)
        with self.assertRaisesRegex(ValueError, "Choose at least one dub language"):
            languages.shared_voice_engines([])

    def test_legacy_language_engine_fields_cannot_override_shared_choices(self):
        preset = Settings()
        preset.fr_voice_engine = "chatterbox"
        preset.ur_voice_engine = "chatterbox"
        for target in ("fr", "ur"):
            routed = pipeline.for_direction(Job(direction=f"ar-{target}"), preset)
            self.assertEqual(routed.voices["S1"]["engine"], "higgs")
        preset.voices["S1"]["engine"] = "indextts"
        with self.assertRaisesRegex(ValueError, "French cannot use indextts"):
            pipeline.for_direction(Job(direction="ar-fr"), preset)

    def test_project_preset_merges_partial_edits_and_does_not_use_open_run(self):
        job = Job(direction="ar-fr")
        job.data.update(panel_config={"keep_dhikr": False, "caption_scale": .8}, active_run=1,
                        runs=[{"id": 1, "config": {"keep_dhikr": True, "caption_scale": 1.7}}])
        defaults = Settings()
        with patch.object(runs.Settings, "load", return_value=defaults):
            settings = runs.project_settings(job, {"caption_scale": .9})
        self.assertFalse(settings.keep_dhikr)
        self.assertEqual(settings.caption_scale, .9)
        self.assertEqual(job.data["panel_config"]["caption_scale"], .8)

    def test_shared_snapshot_persists_across_track_switches_and_excludes_routing(self):
        job = Job()
        job.data["panel_config"] = {"keep_dhikr": False, "voices": {
            "S1": {"engine": "higgs", "voice": "clone", "lang": "fr", "speed": .95}}}
        with patch.object(runs.Settings, "load", return_value=Settings()):
            config = runs.set_project_config(job, directions=["ar-en", "ar-fr", "ar-ur"])
        self.assertNotIn("lang", config["voices"]["S1"])
        self.assertNotIn("fr_voice_engine", config)
        self.assertIn("video_flex", config)
        tracks.switch(job, "ar-fr")
        tracks.switch(job, "ar-ur")
        self.assertEqual(job.data["panel_config"], config)
        config["voices"]["S1"]["speed"] = 2
        self.assertEqual(job.data["panel_config"]["voices"]["S1"]["speed"], .95)

    def test_invalid_preset_is_not_saved(self):
        job = Job()
        original = {"keep_dhikr": False}
        job.data["panel_config"] = copy.deepcopy(original)
        with patch.object(runs.Settings, "load", return_value=Settings()):
            with self.assertRaisesRegex(ValueError, "Urdu"):
                runs.set_project_config(job, {"voices": {"S1": {"engine": "chatterbox", "voice": "clone"}}},
                                        directions=["ar-ur"])
        self.assertEqual(job.data["panel_config"], original)

    def test_history_copies_shared_config_instead_of_referencing_mutable_panel(self):
        job = Job()
        config = runs.project_config_of(Settings())
        first = runs.new_run(job, "full", config)
        tracks.switch(job, "ar-fr")
        second = runs.new_run(job, "full", config)
        self.assertEqual(first["config"], second["config"])
        config["voices"]["S1"]["speed"] = 1.8
        self.assertEqual(first["config"]["voices"]["S1"]["speed"], 1.0)
        self.assertEqual(second["config"]["voices"]["S1"]["speed"], 1.0)

    def test_english_source_changes_only_source_specific_analysis(self):
        preset = Settings()
        preset.voices["S1"].update(speed=.93, follow_line=False)
        routed = pipeline.for_direction(Job(direction="en-ar"), preset)
        self.assertEqual(routed.voices["S1"], {**preset.voices["S1"], "lang": "ar"})
        self.assertEqual(routed.source_language, "en")
        self.assertFalse(routed.tashkeel)
        self.assertEqual(routed.whisper_model, "large-v3")
        self.assertEqual(routed.caption_scale, preset.caption_scale)
        self.assertTrue(preset.tashkeel)

    def test_render_or_text_only_routing_does_not_require_a_supported_voice_engine(self):
        preset = Settings()
        preset.voices = {"S1": {"engine": "chatterbox", "voice": "clone", "speed": .94}}
        job = Job(direction="ar-ur")
        routed = pipeline.for_direction(job, preset, validate_voices=False)
        self.assertEqual(routed.voices["S1"], {**preset.voices["S1"], "lang": "ur"})
        self.assertEqual(routed.caption_scale, preset.caption_scale)
        self.assertNotIn("lang", preset.voices["S1"])
        with self.assertRaisesRegex(ValueError, "Urdu"):
            pipeline.for_direction(job, preset)
        voice = pipeline.Voicer.__new__(pipeline.Voicer)
        voice.job, voice.s = job, routed
        with self.assertRaisesRegex(ValueError, "Urdu"):
            voice.voice_of(job.units[0])


if __name__ == "__main__":
    unittest.main()
