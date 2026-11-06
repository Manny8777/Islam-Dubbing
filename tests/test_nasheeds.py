"""Background uploads: real audio validation, filename safety and lossless storage."""
import io
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest
from unittest.mock import patch
import wave

from dubber import nasheeds, render


def audio_bytes():
    data = io.BytesIO()
    with wave.open(data, "wb") as audio:
        audio.setnchannels(1)
        audio.setsampwidth(2)
        audio.setframerate(8000)
        audio.writeframes(b"\0\0" * 800)
    return data.getvalue()


@unittest.skipUnless(shutil.which("ffprobe"), "FFprobe required for real audio validation")
class NasheedUploadTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.directory = Path(temporary.name) / "nasheeds"

    def upload(self, filename="My track.wav", data=None, **kwargs):
        return nasheeds.save_track(io.BytesIO(audio_bytes() if data is None else data), filename, self.directory, **kwargs)

    def test_real_audio_is_preserved_and_listed_for_preview_and_render(self):
        name = self.upload("نشيد هادئ.WAV")
        self.assertEqual(name, "نشيد هادئ.wav")
        self.assertEqual((self.directory / name).read_bytes(), audio_bytes())
        with patch.object(render, "NASHEEDS", self.directory):
            self.assertEqual(render.nasheed_beds(), [name])
        self.assertEqual(list(self.directory.iterdir()), [self.directory / name])

    def test_duplicate_names_never_replace_existing_audio(self):
        first, second = self.upload(), self.upload()
        self.assertEqual((first, second), ("My track.wav", "My track (2).wav"))
        self.assertEqual((self.directory / first).read_bytes(), audio_bytes())

    def test_path_components_and_reserved_names_are_safe_on_windows(self):
        self.assertEqual(self.upload(r"C:\fakepath\CON.wav"), "Track CON.wav")
        name = self.upload("../../outside.wav")
        self.assertEqual(name, "outside.wav")
        self.assertFalse(self.directory.parent.joinpath(name).exists())

    def test_empty_corrupt_unsupported_and_oversized_uploads_leave_no_tracks(self):
        for name, data, options in [("bad.wav", b"not audio", {}), ("empty.wav", b"", {}),
                                    ("file.exe", b"data", {}), ("big.wav", audio_bytes(), {"max_bytes": 20})]:
            with self.subTest(name=name), self.assertRaises(ValueError):
                self.upload(name, data, **options)
            self.assertFalse(self.directory.exists() and list(self.directory.iterdir()))

    def test_probe_failures_clean_up_the_pending_upload(self):
        for error in (FileNotFoundError(), subprocess.TimeoutExpired("ffprobe", 20)):
            with self.subTest(error=type(error).__name__), patch.object(nasheeds.subprocess, "run", side_effect=error):
                with self.assertRaises((RuntimeError, ValueError)):
                    self.upload()
            self.assertEqual(list(self.directory.iterdir()), [])

    def test_a_video_without_audio_is_rejected(self):
        probe = subprocess.CompletedProcess([], 0, stdout='{"streams": []}')
        with patch.object(nasheeds.subprocess, "run", return_value=probe), self.assertRaises(ValueError):
            self.upload()
        self.assertEqual(list(self.directory.iterdir()), [])

    def test_directories_with_audio_extensions_are_not_tracks(self):
        self.directory.mkdir()
        (self.directory / "folder.wav").mkdir()
        with patch.object(render, "NASHEEDS", self.directory):
            self.assertEqual(render.nasheed_beds(), [])
