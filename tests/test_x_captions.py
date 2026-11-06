"""X files its own speech-to-text captions next to creator ones; yt-dlp calls both "subtitles"."""
import pathlib
import tempfile
import unittest
from unittest.mock import patch

from dubber import pipeline

AUTO = ('#EXT-X-MEDIA:TYPE=SUBTITLES,GROUP-ID="subs",NAME="ar (auto-generated)",DEFAULT=NO,URI="/s0/a.m3u8",LANGUAGE="ar",'
        'AUTOSELECT=YES,CHARACTERISTICS="twitter.show-text-when-muted,twitter.auto-generated"')
CREATOR = '#EXT-X-MEDIA:TYPE=SUBTITLES,GROUP-ID="subs",NAME="ar",DEFAULT=NO,URI="/s1/b.m3u8",LANGUAGE="ar",AUTOSELECT=YES'
AUDIO = '#EXT-X-MEDIA:NAME="Audio",TYPE=AUDIO,GROUP-ID="audio-32000",AUTOSELECT=YES,URI="/a.m3u8"'


class XCaptions(unittest.TestCase):
    def test_x_marks_its_own_captions_as_auto_generated(self):
        self.assertEqual(pipeline.x_caption_kinds("\n".join(["#EXTM3U", AUTO, AUDIO])), {"ar": "auto"})

    def test_an_uploaded_track_is_the_creators_even_beside_xs_own(self):
        self.assertEqual(pipeline.x_caption_kinds("\n".join([AUTO, CREATOR])), {"ar": "creator"})
        self.assertEqual(pipeline.x_caption_kinds("\n".join([CREATOR, AUTO])), {"ar": "creator"})

    def test_only_x_links_are_checked(self):
        self.assertTrue(pipeline.X_HOSTS.match("https://x.com/Cairroo/status/1/video/1"))
        self.assertTrue(pipeline.X_HOSTS.match("https://mobile.twitter.com/a/status/1"))
        self.assertFalse(pipeline.X_HOSTS.match("https://www.youtube.com/watch?v=x"))

    def test_fetch_captions_refiles_xs_automatic_track(self):
        with tempfile.TemporaryDirectory() as directory:
            root = pathlib.Path(directory)
            (root / "work").mkdir()

            class FakeJob:
                dir = root
                data = {"source_url": "https://x.com/a/status/1/video/1"}
                def path(self, *parts): return root.joinpath(*parts)
                def save(self): pass

            def fake_run(cmd, **kwargs):
                if "--write-subs" in cmd:
                    (root / "work" / "cap_creator.ar.vtt").write_text("WEBVTT\n")
            job = FakeJob()
            with patch.object(pipeline.subprocess, "run", fake_run), patch.object(pipeline, "_ytdlp", lambda: ["yt-dlp"]), \
                    patch.object(pipeline, "direction", lambda job: "ar-en"), \
                    patch.object(pipeline, "x_caption_kinds_for", lambda url: {"ar": "auto"}):
                found = pipeline.fetch_captions(job, log=lambda *a: None)
            self.assertEqual(found, {"file": "work/cap_auto.ar.vtt", "kind": "auto"})
            self.assertEqual(job.data["caption_tracks"], {"creator": None, "auto": "work/cap_auto.ar.vtt"})
            self.assertTrue((root / "work" / "cap_auto.ar.vtt").exists())
            self.assertFalse((root / "work" / "cap_creator.ar.vtt").exists())


if __name__ == "__main__":
    unittest.main()
