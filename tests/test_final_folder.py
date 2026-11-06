"""Captions always sit in the middle of the frame, and every language's finished files go side by side in one folder
of the job, named by language: eng.mp4, eng.mp3, eng.srt, ara.srt, urd.mp4…"""
import pathlib
import tempfile
import types
import unittest

from dubber import render


def job_at(d, **data):
    root = pathlib.Path(d)

    def path(*p):
        f = root.joinpath(*p)
        f.parent.mkdir(parents=True, exist_ok=True)
        return f
    return types.SimpleNamespace(dir=root, data=data, path=path)


class CentredCaptionTests(unittest.TestCase):
    def test_a_box_moved_to_one_side_is_put_back_in_the_middle(self):
        with tempfile.TemporaryDirectory() as d:
            job = job_at(d, caption_box=[0, 900, 600, 120])
            self.assertEqual(render.caption_area(job, None, 1080, 1920), (240, 900, 600, 120))

    def test_a_box_wider_than_the_video_fills_it(self):
        with tempfile.TemporaryDirectory() as d:
            job = job_at(d, caption_box=[50, 900, 1500, 120])
            self.assertEqual(render.caption_area(job, None, 1080, 1920), (0, 900, 1080, 120))


class FinalFolderTests(unittest.TestCase):
    def test_files_are_named_by_language_in_one_folder(self):
        with tempfile.TemporaryDirectory() as d:
            job = job_at(d)
            files = {}
            for rel in ["output/en/dubbed_burned.mp4", "output/en/dub.mp3", "output/en/subs_en.srt", "output/en/subs_ar.srt"]:
                files[rel] = job.path(*rel.split("/"))
                files[rel].write_bytes(rel.encode())
            render.export_final(job, "ar", "en", *(files[r] for r in ["output/en/dubbed_burned.mp4", "output/en/subs_en.srt",
                                                                      "output/en/subs_ar.srt", "output/en/dub.mp3"]))
            names = [p.name for p in render.final_files(job)]
            self.assertEqual(names, ["ara.srt", "eng.mp3", "eng.mp4", "eng.srt"])
            self.assertEqual((job.dir / "final" / "eng.mp4").read_bytes(), b"output/en/dubbed_burned.mp4")

    def test_a_new_render_replaces_the_old_files(self):
        with tempfile.TemporaryDirectory() as d:
            job = job_at(d)
            v = job.path("output", "ur", "dubbed.mp4")
            for content in (b"first", b"second"):
                v.unlink(missing_ok=True)          # render writes a new file, never the old one in place
                v.write_bytes(content)
                render.export_final(job, "ar", "ur", v, None, None)
            self.assertEqual((job.dir / "final" / "urd.mp4").read_bytes(), b"second")


if __name__ == "__main__":
    unittest.main()
