import asyncio
from pathlib import Path
import tempfile
import unittest

from dubber.media_response import PreviewFileResponse, open_preview
from dubber import render
from types import SimpleNamespace


class PreviewReplacementTests(unittest.TestCase):
    def test_new_render_can_be_written_with_an_exclusively_locked_old_video(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)

            def path(*parts):
                result = root.joinpath(*parts)
                result.parent.mkdir(parents=True, exist_ok=True)
                return result

            job = SimpleNamespace(path=path)
            old = path("output", "en", "dubbed_burned.mp4")
            old.write_bytes(b"previous video")
            # On Windows an ordinary reader does not permit deletion. Fresh
            # generations must work without relying on the reader sharing it.
            with old.open("rb") as reader:
                first = render.new_render_dir(job, "en")
                (first / "dubbed_burned.mp4").write_bytes(b"new video")
                second = render.new_render_dir(job, "en")
                self.assertNotEqual(first, second)
                self.assertEqual(reader.read(), b"previous video")
                self.assertEqual((first / "dubbed_burned.mp4").read_bytes(), b"new video")

    def test_an_open_preview_does_not_block_unlink_or_change_its_reader(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "dubbed.mp4"
            path.write_bytes(b"previous video")
            with open_preview(path) as reader:
                path.unlink()
                path.write_bytes(b"new video")
                self.assertEqual(reader.read(), b"previous video")
                self.assertEqual(path.read_bytes(), b"new video")

    def test_range_response_keeps_old_bytes_while_output_is_replaced(self):
        async def run(path):
            chunks = []
            replaced = False

            async def send(message):
                nonlocal replaced
                if message["type"] == "http.response.start":
                    self.assertEqual(message["status"], 206)
                if message["type"] == "http.response.body":
                    chunks.append(message.get("body", b""))
                    if not replaced:
                        path.unlink()
                        path.write_bytes(b"replacement")
                        replaced = True

            response = PreviewFileResponse(path)
            response.chunk_size = 2
            await response._handle_single_range(send, 2, 8, 10, False)
            self.assertEqual(b"".join(chunks), b"234567")
            self.assertEqual(path.read_bytes(), b"replacement")

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "dubbed.mp4"
            path.write_bytes(b"0123456789")
            asyncio.run(run(path))

    def test_cancelled_transfer_closes_its_file(self):
        async def run(path):
            async def send(message):
                if message["type"] == "http.response.body":
                    raise asyncio.CancelledError()

            response = PreviewFileResponse(path)
            with self.assertRaises(asyncio.CancelledError):
                await response._handle_simple(send, False, False)
            # On Windows this fails if cancellation stranded the file handle.
            with path.open("rb+") as output:
                output.write(b"new")
            path.unlink()

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "dubbed.mp4"
            path.write_bytes(b"0123456789")
            asyncio.run(run(path))


if __name__ == "__main__":
    unittest.main()
