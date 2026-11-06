"""Local background-track uploads shared by the studio's projects."""
import json
from pathlib import Path
import re
import shutil
import subprocess
import tempfile

AUDIO_EXTENSIONS = frozenset({".mp3", ".wav", ".m4a", ".ogg", ".flac"})
MAX_UPLOAD_BYTES = 100 * 1024 * 1024


def save_track(stream, filename, directory, max_bytes=MAX_UPLOAD_BYTES):
    """Validate an upload before adding it to the library; never replace another track."""
    filename = re.split(r"[/\\]", filename or "")[-1]
    suffix = Path(filename).suffix.lower()
    if suffix not in AUDIO_EXTENSIONS:
        raise ValueError("Choose an MP3, WAV, M4A, OGG or FLAC audio file.")
    stem = re.sub(r"[^\w -]+", "", Path(filename).stem, flags=re.UNICODE).strip()[:80] or "Track"
    # Windows device names stay reserved even with an audio extension.
    if stem.upper() in {"CON", "PRN", "AUX", "NUL", *(f"COM{i}" for i in range(1, 10)),
                        *(f"LPT{i}" for i in range(1, 10))}:
        stem = "Track " + stem
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".upload-", dir=directory) as temporary:
        pending = Path(temporary) / ("audio" + suffix)
        size = 0
        with pending.open("wb") as output:
            while chunk := stream.read(1024 * 1024):
                size += len(chunk)
                if size > max_bytes:
                    raise ValueError("This track is too large. Choose a file under 100 MB.")
                output.write(chunk)
        if not size:
            raise ValueError("This audio file is empty. Choose another track.")
        try:
            probe = subprocess.run(
                ["ffprobe", "-v", "error", "-protocol_whitelist", "file,pipe", "-select_streams", "a:0", "-show_entries", "stream=codec_type",
                 "-of", "json", str(pending)], capture_output=True, text=True, timeout=20)
            valid = probe.returncode == 0 and any(
                item.get("codec_type") == "audio" for item in json.loads(probe.stdout).get("streams", []))
        except FileNotFoundError as error:
            raise RuntimeError("Audio validation needs FFmpeg. Install FFmpeg and restart the app.") from error
        except (subprocess.TimeoutExpired, json.JSONDecodeError):
            valid = False
        if not valid:
            raise ValueError("This file could not be read as audio. Choose another track.")
        number = 1
        while True:
            destination = directory / f"{stem}{'' if number == 1 else f' ({number})'}{suffix}"
            try:
                output = destination.open("xb")
                break
            except FileExistsError:
                number += 1
        try:
            with output, pending.open("rb") as source:
                shutil.copyfileobj(source, output)
        except Exception:
            destination.unlink(missing_ok=True)
            raise
    return destination.name
