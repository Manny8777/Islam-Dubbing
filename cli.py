"""Command-line use without the UI.

  python cli.py prepare video.mp4        transcribe + translate, then edit workspace/<job>/job.json (or use the app)
  python cli.py dub <job-folder-name>    voice, subtitle and render an approved job
"""
import sys

from dubber import pipeline
from dubber.config import WORKSPACE, Settings
from dubber.pipeline import Job


def main():
    if len(sys.argv) < 3 or sys.argv[1] not in ("prepare", "dub"):
        sys.exit(__doc__)
    s = Settings.load()
    if sys.argv[1] == "prepare":
        job = Job.create(sys.argv[2])
        pipeline.prepare(job, s)
        for u in job.units:
            print(f"[{u['id']}] {u['start']:.1f}-{u['end']:.1f}\n  AR: {u['ar']}\n  EN: {u['en']}"
                  + "".join(f"\n  !! {w}" for w in u["warnings"]))
        print(f"\nJob: {job.dir.name}. Review it, then: python cli.py dub {job.dir.name}")
    else:
        job = Job(WORKSPACE / sys.argv[2])
        for p in pipeline.dub(job, s):
            print(p)


if __name__ == "__main__":
    main()
