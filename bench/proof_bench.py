"""Proofread the same transcript with several models, through the app's own proofread step.

usage: <app python> proof_bench.py <job id> <out dir> <model> [<model> ...]
Each model starts from a fresh copy of the job's transcript pieces (grouping, corrections and tashkeel per the app's
settings); results go to <out dir>/<job>__<model>.json (id, speaker, ar_in, ar). Nothing in the real job changes.
"""
import copy
import json
import pathlib
import sys
import time
import urllib.request

APP = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(APP))
from dubber import pipeline  # noqa: E402
from dubber.backends import ChatLLM  # noqa: E402
from dubber.config import Settings, WORKSPACE  # noqa: E402


def wait_idle():
    while True:                       # never compete with the user's own runs for the GPU
        try:
            if b'"busy":true' not in urllib.request.urlopen("http://127.0.0.1:7860/api/health", timeout=5).read():
                return
        except Exception:  # noqa: BLE001
            return
        time.sleep(20)


def main():
    job_id, out = sys.argv[1], pathlib.Path(sys.argv[2])
    out.mkdir(parents=True, exist_ok=True)
    src_dir = WORKSPACE / job_id
    src = json.loads((src_dir / "job.json").read_text(encoding="utf-8"))
    for model in sys.argv[3:]:
        dest = out / f"{job_id}__{model}.json"
        if dest.exists():
            print(model, "exists", flush=True)
            continue
        wait_idle()
        work = APP / "bench" / "work" / "proof" / f"{job_id}__{model}"
        (work / "work").mkdir(parents=True, exist_ok=True)
        for f in (src_dir / "work").glob("*"):             # the video's own captions, if the step settles against them
            if f.is_file() and (f.suffix in (".vtt", ".srt") or "caption" in f.name):
                (work / "work" / f.name).write_bytes(f.read_bytes())
        data = copy.deepcopy(src)
        data.pop("blocks_edited", None)
        for u in data["units"]:
            u["ar"] = u["ar_asr"]
            u.pop("ar_proofed", None)
        (work / "job.json").write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
        job = pipeline.Job(work)
        s = Settings.load()
        s.proof_model, s.free_vram_between_stages = model, True
        t = time.time()
        try:
            pipeline.proofread(job, s, log=lambda m: None)
            err = ""
        except Exception as e:  # noqa: BLE001
            err = str(e)[:300]
        rows = [{"id": u["id"], "speaker": u.get("speaker"), "ar_in": u.get("ar_in", ""), "ar": u.get("ar", ""),
                 "note": u.get("proof_note", "")} for u in job.units]
        dest.write_text(json.dumps({"model": model, "seconds": round(time.time() - t, 1), "error": err, "lines": rows},
                                   ensure_ascii=False, indent=1), encoding="utf-8")
        print(model, f"{time.time() - t:.0f}s", ("ERROR " + err) if err else f"{len(rows)} lines", flush=True)
        try:
            ChatLLM.for_settings(s).unload()
        except Exception:  # noqa: BLE001
            pass


if __name__ == "__main__":
    main()
