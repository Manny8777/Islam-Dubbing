"""Translate the same proofread Arabic lines with several models, through the app's own translation step.

usage: <app python> mt_bench.py <job id> <out dir> <model> [<model> ...]
Each model works on a fresh copy of the job's lines; results go to <out dir>/<job>__<model>.json
(id, ar, en, say, seconds). Nothing in the real job changes.
"""
import copy
import json
import pathlib
import sys
import time

APP = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(APP))
from dubber import pipeline  # noqa: E402
from dubber.backends import ChatLLM  # noqa: E402
from dubber.config import Settings, WORKSPACE  # noqa: E402


def main():
    job_id, out = sys.argv[1], pathlib.Path(sys.argv[2])
    out.mkdir(parents=True, exist_ok=True)
    src = json.loads((WORKSPACE / job_id / "job.json").read_text(encoding="utf-8"))
    for model in sys.argv[3:]:
        dest = out / f"{job_id}__{model}.json"
        if dest.exists():
            print(model, "exists", flush=True)
            continue
        import urllib.request
        while True:                       # never compete with the user's own runs for the GPU
            try:
                if b'"busy":true' not in urllib.request.urlopen("http://127.0.0.1:7860/api/health", timeout=5).read():
                    break
            except Exception:  # noqa: BLE001
                break
            time.sleep(20)
        work = APP / "bench" / "work" / "mt" / f"{job_id}__{model}"
        work.mkdir(parents=True, exist_ok=True)
        data = copy.deepcopy(src)
        for u in data["units"]:
            u["en"], u["say"] = "", ""
        (work / "job.json").write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
        job = pipeline.Job(work)
        s = Settings.load()
        s.llm_model, s.free_vram_between_stages = model, True
        t = time.time()
        try:
            pipeline.translate(job, s, log=lambda m: None)
            err = ""
        except Exception as e:  # noqa: BLE001
            err = str(e)[:300]
        rows = [{"id": u["id"], "ar": u["ar"], "en": u.get("en", ""), "say": u.get("say", "")} for u in job.units]
        dest.write_text(json.dumps({"model": model, "seconds": round(time.time() - t, 1), "error": err, "lines": rows},
                                   ensure_ascii=False, indent=1), encoding="utf-8")
        print(model, f"{time.time() - t:.0f}s", ("ERROR " + err) if err else f"{sum(1 for r in rows if r['en'])}/{len(rows)} lines", flush=True)
        try:
            ChatLLM.for_settings(s).unload()
        except Exception:  # noqa: BLE001
            pass


if __name__ == "__main__":
    main()
