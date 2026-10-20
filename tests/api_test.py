"""End-to-end test of the web app's API with a real clip (needs the speech worker and translation server).

  python server.py                       (in one terminal)
  python tests/api_test.py clip.mp4      (a 20-40 s clip keeps it quick; the job is deleted at the end)
"""
import sys
import time

import requests

URL = "http://127.0.0.1:7860"


def wait(job_id, kind):
    t0 = time.time()
    last = None
    while True:
        t = requests.get(f"{URL}/api/jobs/{job_id}/task").json()
        cur = next((s["label"] for s in t.get("stages", []) if s["status"] == "running"), t["state"])
        if cur != last:
            print(f"  [{time.time() - t0:5.0f}s] {kind}: {cur}")
            last = cur
        if t["state"] in ("done", "error"):
            assert t["state"] == "done", t.get("error")
            assert all(s["status"] == "done" for s in t["stages"]), t["stages"]
            return t
        time.sleep(1)


def call(method, path, **kw):
    r = requests.request(method, URL + path, timeout=1800, **kw)
    assert r.ok, f"{method} {path}: {r.status_code} {r.text[:300]}"
    return r.json()


def main(video):
    with open(video, "rb") as f:
        job = call("POST", "/api/jobs", files={"file": (video.split("/")[-1], f, "video/mp4")})
    jid = job["id"]
    print("job", jid, "caption box:", call("GET", f"/api/jobs/{jid}")["caption_box"])
    try:
        wait(jid, "prepare")
        j = call("GET", f"/api/jobs/{jid}")
        assert j["units"] and all(u["en"] for u in j["units"]), "untranslated lines"
        print(f"  {len(j['units'])} lines, {j['crit']} serious, {j['warn']} minor")

        u = j["units"][0]
        j = call("PUT", f"/api/jobs/{jid}/lines", json=[{"id": u["id"], "en": u["en"] + " ", "speaker": "S2"}])
        assert j["units"][0]["speaker"] == "S2"
        n = len(j["units"])
        sp = next((x for x in j["units"] if x["splittable"]), None)
        if sp:
            j = call("POST", f"/api/jobs/{jid}/lines/split", json={"id": sp["id"]})
            assert len(j["units"]) == n + 1 and all(x["en"] for x in j["units"]), "split failed"
            j = call("POST", f"/api/jobs/{jid}/lines/merge", json={"id": sp["id"]})
            assert len(j["units"]) == n, "merge failed"
            print("  split + merge ok")
        j = call("POST", f"/api/jobs/{jid}/lines/retranslate", json={"ids": [1]})
        j = call("POST", f"/api/jobs/{jid}/lines/shorten", json={"ids": [1]})
        if j["units"][0].get("en_before_shorten"):
            j = call("POST", f"/api/jobs/{jid}/lines/undo-shorten", json={"ids": [1]})
        if any(x["suggest"] for x in j["units"]):
            j = call("POST", f"/api/jobs/{jid}/lines/accept", json={"ids": [x["id"] for x in j["units"] if x["suggest"]]})
        if j["units"][0]["en_alt"]:
            j = call("POST", f"/api/jobs/{jid}/lines/use-alt", json={"ids": [1]})
        print("  retranslate / shorten / accept / use-alt ok")
        p = call("POST", f"/api/jobs/{jid}/lines/preview", json={"id": 1})
        assert requests.get(URL + p["url"]).content[:4] == b"RIFF", "preview is not a wav"
        print("  voice preview ok")

        call("POST", f"/api/jobs/{jid}/dub")
        wait(jid, "dub")
        j = call("GET", f"/api/jobs/{jid}")
        vid = next(o for o in j["outputs"] if o["name"].endswith(".mp4"))
        r = requests.get(URL + vid["url"], headers={"Range": "bytes=0-99"})
        assert r.status_code in (200, 206) and len(r.content) >= 100, "video not served"
        print("  dub ok:", vid["url"])

        call("PATCH", f"/api/jobs/{jid}", json={"cover": False})
        call("POST", f"/api/jobs/{jid}/rerender")
        wait(jid, "rerender")
        print("  re-render ok")
    finally:
        if "--keep" not in sys.argv:
            call("DELETE", f"/api/jobs/{jid}")
            print("deleted", jid)


if __name__ == "__main__":
    main(sys.argv[1])
