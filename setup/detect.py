"""Look at this PC (GPU, video memory, RAM, disk, driver, tools) and recommend a setup profile.

    python setup/detect.py          # readable summary
    python setup/detect.py --json   # for an AI agent or setup/install.py

Standard library only: it runs before anything else is installed.
"""
import ctypes
import json
import os
import pathlib
import platform
import shutil
import subprocess
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "setup"))
from profiles import PROFILES  # noqa: E402

MIN_DRIVER = 570          # NVIDIA driver for CUDA 12.8 (the PyTorch builds the engines use)


def gpu():
    exe = shutil.which("nvidia-smi")
    if not exe:
        return None
    try:
        out = subprocess.check_output([exe, "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader,nounits"],
                                      text=True, timeout=15).strip().splitlines()
    except Exception:  # noqa: BLE001
        return None
    best = None
    for line in out:              # several cards: the one with the most memory does the work
        name, total, driver = [x.strip() for x in line.split(",")]
        g = {"name": name, "vram_gb": round(int(float(total)) / 1024, 1), "driver": driver,
             "driver_ok": int(driver.split(".")[0]) >= MIN_DRIVER}
        if not best or g["vram_gb"] > best["vram_gb"]:
            best = g
    return best


def ram_gb():
    if os.name == "nt":
        class MEMORYSTATUSEX(ctypes.Structure):
            _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                        ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                        ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                        ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                        ("sullAvailExtendedVirtual", ctypes.c_ulonglong)]
        m = MEMORYSTATUSEX()
        m.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
        ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m))
        return round(m.ullTotalPhys / 2**30, 1)
    try:
        return round(os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 2**30, 1)
    except (ValueError, OSError, AttributeError):
        return None


def recommend(g, ram, disk_free):
    """The profile for this PC, and why (see setup/profiles.py)."""
    why = []
    local_ok = bool(g) and g["driver_ok"]
    if g and not g["driver_ok"]:
        why.append(f"NVIDIA driver {g['driver']} is older than {MIN_DRIVER}: update it to run models locally")
    if local_ok and disk_free is not None and disk_free < PROFILES["local8"]["disk_gb"]:
        why.append(f"only {disk_free:.0f} GB free on this drive; local models need about {PROFILES['local8']['disk_gb']} GB")
        local_ok = False
    if local_ok and g["vram_gb"] >= 15 and (ram or 0) >= 24:
        return "local16", why + [f"{g['name']} has {g['vram_gb']} GB: the translator runs fully on the card"]
    if local_ok and g["vram_gb"] >= 7.5 and (ram or 0) >= 30:
        return "local8", why + [f"{g['vram_gb']} GB card + {ram} GB RAM: the translator keeps part of itself in RAM"]
    if local_ok and g["vram_gb"] >= 7.5:
        return "hybrid", why + [f"{ram} GB RAM is too little for the local translator (needs 32 GB with an 8 GB card): "
                                "transcription and voices run here, proofreading and translation use an API"]
    if g and g["driver_ok"]:
        why.append(f"{g['vram_gb']} GB of video memory is too little for the local voice model (needs 8 GB)")
    elif not g:
        why.append("no NVIDIA graphics card found")
    return "cloud", why + ["text and voices use online APIs; the light steps (speaker detection, pauses) run here"]


def detect():
    g = gpu()
    ram = ram_gb()
    disk_free = round(shutil.disk_usage(ROOT).free / 2**30, 1)
    ff = shutil.which("ffmpeg")
    profile, why = recommend(g, ram, disk_free)
    return {"os": f"{platform.system()} {platform.release()}", "windows": os.name == "nt",
            "cpu": platform.processor() or platform.machine(), "ram_gb": ram, "gpu": g,
            "disk_free_gb": disk_free, "project_dir": str(ROOT), "ffmpeg": bool(ff),
            "uv": bool(shutil.which("uv")), "git": bool(shutil.which("git")),
            "recommended_profile": profile, "reasons": why, "profiles": {k: v["summary"] for k, v in PROFILES.items()}}


def main():
    d = detect()
    if "--json" in sys.argv:
        print(json.dumps(d, indent=1))
        return
    g = d["gpu"]
    print(f"System   : {d['os']}, {d['ram_gb']} GB RAM, {d['disk_free_gb']} GB free on {pathlib.Path(d['project_dir']).anchor}")
    print(f"GPU      : {g['name'] + ', ' + str(g['vram_gb']) + ' GB, driver ' + g['driver'] if g else 'no NVIDIA GPU'}")
    print(f"Tools    : ffmpeg {'yes' if d['ffmpeg'] else 'no'} · uv {'yes' if d['uv'] else 'no'}")
    print(f"\nRecommended profile: {d['recommended_profile']}  ({PROFILES[d['recommended_profile']]['summary']})")
    for r in d["reasons"]:
        print(f"  - {r}")


if __name__ == "__main__":
    main()
