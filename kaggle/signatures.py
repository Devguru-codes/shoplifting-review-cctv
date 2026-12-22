"""Dense low-resolution frames for overlap checks, plus the burned-in clock of the store clips."""
import json, subprocess, time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np

OUT = Path("/kaggle/working")


def sig(j):
    fps = 2 if j["source"] == "ucf" else 4
    raw = subprocess.run(["ffmpeg", "-v", "error", "-threads", "1", "-i", j["path"], "-vf", f"fps={fps},scale=32:32:flags=area",
                          "-pix_fmt", "gray", "-f", "rawvideo", "-"], capture_output=True).stdout
    clock = None
    if j["source"] == "store":
        c = cv2.VideoCapture(j["path"]); ok, a = c.read(); b = a
        while True:
            more, f = c.read()
            if not more: break
            b = f
        if ok: clock = np.vstack([a[:60], b[:60]])      # first and last frame, top strip
    return j["id"], np.frombuffer(raw, np.uint8).reshape(-1, 32, 32), clock


if __name__ == "__main__":
    t = time.time()
    jobs = json.load(open(next(Path("/kaggle/input").rglob("manifest.json"))))
    sigs, clocks = {}, {}
    with ProcessPoolExecutor(4) as ex:
        for i, s, c in ex.map(sig, jobs, chunksize=4):
            sigs[str(i)] = s
            if c is not None: clocks[str(i)] = c
    np.savez_compressed(OUT / "sigs.npz", **sigs)
    np.savez_compressed(OUT / "clocks.npz", **clocks)
    print("done", len(sigs), len(clocks), round(time.time() - t), "s")
