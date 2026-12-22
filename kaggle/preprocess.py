"""Detect and track people at FPS, then store square crop windows (and one full-frame window) as JPEG strips."""
import json, os, subprocess, time
import multiprocessing as mp
from pathlib import Path

subprocess.run("pip install -q ultralytics lap", shell=True, check=True)
import cv2
import numpy as np
from core import FPS, FRAMES, STRIDE, crop, window_box

OUT = Path("/kaggle/working")
MIN_SEEN = 10      # a person must be detected in this many of the window's frames
MIN_HEIGHT = 40    # pixels; smaller people carry no usable hand detail


def read(path, w, h):
    s = min(1, 1280 / max(w, h))
    w, h = int(w * s) // 2 * 2, int(h * s) // 2 * 2
    p = subprocess.Popen(["ffmpeg", "-v", "error", "-threads", "1", "-i", path, "-vf", f"fps={FPS},scale={w}:{h}",
                          "-pix_fmt", "bgr24", "-f", "rawvideo", "-"], stdout=subprocess.PIPE)
    while len(b := p.stdout.read(w * h * 3)) == w * h * 3:
        yield np.frombuffer(b, np.uint8).reshape(h, w, 3)
    p.wait()


def work(rank, jobs, n_gpu):
    from ultralytics import YOLO
    model = YOLO("yolo26n.pt")
    index, stats, off, t0 = [], [], 0, time.time()
    with open(OUT / f"crops_{rank}.bin", "wb") as out:
        def save(clip, start, tid, buf, box):
            nonlocal off
            strip = np.vstack([crop(f, box) for f in buf])
            b = cv2.imencode(".jpg", strip, [1, 90])[1].tobytes()
            out.write(b)
            index.append((clip, start, tid, rank, off, len(b)))
            off += len(b)

        for n, j in enumerate(jobs):
            if model.predictor: model.predictor.trackers[0].reset()
            buf, seen, n_frames, person_frames = [], [], 0, 0
            for i, f in enumerate(read(j["path"], j["w"], j["h"])):
                r = model.track(f, persist=True, classes=[0], conf=0.25, imgsz=640, device=rank % n_gpu, verbose=False)[0].boxes
                ids = r.id.int().tolist() if r.id is not None else []
                people = {t: b for t, b in zip(ids, r.xyxy.tolist()) if b[3] - b[1] >= MIN_HEIGHT}
                buf, seen = (buf + [f])[-FRAMES:], (seen + [people])[-FRAMES:]
                n_frames += 1; person_frames += bool(len(r))
                start = i - FRAMES + 1
                if start < 0 or start % STRIDE: continue
                h, w = f.shape[:2]
                save(j["id"], start, -1, buf, ((w - max(w, h)) / 2, (h - max(w, h)) / 2, max(w, h)))
                for t in {t for s in seen for t in s}:
                    boxes = [s[t] for s in seen if t in s]
                    if len(boxes) >= MIN_SEEN: save(j["id"], start, t, buf, window_box(boxes, w, h))
            stats.append((j["id"], n_frames, person_frames))
            if n % 50 == 0: print(rank, n, len(jobs), len(index), round(time.time() - t0), "s", flush=True)
    json.dump(dict(index=index, stats=stats), open(OUT / f"index_{rank}.json", "w"))


if __name__ == "__main__":
    import torch
    jobs = json.load(open(next(Path("/kaggle/input").rglob("manifest.json"))))
    if os.environ.get("LIMIT"): jobs = jobs[:: max(1, len(jobs) // int(os.environ["LIMIT"]))]
    from ultralytics import YOLO
    YOLO("yolo26n.pt")  # download once, before the workers start
    n, g = 4, torch.cuda.device_count()
    jobs.sort(key=lambda j: -j["frames"])
    ps = [mp.get_context("spawn").Process(target=work, args=(k, jobs[k::n], g)) for k in range(n)]
    [p.start() for p in ps]; [p.join() for p in ps]
    assert all(p.exitcode == 0 for p in ps), [p.exitcode for p in ps]
    parts = [json.load(open(OUT / f"index_{k}.json")) for k in range(n)]
    st = [s for p in parts for s in p["stats"]]
    print("windows", sum(len(p["index"]) for p in parts), "clips", len(st), "clips with a person in >30% of frames",
          sum(s[2] > 0.3 * s[1] for s in st), "GB", sum((OUT / f"crops_{k}.bin").stat().st_size for k in range(n)) / 1e9)
