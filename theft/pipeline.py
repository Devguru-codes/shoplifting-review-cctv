"""Video in, review events out: detect -> track -> classify each person's window -> alert rule -> saved clip."""
import json, os, sqlite3, threading, time, uuid
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np

from .core import FPS, FRAMES, STRIDE, crop, to_input, window_box

MIN_SEEN, MIN_HEIGHT = 10, 40    # same limits as kaggle/preprocess.py
CLIP_SECONDS = 10
COOLDOWN = 30                    # seconds before the same person can raise another event
KEEP_DAYS = 30
KEEP_EVENTS = 5000               # oldest go first, so a noisy camera cannot fill the disk


def shrink(f):
    s = 1280 / max(f.shape[:2])
    return cv2.resize(f, None, fx=s, fy=s, interpolation=cv2.INTER_AREA) if s < 1 else f


def file_frames(path):
    """Every analysis frame of a video file, picked by timestamp: (seconds, frame)."""
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened(): raise FileNotFoundError(f"cannot open video {path}")
    rate, n, due = cap.get(cv2.CAP_PROP_FPS) or 25, 0, 0.0
    while cap.grab():
        if n / rate >= due - 1e-6:
            ok, f = cap.retrieve()
            if ok: yield n / rate, shrink(f)
            due += 1 / FPS
        n += 1
    cap.release()


def live_frames(url, stop, retry=2.0):
    """Newest camera frame at up to FPS, reconnecting for ever. Yields (time, None) after a lost connection."""
    latest, lock = [None], threading.Lock()

    def reader():
        while not stop.is_set():
            cap = cv2.VideoCapture(url, cv2.CAP_FFMPEG, [cv2.CAP_PROP_OPEN_TIMEOUT_MSEC, 10000, cv2.CAP_PROP_READ_TIMEOUT_MSEC, 10000])
            while not stop.is_set():
                ok, f = cap.read()
                if not ok: break
                with lock: latest[0] = f
            cap.release()
            with lock: latest[0] = False
            stop.wait(retry)

    threading.Thread(target=reader, daemon=True).start()
    while not stop.is_set():
        t = time.time()
        with lock: f, latest[0] = latest[0], None
        if f is False: yield t, None
        elif f is not None: yield t, shrink(f)
        stop.wait(max(0.005, 1 / FPS - (time.time() - t)))


class AlertRule:
    """An event needs 2 of a person's last 3 windows over the threshold, then that person is quiet for COOLDOWN."""
    def __init__(self, threshold): self.th, self.hits, self.last = threshold, {}, {}
    def __call__(self, track, score, t):
        h = self.hits.setdefault(track, deque(maxlen=3)); h.append(score >= self.th)
        if sum(h) < 2 or t - self.last.get(track, -1e9) < COOLDOWN: return False
        self.last[track] = t
        return True


class Watcher:
    def __init__(self, models, name, threshold=None, threads=4):
        models = Path(models)
        (models / ".ultralytics").mkdir(exist_ok=True)
        # Keep the detector library offline: no usage reports, no surprise installs, no edits to the user's global settings.
        os.environ.update(YOLO_OFFLINE="true", YOLO_AUTOINSTALL="false", YOLO_CONFIG_DIR=str(models.resolve() / ".ultralytics"))
        import openvino as ov
        from ultralytics import YOLO
        self.name = name
        self.threshold = threshold if threshold is not None else json.loads((models / f"{name}.json").read_text())["threshold"]
        self.net = ov.Core().compile_model(models / f"{name}.onnx", "CPU", {"INFERENCE_NUM_THREADS": threads})
        self.yolo = YOLO(models / "yolo26n_openvino_model", task="detect")
        self.reset()

    def reset(self):
        """Forget everyone: used at the start of a stream and after a lost connection."""
        self.buf, self.seen, self.i, self.rule = deque(maxlen=FRAMES), deque(maxlen=FRAMES), 0, AlertRule(self.threshold)
        if self.yolo.predictor: self.yolo.predictor.trackers[0].reset()

    def step(self, f, t):
        """Feed one frame; returns [(track, score, alert, box)] whenever a window is complete, otherwise []."""
        r = self.yolo.track(f, persist=True, classes=[0], conf=0.25, imgsz=640, device="cpu", verbose=False)[0].boxes
        ids = r.id.int().tolist() if r.id is not None else []
        self.buf.append(f); self.seen.append({k: b for k, b in zip(ids, r.xyxy.tolist()) if b[3] - b[1] >= MIN_HEIGHT})
        start = self.i - FRAMES + 1; self.i += 1
        if start < 0 or start % STRIDE: return []
        h, w = f.shape[:2]; out = []
        for k in sorted({k for s in self.seen for k in s}):
            boxes = [s[k] for s in self.seen if k in s]
            if len(boxes) < MIN_SEEN: continue
            box = window_box(boxes, w, h)
            clip = np.stack([crop(x, box) for x in self.buf])[..., ::-1]
            score = float(1 / (1 + np.exp(-self.net(to_input(clip, self.name)[None])[0][0, 0])))
            out.append((k, score, self.rule(k, score, t), boxes[-1]))
        return out


class Events:
    """SQLite log plus one clip file per event."""
    def __init__(self, folder):
        self.dir = Path(folder); self.dir.mkdir(parents=True, exist_ok=True)
        with self.db() as d:
            d.execute("create table if not exists events(id integer primary key, time real, camera text, score real, clip text, verdict text)")

    def db(self): return sqlite3.connect(self.dir / "events.db", timeout=10)

    def add(self, camera, score, jpegs, box, now):
        name = f"{int(now * 1000)}-{uuid.uuid4().hex[:8]}.webm"
        frames = [cv2.imdecode(j, 1) for j in jpegs]
        h, w = frames[0].shape[:2]
        out = cv2.VideoWriter(str(self.dir / name), cv2.VideoWriter_fourcc(*"VP80"), FPS, (w, h))
        if not out.isOpened(): raise RuntimeError("OpenCV cannot write WebM clips on this machine")
        x0, y0, x1, y1 = map(int, box)
        cv2.rectangle(frames[-1], (x0, y0), (x1, y1), (0, 200, 255), 3)    # who to look at: shown on the last frame, held for 1 s
        for f in frames + [frames[-1]] * FPS: out.write(f)
        out.release()
        with self.db() as d:
            return d.execute("insert into events(time,camera,score,clip) values(?,?,?,?)", (now, camera, score, name)).lastrowid

    def purge(self, days=KEEP_DAYS, most=KEEP_EVENTS):
        """Delete clips and log rows that are too old, or beyond the newest `most`."""
        with self.db() as d:
            old = d.execute("select id, clip from events where time < ? or id not in (select id from events order by id desc limit ?)",
                            (time.time() - days * 86400, most)).fetchall()
            for i, clip in old:
                (self.dir / clip).unlink(missing_ok=True)
                d.execute("delete from events where id=?", (i,))
        return len(old)


def watch(watcher, frames, events, camera, status=None):
    """Run until the frames end. status, if given, is updated with the measured speed."""
    status = {} if status is None else status
    recent, busy, times, n, purged = deque(maxlen=CLIP_SECONDS * FPS), deque(maxlen=50), deque(maxlen=50), 0, 0
    saver, saving = ThreadPoolExecutor(1), deque()     # saving a clip takes seconds, and the camera must be watched meanwhile
    watcher.reset()
    for t, f in frames:
        while saving and saving[0].done(): saving.popleft().result()     # raises if a clip could not be saved
        if time.time() - purged > 3600: events.purge(); purged = time.time()
        if f is None:
            watcher.reset(); recent.clear(); times.clear(); status["connected"] = False
            continue
        t0 = time.perf_counter()
        recent.append(cv2.imencode(".jpg", f, [1, 85])[1])
        for _, score, alert, box in watcher.step(f, t):
            if alert: saving.append(saver.submit(events.add, camera, score, list(recent), box, time.time())); n += 1
        busy.append(time.perf_counter() - t0); times.append(t)
        rate = (len(times) - 1) / (times[-1] - times[0]) if len(times) > 9 and times[-1] > times[0] else FPS
        status.update(connected=True, ms=1000 * float(np.mean(busy)), rate=rate, events=n, frame=(recent[-1], list(watcher.seen[-1].values())))
    for job in saving: job.result()
    return n
