"""Fingerprint every clip: metadata, SHA-256, 1 fps frame hashes, scene thumbnail, contact sheets."""
import hashlib, json, subprocess, time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np

W, H = 160, 120
OUT = Path("/kaggle/working")


def source_of(p):
    s = str(p).lower()
    if "ucf" in s:
        if "/shoplifting/" in s: return "ucf", "shoplifting"
        if "testing_normal" in s or "event_recognition" in s: return "ucf", "normal"
        return None
    folder = p.parent.name.lower()
    if "zenodo" in s or "mnnit" in s:
        return ("zenodo" if "zenodo" in s else "mnnit"), folder
    if "4-labels" in s:
        return "fourlabel", folder
    if "shop dataset" in s:
        return "omarelg", folder
    return None


def probe(path):
    p = Path(path)
    src, label = source_of(p)
    r = dict(path=path, source=src, label=label, bytes=p.stat().st_size)
    try:
        h = hashlib.sha256()
        with open(p, "rb") as f:
            while b := f.read(1 << 20): h.update(b)
        r["sha256"] = h.hexdigest()
        c = cv2.VideoCapture(path)
        r.update(fps=c.get(5), frames=int(c.get(7)), w=int(c.get(3)), h=int(c.get(4)))
        c.release()
        raw = subprocess.run(["ffmpeg", "-v", "error", "-threads", "1", "-i", path, "-vf", f"fps=1,scale={W}:{H}",
                              "-pix_fmt", "rgb24", "-f", "rawvideo", "-"], capture_output=True, timeout=900)
        f = np.frombuffer(raw.stdout, np.uint8)
        f = f[: len(f) // (W * H * 3) * W * H * 3].reshape(-1, H, W, 3)
        r["sampled"], r["err"] = len(f), raw.stderr.decode(errors="ignore")[:150]
        if not len(f): return r, None, None, None
        g = [cv2.resize(cv2.cvtColor(x, cv2.COLOR_RGB2GRAY), (17, 16), interpolation=cv2.INTER_AREA) for x in f]
        hashes = np.stack([np.packbits(x[:, 1:] > x[:, :-1]) for x in g])
        scene = cv2.resize(np.median(f[:: max(1, len(f) // 30)], 0).astype(np.uint8), (32, 24), interpolation=cv2.INTER_AREA)
        return r, hashes, scene, f[np.linspace(0, len(f) - 1, 5).astype(int)]
    except Exception as e:
        r["err"] = repr(e)[:150]
        return r, None, None, None


if __name__ == "__main__":
    t = time.time()
    files = sorted(str(p) for p in Path("/kaggle/input").rglob("*") if p.suffix.lower() in (".mp4", ".avi", ".mov") and source_of(p))
    print(len(files), "videos")
    rows, hashes, scenes, strips = [], {}, {}, {}
    with ProcessPoolExecutor(4) as ex:
        for i, (r, h, s, f) in enumerate(ex.map(probe, files, chunksize=4)):
            rows.append(r)
            if h is not None:
                hashes[str(i)], scenes[str(i)] = h, s
                strips.setdefault((r["source"], r["label"]), []).append((i, f))
            if i % 200 == 0: print(i, round(time.time() - t), "s", flush=True)
    json.dump(rows, open(OUT / "clips.json", "w"))
    np.savez_compressed(OUT / "hashes.npz", **hashes)
    np.savez_compressed(OUT / "scenes.npz", **scenes)
    for (src, lab), items in strips.items():
        pick = [items[j] for j in np.linspace(0, len(items) - 1, min(16, len(items))).astype(int)]
        sheet = []
        for i, f in pick:
            row = np.hstack(list(f)).copy()
            cv2.putText(row, str(i), (4, 16), 0, 0.5, (255, 255, 0), 1)
            sheet.append(row)
        cv2.imwrite(str(OUT / f"sheet_{src}_{lab.replace(' ', '_')}.jpg"), cv2.cvtColor(np.vstack(sheet), cv2.COLOR_RGB2BGR))
        print(src, lab, len(items))
    print("done", round(time.time() - t), "s")
