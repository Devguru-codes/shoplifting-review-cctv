"""Watch cameras or a video file and review the events.
One camera: python -m theft.app --source rtsp://... --camera "Aisle 2"     Several: python -m theft.app --cameras cameras.json"""
import argparse, faulthandler, json, os, secrets, sys, threading, time
from pathlib import Path
from urllib.parse import urlsplit

import cv2
import numpy as np
from fastapi import Depends, FastAPI, Form, HTTPException, Request, Response
from fastapi.responses import FileResponse, HTMLResponse, RedirectResponse
from fastapi.security import HTTPBasic, HTTPBasicCredentials

from .page import VERDICTS, VIEWS, label, render, summary
from .pipeline import FPS, Events, Watcher, file_frames, live_frames, watch

WEB = Path(__file__).parent / "web"
ASSETS = {"style.css": "text/css", "app.js": "text/javascript", "archivo.woff2": "font/woff2", "icon.svg": "image/svg+xml"}


def load_cameras(path):
    """[{"name", "source", "threshold" (optional)}]. $NAMES in a source are filled from the environment, to keep passwords out of the file."""
    cams = json.load(open(path, encoding="utf-8"))
    for c in cams:
        if not c.get("name") or not c.get("source"): sys.exit(f"{path}: every camera needs a name and a source")
        if not 0 <= (c.setdefault("threshold", None) or 0) <= 1: sys.exit(f"{path}: a threshold must be between 0 and 1")
        c["source"] = os.path.expandvars(c["source"])
    if not cams or len({c["name"] for c in cams}) < len(cams): sys.exit(f"{path}: needs at least one camera, each with its own name")
    return cams


def describe(s):
    """A camera's state for the page: ("ok" | "idle" | "slow" | "fault", words)."""
    if "ended" in s: return "idle", "video finished"
    if "connected" not in s: return "idle", "starting"
    if not s["connected"]: return "fault", "not connected, trying again"
    if s["rate"] < 0.8 * FPS: return "slow", f"too slow ({s['rate']:.1f} of {FPS} frames a second), so it may miss things. Use fewer cameras on this computer"
    return "ok", "connected"


def strip(path, n=8, width=160):
    """n frames spread over the clip, side by side, as a JPEG."""
    cap, frames = cv2.VideoCapture(str(path)), []
    while (got := cap.read())[0]: frames.append(cv2.resize(got[1], (width, width * got[1].shape[0] // got[1].shape[1]), interpolation=cv2.INTER_AREA))
    cap.release()
    if not frames: raise HTTPException(404)
    return cv2.imencode(".jpg", np.hstack([frames[k] for k in np.linspace(0, len(frames) - 1, n).round().astype(int)]), [1, 80])[1].tobytes()


def make_app(events, password, status):
    basic = HTTPBasic()

    def login(c: HTTPBasicCredentials = Depends(basic)):
        if not secrets.compare_digest(c.password.encode(), password.encode()):
            raise HTTPException(401, "Wrong password", {"WWW-Authenticate": "Basic"})

    app = FastAPI(dependencies=[Depends(login)], docs_url=None, redoc_url=None, openapi_url=None)

    @app.middleware("http")
    async def protect(request, call_next):
        r = await call_next(request)
        r.headers.update({"Content-Security-Policy": "default-src 'self'; frame-ancestors 'none'; form-action 'self'; base-uri 'none'",
                          "X-Content-Type-Options": "nosniff", "Referrer-Policy": "same-origin"})
        return r

    def states(): return [(name, *describe(s)) for name, s in list(status.items())]

    def file(i):
        with events.db() as d: row = d.execute("select clip from events where id=?", (i,)).fetchone()
        return events.dir / row[0] if row and (events.dir / row[0]).exists() else None

    def counts(d): return dict(zip(("waiting", "reviewed", "newest"), d.execute("select count(*) - count(verdict), count(verdict), coalesce(max(id), 0) from events").fetchone()))

    @app.get("/", response_class=HTMLResponse)
    def page(show: str = "waiting", clip: int = 0, done: int = 0):
        if show not in VIEWS: raise HTTPException(404)
        cols = "select id,time,camera,score,verdict from events where "
        with events.db() as d:
            total = counts(d)
            rows = [] if show == "live" else d.execute(cols + f"verdict is {'not' if show == 'reviewed' else ''} null order by id desc limit 100").fetchall()
            chosen = d.execute(cols + "id=?", (clip,)).fetchone() or (rows[0] if rows else None)
            undo = d.execute("select id,verdict from events where id=? and verdict is not null", (done,)).fetchone()
        newest = total.pop("newest")
        return render(rows, total, show, chosen, undo, states(), bool(chosen and file(chosen[0])), newest)

    @app.get("/status")
    def live():
        with events.db() as d: total = counts(d)
        now = states()
        return dict(total, summary=summary(now), labels=[label(name, text) for name, _, text in now], kinds=[s for _, s, _ in now])

    @app.get("/web/{name}")
    def asset(name: str):
        if name not in ASSETS: raise HTTPException(404)
        return FileResponse(WEB / name, media_type=ASSETS[name], headers={"Cache-Control": "no-cache"})

    @app.get("/clip/{i}")
    def clip(i: int):
        if not (f := file(i)): raise HTTPException(404)
        return FileResponse(f, media_type="video/webm")

    @app.get("/strip/{i}")
    def frames(i: int):
        if not (f := file(i)): raise HTTPException(404)
        return Response(strip(f), media_type="image/jpeg", headers={"Cache-Control": "private, max-age=86400"})

    @app.get("/live/{k}")
    def picture(k: int):
        if not 0 <= k < len(status): raise HTTPException(404)
        s = list(status.values())[k]
        if "frame" not in s: return Response(status_code=204)
        jpeg, boxes = s["frame"]
        img = cv2.imdecode(jpeg, 1)
        for x0, y0, x1, y1 in boxes: cv2.rectangle(img, (int(x0), int(y0)), (int(x1), int(y1)), (255, 255, 255), 2)
        return Response(cv2.imencode(".jpg", img, [1, 80])[1].tobytes(), media_type="image/jpeg", headers={"Cache-Control": "no-store"})

    @app.post("/review/{i}")
    def review(i: int, request: Request, verdict: str = Form()):
        # Browsers resend Basic logins on their own, so refuse forms posted from other sites.
        if urlsplit(request.headers.get("origin", "")).netloc != request.headers.get("host"): raise HTTPException(403)
        if verdict not in VERDICTS and verdict != "undo": raise HTTPException(422)
        with events.db() as d:
            d.execute("update events set verdict=? where id=?", (None if verdict == "undo" else verdict, i))
            older = d.execute("select max(id) from events where verdict is null and id < ?", (i,)).fetchone()[0]
        return RedirectResponse(f"/?clip={i}" if verdict == "undo" else f"/?clip={older or 0}&done={i}", 303)

    return app


def main():
    faulthandler.enable()          # a crash inside a video or model library then says where it happened
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    g = a.add_mutually_exclusive_group(required=True)
    g.add_argument("--source", help="one video file or rtsp:// address"); g.add_argument("--cameras", help="JSON file listing several cameras")
    a.add_argument("--camera", default="Camera 1", help="name shown for --source")
    a.add_argument("--model", choices=["x3d_s", "x3d_xs"], default="x3d_s", help="x3d_s for a PC, x3d_xs for a Raspberry Pi 5 or more cameras")
    a.add_argument("--models", default="models"); a.add_argument("--events", default="events"); a.add_argument("--port", type=int, default=8000)
    a.add_argument("--host", default="127.0.0.1", help="keep the default unless the page sits behind HTTPS or inside a container")
    o = a.parse_args()
    password = os.environ.get("THEFT_PASSWORD", "")
    if len(password) < 8: sys.exit("Set THEFT_PASSWORD (8 or more characters) before starting; it protects the review page.")
    import uvicorn
    cams = load_cameras(o.cameras) if o.cameras else [dict(name=o.camera, source=o.source, threshold=None)]
    events, status, stop = Events(o.events), {c["name"]: {} for c in cams}, threading.Event()

    def run(cam, watcher):
        try:
            frames = live_frames(cam["source"], stop) if "://" in cam["source"] else file_frames(cam["source"])
            print(cam["name"], "finished.", watch(watcher, frames, events, cam["name"], status[cam["name"]]), "clips to review", flush=True)
            status[cam["name"]]["ended"] = True
        except BaseException:      # a silent dead watcher would look like a quiet shop
            import traceback; traceback.print_exc(); os._exit(1)

    for c in cams: threading.Thread(target=run, args=(c, Watcher(o.models, o.model, c["threshold"])), daemon=True).start()
    uvicorn.run(make_app(events, password, status), host=o.host, port=o.port, log_level="warning")
    stop.set()


if __name__ == "__main__": main()
