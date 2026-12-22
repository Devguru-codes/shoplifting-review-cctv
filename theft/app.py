"""Watch cameras or a video file and review the events.
One camera: python -m theft.app --source rtsp://... --camera "Aisle 2"     Several: python -m theft.app --cameras cameras.json"""
import argparse, html, json, os, secrets, sys, threading, time
from urllib.parse import urlsplit

from fastapi import Depends, FastAPI, Form, HTTPException, Request
from fastapi.responses import FileResponse, HTMLResponse, RedirectResponse
from fastapi.security import HTTPBasic, HTTPBasicCredentials

from .pipeline import FPS, Events, Watcher, file_frames, live_frames, watch

VERDICTS = {"correct": "Worth reviewing", "false": "False alarm"}
STYLE = """body{font:16px system-ui;max-width:60rem;margin:2rem auto;padding:0 1rem;color:#1c1c1c;background:#fff}
article{border-top:1px solid #ccc;padding:1rem 0}video{width:100%;max-width:40rem;background:#000}button{font:inherit;padding:.5rem 1rem;margin-right:.5rem}
@media(prefers-color-scheme:dark){body{color:#eee;background:#161616}}"""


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
    if "ended" in s: return "video finished"
    if "ms" not in s: return "NO VIDEO YET" if "connected" not in s else "NOT CONNECTED, retrying"
    if not s["connected"]: return "NOT CONNECTED, retrying"
    if s["rate"] < 0.8 * FPS: return f"TOO SLOW: {s['rate']:.1f} of {FPS} frames a second, scores are unreliable. Use fewer cameras on this computer"
    return "connected"


def make_app(events, password, status):
    basic = HTTPBasic()

    def login(c: HTTPBasicCredentials = Depends(basic)):
        if not secrets.compare_digest(c.password.encode(), password.encode()):
            raise HTTPException(401, "Wrong password", {"WWW-Authenticate": "Basic"})

    app = FastAPI(dependencies=[Depends(login)], docs_url=None, redoc_url=None, openapi_url=None)

    @app.get("/", response_class=HTMLResponse)
    def page():
        with events.db() as d:
            rows = d.execute("select id,time,camera,score,verdict from events order by verdict is not null, id desc limit 100").fetchall()
        cards = "".join(f"""<article><h2>{html.escape(cam)}, {time.strftime('%d %b %Y %H:%M:%S', time.localtime(t))}</h2>
<p>Score {score:.2f}. {VERDICTS.get(v, 'Not reviewed yet')}.</p><video controls preload="metadata" src="/clip/{i}"></video>
<form method="post" action="/review/{i}">{''.join(f'<button name="verdict" value="{k}">{x}</button>' for k, x in VERDICTS.items())}</form></article>"""
                        for i, t, cam, score, v in rows)
        live = "".join(f"<li>{html.escape(name)}: {describe(s)}</li>" for name, s in list(status.items()))
        return f"""<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width"><title>Clips to review</title><style>{STYLE}</style>
<h1>Clips to review</h1><ul>{live}</ul><p>The software is often wrong: a clip here is a reason to look, not evidence that anyone stole something.</p>{cards or '<p>Nothing to review.</p>'}</html>"""

    @app.get("/clip/{i}")
    def clip(i: int):
        with events.db() as d: row = d.execute("select clip from events where id=?", (i,)).fetchone()
        if not row or not (events.dir / row[0]).exists(): raise HTTPException(404)
        return FileResponse(events.dir / row[0], media_type="video/webm")

    @app.post("/review/{i}")
    def review(i: int, request: Request, verdict: str = Form()):
        # Browsers resend Basic logins on their own, so refuse forms posted from other sites.
        if urlsplit(request.headers.get("origin", "")).netloc != request.headers.get("host"): raise HTTPException(403)
        if verdict not in VERDICTS: raise HTTPException(422)
        with events.db() as d: d.execute("update events set verdict=? where id=?", (verdict, i))
        return RedirectResponse("/", 303)

    return app


def main():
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
