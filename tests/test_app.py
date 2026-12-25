"""Alert rule, event log and review page. Needs no model files."""
import json
import threading
import time

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

from theft.app import describe, load_cameras, make_app
from theft.pipeline import AlertRule, Events, file_frames, watch


def test_alert_needs_two_of_three_and_cools_down():
    r = AlertRule(.5)
    assert [r(1, s, t) for t, s in enumerate([.9, .1, .1, .9, .9, .9])] == [False, False, False, False, True, False]
    assert r(1, .9, 40) and not r(2, .9, 40)      # quiet period is over; another person starts from zero


class Fake:
    """Stands in for the models: raises one event at frame 20."""
    resets, seen = 0, [{1: (5, 5, 50, 50)}]
    def reset(self): self.n = 0; self.resets += 1
    def step(self, f, t): self.n += 1; return [(1, .9, self.n == 20, (5, 5, 50, 50))]


def test_event_is_saved_reviewed_and_purged(tmp_path):
    ev, fake = Events(tmp_path), Fake()
    f = np.zeros((96, 128, 3), np.uint8)
    assert watch(fake, [(i / 5, f) for i in range(10)] + [(2, None)] + [(i / 5, f) for i in range(25)], ev, "<b>Door</b>", seen := {}) == 1
    assert fake.resets == 2                       # start, and after the lost connection
    with ev.db() as d: i, clip = d.execute("select id, clip from events").fetchone()
    cap = cv2.VideoCapture(str(tmp_path / clip)); assert cap.read()[0]; cap.release()

    c = TestClient(make_app(ev, "test-password", {"<i>Door": {}, "Till": seen}), base_url="http://127.0.0.1:8000")
    assert c.get("/").status_code == 401 and c.get(f"/clip/{i}").status_code == 401 and c.get("/", auth=("a", "no")).status_code == 401
    c.auth = ("a", "test-password")
    assert "&lt;b&gt;Door" in c.get("/").text and "&lt;i&gt;Door</b><span>Starting" in c.get("/?show=live").text and c.get(f"/clip/{i}").content[:4] == b"\x1aE\xdf\xa3"
    post = lambda origin, v: c.post(f"/review/{i}", data={"verdict": v}, headers={"origin": origin}, follow_redirects=False).status_code
    assert post("http://evil.example", "false") == 403 and post("http://127.0.0.1:8000", "nonsense") == 422
    assert post("http://127.0.0.1:8000", "false") == 303 and "Saved: false alarm" in c.get(f"/?done={i}").text
    assert "Nothing to review" in c.get("/").text and "aria-pressed=\"true\"" in c.get("/?show=reviewed").text
    assert post("http://127.0.0.1:8000", "undo") == 303 and f'action="/review/{i}"' in c.get("/").text and "Nothing to review" not in c.get("/").text
    assert c.get(f"/strip/{i}").content[:2] == b"\xff\xd8" and c.get("/status").json()["waiting"] == 1
    live = cv2.imdecode(np.frombuffer(c.get("/live/1").content, np.uint8), 1)
    assert live.shape == f.shape and live[5, 25].min() > 200 and [c.get(f"/live/{k}").status_code for k in (0, 2, -1)] == [204, 404, 404]    # box drawn; no picture yet; no such camera
    assert c.get("/web/style.css").status_code == 200 and c.get("/web/..%2Fapp.py").status_code == 404 and c.get("/?show=x").status_code == 404

    assert ev.purge() == 0
    with ev.db() as d: d.execute("update events set time=?", (time.time() - 31 * 86400,))
    assert ev.purge() == 1 and not (tmp_path / clip).exists() and c.get(f"/clip/{i}").status_code == 404


def test_file_is_sampled_at_five_frames_per_second(tmp_path):
    p = str(tmp_path / "v.avi"); w = cv2.VideoWriter(p, cv2.VideoWriter_fourcc(*"MJPG"), 30, (64, 48))
    for i in range(90): w.write(np.full((48, 64, 3), i, np.uint8))
    w.release()
    t = [x for x, _ in file_frames(p)]
    assert len(t) == 15 and np.allclose(np.diff(t), .2)


def test_a_noisy_camera_cannot_fill_the_disk(tmp_path):
    ev = Events(tmp_path)
    j = cv2.imencode(".jpg", np.zeros((48, 64, 3), np.uint8))[1]
    for _ in range(5): ev.add("Door", .9, [j], (1, 1, 9, 9), time.time())
    assert len(list(tmp_path.glob("*.webm"))) == 5 and ev.purge(most=2) == 3 and len(list(tmp_path.glob("*.webm"))) == 2
    with ev.db() as d: assert [r[0] for r in d.execute("select id from events order by id")] == [4, 5]


def test_camera_file(tmp_path, monkeypatch):
    monkeypatch.setenv("CAMPW", "s3cret")
    p = tmp_path / "c.json"
    put = lambda cams: p.write_text(json.dumps(cams))
    put([{"name": "A", "source": "rtsp://u:$CAMPW@h/1"}, {"name": "B", "source": "rtsp://h/2", "threshold": .8}])
    assert [(c["source"], c["threshold"]) for c in load_cameras(p)] == [("rtsp://u:s3cret@h/1", None), ("rtsp://h/2", .8)]
    for bad in ([], [{"name": "A"}], [{"name": "A", "source": "x"}] * 2, [{"name": "A", "source": "x", "threshold": 8}]):
        put(bad)
        with pytest.raises(SystemExit): load_cameras(p)


def test_a_slow_save_does_not_stop_the_watching():
    saved, end = [], threading.Event()
    class Slow:
        def purge(self): pass
        def add(self, *a): assert end.wait(5); saved.append(a)
    def frames():
        for i in range(25): yield i / 5, np.zeros((96, 128, 3), np.uint8)
        assert not saved; end.set()               # all frames were watched while the clip was still being saved
    assert watch(Fake(), frames(), Slow(), "x") == 1 == len(saved)

    class Broken(Slow):
        def add(self, *a): raise OSError("disk full")
    with pytest.raises(OSError): watch(Fake(), frames(), Broken(), "x")


def test_status_says_when_a_camera_is_not_really_watched():
    assert describe({"connected": False})[0] == describe({"connected": False, "ms": 9, "rate": 5})[0] == "fault"
    assert describe({"connected": True, "ms": 9, "rate": 3})[0] == "slow" and describe({"connected": True, "ms": 9, "rate": 4.9})[0] == "ok" and describe({})[0] == "idle"
