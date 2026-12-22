"""Alert rule, event log and review page. Needs no model files."""
import time

import numpy as np
import cv2
from fastapi.testclient import TestClient

from theft.app import make_app
from theft.pipeline import AlertRule, Events, file_frames, watch


def test_alert_needs_two_of_three_and_cools_down():
    r = AlertRule(.5)
    assert [r(1, s, t) for t, s in enumerate([.9, .1, .1, .9, .9, .9])] == [False, False, False, False, True, False]
    assert r(1, .9, 40) and not r(2, .9, 40)      # quiet period is over; another person starts from zero


class Fake:
    """Stands in for the models: raises one event at frame 20."""
    resets = 0
    def reset(self): self.n = 0; self.resets += 1
    def step(self, f, t): self.n += 1; return [(1, .9, self.n == 20, (5, 5, 50, 50))]


def test_event_is_saved_reviewed_and_purged(tmp_path):
    ev, fake = Events(tmp_path), Fake()
    f = np.zeros((96, 128, 3), np.uint8)
    assert watch(fake, [(i / 5, f) for i in range(10)] + [(2, None)] + [(i / 5, f) for i in range(25)], ev, "<b>Door</b>") == 1
    assert fake.resets == 2                       # start, and after the lost connection
    with ev.db() as d: i, clip = d.execute("select id, clip from events").fetchone()
    cap = cv2.VideoCapture(str(tmp_path / clip)); assert cap.read()[0]; cap.release()

    c = TestClient(make_app(ev, "test-password", {}), base_url="http://127.0.0.1:8000")
    assert c.get("/").status_code == 401 and c.get(f"/clip/{i}").status_code == 401 and c.get("/", auth=("a", "no")).status_code == 401
    c.auth = ("a", "test-password")
    assert "&lt;b&gt;Door" in c.get("/").text and c.get(f"/clip/{i}").content[:4] == b"\x1aE\xdf\xa3"
    post = lambda origin, v: c.post(f"/review/{i}", data={"verdict": v}, headers={"origin": origin}, follow_redirects=False).status_code
    assert post("http://evil.example", "false") == 403 and post("http://127.0.0.1:8000", "nonsense") == 422
    assert post("http://127.0.0.1:8000", "false") == 303 and "False alarm." in c.get("/").text

    assert ev.purge() == 0
    with ev.db() as d: d.execute("update events set time=?", (time.time() - 31 * 86400,))
    assert ev.purge() == 1 and not (tmp_path / clip).exists() and c.get(f"/clip/{i}").status_code == 404


def test_file_is_sampled_at_five_frames_per_second(tmp_path):
    p = str(tmp_path / "v.avi"); w = cv2.VideoWriter(p, cv2.VideoWriter_fourcc(*"MJPG"), 30, (64, 48))
    for i in range(90): w.write(np.full((48, 64, 3), i, np.uint8))
    w.release()
    t = [x for x, _ in file_frames(p)]
    assert len(t) == 15 and np.allclose(np.diff(t), .2)
