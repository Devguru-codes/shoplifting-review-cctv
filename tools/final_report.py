"""Scores the one-time UCF-Crime run by the rules in reports/final_test_rules.md: python tools/final_report.py data/runs"""
import json, sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score

sys.path.insert(0, ".")
from theft.core import FPS, FRAMES
from theft.pipeline import AlertRule
from tools.scores import M, table

ids = [c for c in M if M[c]["source"] == "ucf"]
hours = sum(M[c]["seconds"] for c in ids if not M[c]["y"]) / 3600
report = {}


def boot(f, y, s, n=2000):
    rng, v = np.random.default_rng(0), []
    while len(v) < n:
        i = rng.integers(0, len(y), len(y))
        if 0 < y[i].mean() < 1: v.append(f(y[i], s[i]))
    return [round(float(f(y, s)), 3), *(round(float(q), 3) for q in np.percentile(v, [2.5, 97.5]))]


for name in ("x3d_s", "x3d_xs"):
    rows = json.load(open(f"{sys.argv[1]}/{name}_ucf.json"))["rows"]
    y, s, seen = table(rows, ids)
    th = json.load(open(f"models/{name}.json"))["threshold"]
    events, by = defaultdict(int), defaultdict(list)
    for c, start, track, o in rows: by[c].append((start, track, 1 / (1 + np.exp(-o))))
    for c, w in by.items():
        rule = AlertRule(th)
        events[c] = sum(rule(track, p, (start + FRAMES) / FPS) for start, track, p in sorted(w))
    e = np.array([events[c] for c in ids])
    report[name] = dict(auc=boot(roc_auc_score, y, s), auc_person_visible=boot(roc_auc_score, y[seen], s[seen]), ap=boot(average_precision_score, y, s),
                        threshold=th, thefts_with_event=[int((e[y == 1] > 0).sum()), int(y.sum())],
                        normal_videos_with_event=[int((e[y == 0] > 0).sum()), int((y == 0).sum())], events_per_normal_hour=round(float(e[y == 0].sum() / hours), 1))
y = np.array([M[c]["y"] for c in ids])
report["video_length_only"] = dict(auc=boot(roc_auc_score, y, np.array([M[c]["seconds"] for c in ids])), ap=boot(average_precision_score, y, np.array([M[c]["seconds"] for c in ids])))
report["normal_hours"] = round(hours, 2)
Path("reports/ucf_result.json").write_text(json.dumps(report, indent=1)); print(json.dumps(report, indent=1))
