"""Clip scores with 95% bootstrap intervals (resampling whole groups): python tools/scores.py data/runs"""
import collections, glob, json, os, sys

import numpy as np
from scipy.stats import rankdata

M = {j["id"]: j for j in json.load(open("data/manifest/manifest.json"))}


def auc(y, s):
    """Same value as sklearn's roc_auc_score, fast enough for bootstrapping."""
    p = y.sum()
    return (rankdata(s)[y == 1].sum() - p * (p + 1) / 2) / (p * (len(y) - p))


def table(rows, ids):
    by = collections.defaultdict(list)
    for c, _, _, o in rows: by[c].append(o)
    return np.array([M[c]["y"] for c in ids]), np.array([np.mean(sorted(by[c])[-3:]) if by[c] else -20. for c in ids]), np.array([bool(by[c]) for c in ids])


def interval(y, s, g, n=1000):
    rng, u, out = np.random.default_rng(0), {}, []
    for i, k in enumerate(g): u.setdefault(k, []).append(i)
    u = [np.array(v) for v in u.values()]
    if len(u) < 5: u = [np.array([i]) for i in range(len(y))]    # one big group (MNNIT): fall back to clips, so the interval is too narrow
    while len(out) < n:
        i = np.concatenate([u[k] for k in rng.integers(0, len(u), len(u))])
        if 0 < y[i].mean() < 1: out.append(auc(y[i], s[i]))
    return np.percentile(out, [2.5, 97.5])


def line(name, rows, ids):
    y, s, seen = table(rows, ids)
    lo, hi = interval(y, s, [M[c]["group"] for c in ids])
    print(f"{name:42} n={len(ids):4} AUC {auc(y, s):.3f} [{lo:.3f}, {hi:.3f}]  person visible only {auc(y[seen], s[seen]):.3f}")


if __name__ == "__main__":
    folds = collections.defaultdict(list)
    for p in sorted(glob.glob(sys.argv[1] + "/**/*.json", recursive=True)):
        r = json.load(open(p))
        if not r.get("held"): continue
        model, how = r["spec"].rsplit(":", 1)
        if how.startswith("loso"): line(r["spec"], r["rows"], [c for c in M if M[c]["source"] == how[5:]])
        else: folds[model].append((int(how[2:]), r["rows"]))
    for model, parts in folds.items():
        for src in ("store", "mnnit", "zenodo"):
            for k, rows in parts:
                ids = [c for c in M if M[c]["source"] == src and M[c]["fold"] == k]
                if ids: line(f"{model}:cv{k} {src} only", rows, ids)
