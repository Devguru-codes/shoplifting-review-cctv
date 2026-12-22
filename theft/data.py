"""Turn the audit into a clean manifest: no copies, no test-set leaks, grouped splits. python -m theft.data data/audit"""
import json, re, sys
from collections import Counter
from pathlib import Path

import numpy as np
from sklearn.model_selection import StratifiedGroupKFold

BLOCK = 10          # Zenodo: neighbouring recording numbers share people and aisles
SESSION_GAP = 60    # store: a quiet minute on the camera clock separates one visit from the next
POSITIVE = {"shoplifting", "shop lifters"}


def components(items, edges):
    parent = {i: i for i in items}
    def find(x):
        while parent[x] != x: x = parent[x]
        return x
    for a, b in edges: parent[find(a)] = find(b)
    return {i: find(i) for i in items}


def build(rows, scenes, evidence):
    keep, seen = [], {}
    for i, r in sorted(enumerate(rows), key=lambda x: x[1]["source"] != "fourlabel"):   # prefer the detailed labels
        if r["label"] == "shoplifter" or i in evidence["test_copies"]: continue          # cut from UCF-Crime / repeated in it
        y = int(r["label"] in POSITIVE)
        if r["sha256"] in seen:
            assert seen[r["sha256"]] == y, r["path"]
            continue
        seen[r["sha256"]] = y
        src = "store" if r["source"] in ("omarelg", "fourlabel") else r["source"]       # same shop, camera and day
        keep.append(dict(id=i, path=r["path"], source=src, label=r["label"], y=y, w=r["w"], h=r["h"], frames=r["frames"],
                         seconds=round(r["frames"] / r["fps"], 2)))
    by = {j["id"]: j for j in keep}
    drop = set()
    for a, b, shared in evidence["overlaps"]:                   # footage shared by two clips, at 4 frames per second
        if by[a]["y"] != by[b]["y"]: drop.add(a if by[a]["y"] == 0 else b)              # "normal" footage also labelled theft
    for a, b, shared in evidence["overlaps"]:
        if not {a, b} & drop and shared >= .8 * 4 * min(by[a]["seconds"], by[b]["seconds"]): drop.add(b)    # same clip again
    keep = [j for j in keep if j["id"] not in drop]

    zen = [j for j in keep if j["source"] == "zenodo"]
    X = np.stack([scenes[str(j["id"])].astype(float).ravel() for j in zen])
    X -= X.mean(1, keepdims=True); X /= np.linalg.norm(X, axis=1, keepdims=True) + 1e-6
    edges = [(zen[a]["id"], zen[b]["id"]) for a, b in zip(*np.where(np.triu(X @ X.T, 1) > .9))]     # filmed from the same spot
    first = {}
    for j in zen:
        n = int(re.findall(r"\d+", Path(j["path"]).stem)[0]) // BLOCK
        edges.append((j["id"], first.setdefault(n, j["id"])))
    ids = {j["id"] for j in zen}
    edges += [(a, b) for a, b, _ in evidence["overlaps"] if a in ids and b in ids]
    comp = components(ids, edges)

    session, end, visit = {}, None, 0
    for i, (t0, t1) in sorted(evidence["clock"].items(), key=lambda x: x[1]):
        if end is not None and t0 - end > SESSION_GAP: visit += 1
        session[int(i)], end = visit, max(end or 0, t1)
    for j in keep:
        j["group"] = {"zenodo": lambda: f"zenodo-{comp[j['id']]}", "store": lambda: f"store-{session[j['id']]}",
                      "mnnit": lambda: "mnnit",                 # one room, few actors, overlapping cuts: never split it
                      "ucf": lambda: "ucf"}[j["source"]]()
    tr = [j for j in keep if j["source"] != "ucf"]
    strat, grp = [f"{j['source']}{j['y']}" for j in tr], [j["group"] for j in tr]
    for name, k, seed in (("fold", 5, 0), ("inner", 7, 1)):
        for f, (_, te) in enumerate(StratifiedGroupKFold(k, shuffle=True, random_state=seed).split(tr, strat, grp)):
            for t in te: tr[t][name] = f
    return keep


if __name__ == "__main__":
    d = Path(sys.argv[1])
    m = build(json.load(open(d / "clips.json")), np.load(d / "scenes.npz"), json.load(open("reports/leak_evidence.json")))
    out = d.parent / "manifest"; out.mkdir(exist_ok=True)
    json.dump(m, open(out / "manifest.json", "w"))
    for s in ("store", "mnnit", "zenodo", "ucf"):
        x = [j for j in m if j["source"] == s]
        print(s, len(x), "theft", sum(j["y"] for j in x), "groups", len({j["group"] for j in x}), "hours", round(sum(j["seconds"] for j in x) / 3600, 2),
              "folds", sorted(Counter((j.get("fold"), j["y"]) for j in x).items()) if s != "ucf" else "")
