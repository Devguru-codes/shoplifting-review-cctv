import json
from pathlib import Path

import pytest

M = Path("data/manifest/manifest.json")


@pytest.mark.skipif(not M.exists(), reason="run python -m theft.data first")
def test_splits_do_not_leak():
    m = json.load(open(M))
    assert len({j["id"] for j in m}) == len(m)
    assert not any("vlc-record" in j["path"] for j in m)                       # UCF cuts hidden in a Kaggle set
    assert all("fold" not in j for j in m if j["source"] == "ucf")
    for key in ("fold", "inner"):
        by = {}
        for j in m:
            if j["source"] != "ucf": by.setdefault(j["group"], set()).add(j[key])
        assert all(len(v) == 1 for v in by.values())


@pytest.mark.skipif(not M.exists(), reason="run python -m theft.data first")
def test_no_shared_footage_across_splits():
    m = {j["id"]: j for j in json.load(open(M))}
    ev = json.load(open("reports/leak_evidence.json"))
    assert not {j["path"] for j in m.values() if j["source"] == "ucf"} & {j["path"] for j in m.values() if j["source"] != "ucf"}
    for a, b, _ in ev["overlaps"]:
        if a in m and b in m:
            assert m[a]["y"] == m[b]["y"]                                       # same footage, contradictory labels
            assert (m[a]["fold"], m[a]["inner"]) == (m[b]["fold"], m[b]["inner"])
    t = sorted((*v, int(i)) for i, v in ev["clock"].items() if int(i) in m)
    for x, a in enumerate(t):
        for b in t[x + 1:]:
            if b[0] - a[1] > 30: break                                          # filmed within 30 s of each other
            assert (m[a[2]]["fold"], m[a[2]]["inner"]) == (m[b[2]]["fold"], m[b[2]]["inner"])
