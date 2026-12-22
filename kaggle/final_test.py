"""The one-time UCF-Crime test: window scores of both final models. Rules were fixed first, see reports/final_test_rules.md."""
import json
from pathlib import Path

import torch
from core import build_model
from train import IN, OUT, Store, Windows, predict

if __name__ == "__main__":
    store = Store("person")
    ids = [c for c, j in store.clips.items() if j["source"] == "ucf"]
    for name in ("x3d_s", "x3d_xs"):
        net = build_model(name, pretrained=False).cuda()
        net.load_state_dict(torch.load(next(IN.rglob(f"{name}_person_all.pt"))))
        rows = predict(net, Windows(store, ids, name), "cuda")
        json.dump(dict(spec=f"{name}:person:ucf", rows=rows), open(OUT / f"{name}_ucf.json", "w"))
        print(name, len(ids), "videos", len(rows), "windows", flush=True)
