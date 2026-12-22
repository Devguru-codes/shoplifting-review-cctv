"""Trained weights -> models/<name>.onnx + .json (threshold), checked against PyTorch: python tools/export.py data/runs"""
import json, sys
from pathlib import Path

import numpy as np
import openvino as ov
import torch

sys.path.insert(0, ".")
from theft.core import PICK, SIZE, build_model
from tools.scores import M, table

runs, out = Path(sys.argv[1]), Path("models"); out.mkdir(exist_ok=True)
for name in ("x3d_s", "x3d_xs"):
    net = build_model(name, pretrained=False).eval()
    net.load_state_dict(torch.load(runs / f"{name}_person_all.pt", map_location="cpu", weights_only=True))
    x = torch.randn(1, 3, len(PICK[name]), SIZE, SIZE)
    torch.onnx.export(net, x, out / f"{name}.onnx", input_names=["clip"], output_names=["logit"], opset_version=17)
    live = ov.Core().compile_model(out / f"{name}.onnx", "CPU")
    gap = 0
    for k in range(20):
        x = torch.randn(1, 3, len(PICK[name]), SIZE, SIZE) * (.2 + k / 10)
        with torch.no_grad(): gap = max(gap, abs(float(net(x)[0, 0].sigmoid()) - 1 / (1 + np.exp(-float(live(x.numpy())[0][0, 0])))))
    assert gap < .01, f"{name}: exported model differs from PyTorch by {gap}"
    # Rule 4 of reports/final_test_rules.md: 95th percentile of the normal validation clips' scores.
    y, s, _ = table(json.load(open(runs / f"{name}_person_all.json"))["val_rows"], [c for c in M if M[c]["source"] != "ucf" and M[c]["inner"] == 0])
    th = float(1 / (1 + np.exp(-np.quantile(s[y == 0], .95))))
    (out / f"{name}.json").write_text(json.dumps(dict(threshold=round(th, 4))))
    print(name, "largest score difference", round(gap, 6), "threshold", round(th, 4), "validation thefts found", round(float((s[y == 1] > np.quantile(s[y == 0], .95)).mean()), 3), "of", int(y.sum()))
