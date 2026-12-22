"""Accuracy yardstick, never shipped: frozen V-JEPA2 ViT-L features of person windows + a small head, on the same splits."""
import json, os, time
import multiprocessing as mp

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from core import SIZE, STORE
from train import OUT, TOP, Store, clip_scores, metrics, split

MODEL = "facebook/vjepa2-vitl-fpc16-256-ssv2"
SPLITS = os.environ.get("SPLITS", "loso-store;loso-mnnit;loso-zenodo;cv0;cv1;cv2;cv3;cv4;all").split(";")
LIMIT = int(os.environ.get("LIMIT", 0))


def windows():
    s = Store("person")
    w = [(c, x) for c in s.clips for x in s.win[c]]
    return s, w[::max(1, len(w) // LIMIT)] if LIMIT else w


class Clips(torch.utils.data.Dataset):
    def __init__(self, store, w): self.s, self.w = store, w
    def __len__(self): return len(self.w)
    def __getitem__(self, i):
        o = (STORE - SIZE) // 2     # same field of view as the X3D models
        x = np.stack([cv2.resize(f[o:o + SIZE, o:o + SIZE], (256, 256)) for f in self.s.load(self.w[i][1])])
        return torch.from_numpy(x).permute(0, 3, 1, 2)


def extract(dev, n):
    from transformers import VJEPA2Model
    s, w = windows()
    w, t0, out = w[dev::n], time.time(), []
    net = VJEPA2Model.from_pretrained(MODEL, torch_dtype=torch.float16).to(dev).eval()
    mean = torch.tensor([.485, .456, .406], device=dev).view(3, 1, 1); std = torch.tensor([.229, .224, .225], device=dev).view(3, 1, 1)
    for i, x in enumerate(torch.utils.data.DataLoader(Clips(s, w), 16, num_workers=2)):
        with torch.no_grad(): h = net(((x.to(dev).float() / 255 - mean) / std).half(), skip_predictor=True).last_hidden_state
        out.append(h.float().mean(1).cpu().numpy())
        if i % 100 == 0: print(dev, i * 16, len(w), round(time.time() - t0), "s", flush=True)
    np.save(OUT / f"vjepa_{dev}.npy", np.concatenate(out).astype(np.float32))


def head(store, w, x, how):
    tr, va, held = split(store, how)
    rows = {}
    for i, (c, _) in enumerate(w): rows.setdefault(c, []).append(i)
    tr = [c for c in tr if c in rows]
    y = lambda ids: np.array([store.clips[c]["y"] for c in ids])
    m = x[[i for c in tr for i in rows[c]]]
    x = (x - m.mean(0)) / (m.std(0) + 1e-6)
    key = [(store.clips[c]["source"], store.clips[c]["y"]) for c in tr]
    p = np.array([1 / key.count(k) for k in key]); p /= p.sum()
    net = torch.nn.Sequential(torch.nn.Dropout(.3), torch.nn.Linear(x.shape[1], 1)).cuda()
    opt, rng, best = torch.optim.AdamW(net.parameters(), 1e-3, weight_decay=.1), np.random.default_rng(0), (-1, None)
    t = torch.tensor(y(tr), dtype=torch.float32).cuda()
    score = lambda ids: clip_scores([(c, 0, 0, float(out[i])) for c in ids for i in rows.get(c, [])], ids)
    for step in range(1500):
        net.train()
        b = rng.choice(len(tr), 64, p=p)
        i = np.stack([rng.choice(rows[tr[k]], 8, replace=len(rows[tr[k]]) < 8) for k in b])
        o = net(x[i.ravel()])[:, 0].view(64, 8).topk(TOP, 1).values.mean(1)
        loss = F.binary_cross_entropy_with_logits(o, t[b] * .9 + .05)
        opt.zero_grad(); loss.backward(); opt.step()
        if step % 50 == 49:
            net.eval()
            with torch.no_grad(): out = net(x)[:, 0].cpu().numpy()
            v = metrics(y(va), score(va))
            if v["ap"] > best[0]: best = (v["ap"], out.copy(), v)
    out = best[1]
    r = dict(spec=f"vjepa2:person:{how}", val=best[2])
    if held: r.update(held=metrics(y(held), score(held)))
    keep = set(held or va)
    r["rows"] = [(c, a[3], a[4], float(o)) for (c, a), o in zip(w, out) if c in keep]
    print("RESULT", how, r["val"], r.get("held"), flush=True)
    json.dump(r, open(OUT / f"vjepa2_person_{how}.json", "w"))


if __name__ == "__main__":
    n = torch.cuda.device_count(); ctx = mp.get_context("spawn")
    ps = [ctx.Process(target=extract, args=(d, n)) for d in range(n)]
    [p.start() for p in ps]; [p.join() for p in ps]
    assert all(p.exitcode == 0 for p in ps)
    s, w = windows()
    x = np.zeros((len(w), 1024), np.float32)
    for d in range(n): x[d::n] = np.load(OUT / f"vjepa_{d}.npy")
    x = torch.from_numpy(x).cuda()
    if not LIMIT:
        for how in SPLITS: head(s, w, x, how)
