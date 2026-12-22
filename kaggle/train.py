"""Clip-label (multiple-instance) training. RUNS="x3d_s:person:cv0;x3d_s:person:loso-zenodo;x3d_s:person:all" """
import json, os, subprocess, time
import multiprocessing as mp
from pathlib import Path

subprocess.run("pip install -q git+https://github.com/facebookresearch/pytorchvideo.git", shell=True, check=True)
import cv2
import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import average_precision_score, roc_auc_score
cv2.setNumThreads(1)    # the loader already uses one process per core
from core import FRAMES, PICK, SIZE, STORE, build_model, to_input

IN, OUT = Path("/kaggle/input"), Path("/kaggle/working")
EPOCHS = int(os.environ.get("EPOCHS", 20))
K = 4         # windows per clip in a training step
CLIPS = 12    # clips per step
TOP = 3       # clip score = mean of its TOP highest window logits


class Store:
    def __init__(self, mode):
        self.clips = {j["id"]: j for j in json.load(open(next(IN.rglob("manifest.json"))))}
        self.win, self.files = {c: [] for c in self.clips}, {}
        for p in IN.rglob("index_*.json"):
            for clip, start, tid, rank, off, n in json.load(open(p))["index"]:
                if (tid == -1) == (mode == "full") and clip in self.win:
                    self.win[clip].append((str(p.parent / f"crops_{rank}.bin"), off, n, start, tid))

    def load(self, w):
        f = self.files.setdefault(w[0], open(w[0], "rb")) if w[0] not in self.files else self.files[w[0]]
        f.seek(w[1])
        return cv2.imdecode(np.frombuffer(f.read(w[2]), np.uint8), 1)[..., ::-1].reshape(FRAMES, STORE, STORE, 3)


def augment(clip, rng):
    s = int(rng.uniform(.66, .88) * STORE); y, x = rng.integers(0, STORE - s + 1, 2)
    flip, grey = rng.random() < .5, rng.random() < .2
    low = int(rng.uniform(42, 105)) if rng.random() < .35 else 0    # imitate distant, low-resolution cameras
    tone = np.clip(np.arange(256) * rng.uniform(.7, 1.3) + rng.uniform(-25, 25), 0, 255).astype(np.uint8)
    q = int(rng.integers(20, 70)) if rng.random() < .35 else 0
    out = np.empty((FRAMES, SIZE, SIZE, 3), np.uint8)
    for i, f in enumerate(clip):
        f = f[y:y + s, x:x + s]
        if low: f = cv2.resize(f, (low, low), interpolation=cv2.INTER_AREA)
        f = cv2.LUT(cv2.resize(f, (SIZE, SIZE)), tone)
        if grey: f = cv2.cvtColor(cv2.cvtColor(f, cv2.COLOR_RGB2GRAY), cv2.COLOR_GRAY2RGB)
        if q: f = cv2.imdecode(cv2.imencode(".jpg", f, [1, q])[1], 1)
        out[i] = f[:, ::-1] if flip else f
    if rng.random() < .3: out[rng.integers(1, FRAMES)] = 0    # dropped frame
    return out


class Bags(torch.utils.data.Dataset):
    """Training: one item is K random windows of a clip, clips balanced by (source, label)."""
    def __init__(self, store, ids, name):
        self.s, self.name = store, name
        self.ids = [c for c in ids if store.win[c]]
        key = [(store.clips[c]["source"], store.clips[c]["y"]) for c in self.ids]
        self.weights = [1 / key.count(k) for k in key]
    def __len__(self): return len(self.ids)
    def __getitem__(self, i):
        rng, w = np.random.default_rng(), self.s.win[self.ids[i]]
        pick = rng.choice(len(w), K, replace=len(w) < K)
        return np.stack([to_input(augment(self.s.load(w[j]), rng), self.name) for j in pick]), np.float32(self.s.clips[self.ids[i]]["y"])


class Windows(torch.utils.data.Dataset):
    def __init__(self, store, ids, name): self.s, self.name, self.w = store, name, [(c, w) for c in ids for w in store.win[c]]
    def __len__(self): return len(self.w)
    def __getitem__(self, i): return to_input(self.s.load(self.w[i][1]), self.name), i


def predict(net, ds, dev):
    out = np.zeros(len(ds), np.float32)
    net.eval()
    with torch.no_grad(), torch.autocast("cuda"):
        for x, i in torch.utils.data.DataLoader(ds, 64, num_workers=2):
            out[i.numpy()] = net(x.to(dev))[:, 0].float().cpu().numpy()
    return [(c, w[3], w[4], float(o)) for (c, w), o in zip(ds.w, out)]


def clip_scores(rows, ids):
    by = {c: [] for c in ids}
    for c, _, _, o in rows: by[c].append(o)
    return np.array([np.mean(sorted(by[c])[-TOP:]) if by[c] else -20. for c in ids])    # nobody seen: never alerts


def metrics(y, s): return dict(auc=float(roc_auc_score(y, s)), ap=float(average_precision_score(y, s)), n=len(y), pos=int(sum(y)))


def split(store, how):
    """(train, inner validation, held out), all disjoint by duplicate group."""
    tr = [c for c, j in store.clips.items() if j["source"] != "ucf"]
    if how.startswith("cv"): held = [c for c in tr if store.clips[c]["fold"] == int(how[2:])]
    elif how.startswith("loso-"): held = [c for c in tr if store.clips[c]["source"] == how[5:]]
    else: held = []
    g = {store.clips[c]["group"] for c in held}
    rest = [c for c in tr if store.clips[c]["group"] not in g]
    val = [c for c in rest if store.clips[c]["inner"] == 0]
    return [c for c in rest if store.clips[c]["inner"] != 0], val, held


def run(spec, dev):
    name, mode, how = spec.split(":")
    tag, t0 = spec.replace(":", "_"), time.time()
    torch.manual_seed(0)
    store = Store(mode)
    tr, va, held = split(store, how)
    y = lambda ids: np.array([store.clips[c]["y"] for c in ids])
    net = build_model(name).to(dev)
    head = [p for p in net.blocks[-1].parameters()]; ids = {id(p) for p in head}
    opt = torch.optim.AdamW([dict(params=[p for p in net.parameters() if id(p) not in ids], lr=1e-4), dict(params=head, lr=5e-4)], weight_decay=.05)
    bags = Bags(store, tr, name)
    steps = max(1, len(bags) // CLIPS)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, [1e-4, 5e-4], total_steps=EPOCHS * steps, pct_start=.15)
    scaler, best, log = torch.amp.GradScaler("cuda"), -1, []
    dl = torch.utils.data.DataLoader(bags, CLIPS, drop_last=True, num_workers=2, persistent_workers=True,
                                     sampler=torch.utils.data.WeightedRandomSampler(bags.weights, len(bags)))
    vw = Windows(store, va, name)
    for ep in range(EPOCHS):
        net.train()
        for m in net.modules():     # small, correlated batches: keep the Kinetics batch statistics
            if isinstance(m, torch.nn.modules.batchnorm._BatchNorm): m.eval()
        for p in net.parameters(): p.requires_grad_(ep > 0)
        for p in head: p.requires_grad_(True)
        tot = 0
        for x, t in dl:
            x, t = x.to(dev).flatten(0, 1), t.to(dev)
            with torch.autocast("cuda"): o = net(x)[:, 0].view(-1, K)
            loss = F.binary_cross_entropy_with_logits(o.float().topk(2, 1).values.mean(1), t * .9 + .05)
            opt.zero_grad(); scaler.scale(loss).backward(); scaler.step(opt); scaler.update(); sched.step()
            tot += loss.item()
        m = metrics(y(va), clip_scores(predict(net, vw, dev), va))
        log.append(dict(epoch=ep, loss=tot / steps, **m))
        print(tag, ep, {k: round(v, 3) for k, v in log[-1].items()}, round(time.time() - t0), "s", flush=True)
        if m["ap"] > best:
            best = m["ap"]; torch.save(net.state_dict(), OUT / f"{tag}.pt")
    net.load_state_dict(torch.load(OUT / f"{tag}.pt"))
    res = dict(spec=spec, val=metrics(y(va), clip_scores(predict(net, vw, dev), va)), log=log)
    if held:
        rows = predict(net, Windows(store, held, name), dev)
        res.update(held=metrics(y(held), clip_scores(rows, held)), rows=rows)
        print("RESULT", tag, res["held"], flush=True)
    else: res["val_rows"] = predict(net, vw, dev)
    json.dump(res, open(OUT / f"{tag}.json", "w"))
    if how != "all" and not os.environ.get("KEEP"): os.remove(OUT / f"{tag}.pt")


def worker(q, dev):
    while (s := q.get()) is not None: run(s, f"cuda:{dev}")


if __name__ == "__main__":
    ctx = mp.get_context("spawn"); q, g = ctx.Queue(), torch.cuda.device_count()
    for s in os.environ["RUNS"].split(";"): q.put(s)
    for _ in range(g): q.put(None)
    ps = [ctx.Process(target=worker, args=(q, d)) for d in range(g)]
    [p.start() for p in ps]; [p.join() for p in ps]
    assert all(p.exitcode == 0 for p in ps), [p.exitcode for p in ps]
