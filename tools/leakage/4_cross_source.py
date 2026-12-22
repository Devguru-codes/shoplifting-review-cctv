"""Does any footage appear in two training sources? Same frame test as script 3, mirrored copies included."""
import itertools, json
import numpy as np, torch

m = {j["id"]: j for j in json.load(open("data/manifest/manifest.json"))}
Z = np.load("data/sigs/sigs.npz")
nz = lambda x: (lambda y: y / (y.norm(dim=1, keepdim=True) + 1e-6))(x - x.mean(1, keepdim=True))
F = {i: torch.tensor(Z[str(i)].astype(np.float32)).cuda() for i in m if m[i]["source"] != "ucf"}
for a, b in itertools.combinations(("mnnit", "zenodo", "store"), 2):
    B = [i for i in F if m[i]["source"] == b]; bank = nz(torch.cat([F[i].flatten(1) for i in B])); own = np.concatenate([[i] * len(F[i]) for i in B])
    r = []
    for i in (i for i in F if m[i]["source"] == a):
        for flip in (0, 1):
            v, j = (nz((F[i].flip(2) if flip else F[i]).flatten(1)) @ bank.T).max(1)
            r.append((round(float(v.median()), 3), round(float(v.max()), 3), flip, i, int(own[int(j[0])])))
    r.sort(reverse=True); print(a, "vs", b, "highest (median, max) frame correlation", r[:4])
own = next(i for i in F if m[i]["source"] == "mnnit"); x = nz(F[own].flatten(1))
print("reference: a clip against its own neighbouring frames", float((x[:-1] * x[1:]).sum(1).median()))
