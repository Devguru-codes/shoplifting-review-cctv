import json,numpy as np,torch,collections as C
m={j["id"]:j for j in json.load(open("data/manifest/manifest.json"))}; Z=np.load("data/sigs/sigs.npz"); nm=lambda i:m[i]["path"].split("/")[-1]
F={int(k):torch.tensor(Z[k].astype(np.float32)).cuda() for k in Z.files}
def al(a,b,th,minr):  # frames matching at the best constant offset, on motion relative to the pair's shared background
    bg=torch.cat([a,b]).median(0).values; A=(a-bg).flatten(1);B=(b-bg).flatten(1); na=A.norm(dim=1);nb=B.norm(dim=1)
    c=(A@B.T)/(na[:,None]*nb[None]+1e-6); h=((c>th)&(na[:,None]>minr)&(nb[None]>minr)).nonzero()
    if not len(h): return 0,0,0
    d=h[:,0]-h[:,1]; v,n=d.unique(return_counts=True); k=n.argmax(); return int(n[k]),int(v[k]),float((na>minr).float().mean())
# calibrate threshold on store clips: clock overlap is ground truth
T=json.load(open("data/sigs/clock_times2.json")); st=[i for i in m if m[i]["source"]=="store" and not T[str(i)]["flip"]]
pos=[(a,b) for x,a in enumerate(st) for b in st[x+1:] if min(T[str(a)]["t1"],T[str(b)]["t1"])-max(T[str(a)]["t0"],T[str(b)]["t0"])>=3]
rng=np.random.default_rng(0); neg=[tuple(rng.choice(st,2,replace=False)) for _ in range(600)]; neg=[p for p in neg if p not in pos and p[::-1] not in pos]
for th in(.9,.95,.98): print("th",th,"true overlaps found",np.mean([al(F[a],F[b],th,150)[0]>=4 for a,b in pos]).round(3),len(pos),"false",np.mean([al(F[a],F[b],th,150)[0]>=4 for a,b in neg]).round(3))
for s in("mnnit","zenodo"):
    I=[i for i in m if m[i]["source"]==s]; D=torch.stack([F[i].median(0).values.flatten() for i in I]); D=D-D.mean(1,keepdim=True); D=D/D.norm(dim=1,keepdim=True); c=D@D.T
    for flip in(0,1):
        E=D.view(-1,32,32).flip(2).flatten(1) if flip else D; cand=(torch.triu(D@E.T,1)>.85).nonzero().tolist(); r=[]
        for x,y in cand:
            n,o,_=al(F[I[x]],F[I[y]].flip(2) if flip else F[I[y]],.95,150)
            if n>=4: r.append((n,o,I[x],I[y]))
        r.sort(reverse=True); print(s,"mirror" if flip else "same","candidates",len(cand),"overlaps",len(r),"cross-group",sum(m[a]["group"]!=m[b]["group"] for *_,a,b in r),"cross-fold",sum(m[a]["fold"]!=m[b]["fold"] for *_,a,b in r),"cross-label",sum(m[a]["y"]!=m[b]["y"] for *_,a,b in r),[(n,o,nm(a),nm(b)) for n,o,a,b in r[:5]])
        json.dump(r,open(f"data/sigs/ov_{s}_{flip}.json","w"))
nz=lambda x:(lambda y:y/(y.norm(dim=1,keepdim=True)+1e-6))(x-x.mean(1,keepdim=True))
U=[i for i in m if m[i]["source"]=="ucf"]; Q=[i for i in m if m[i]["source"]!="ucf"]; UB=nz(torch.cat([F[i].flatten(1) for i in U])); uo=np.concatenate([[i]*len(F[i]) for i in U]); sd=torch.cat([F[i].flatten(1).std(1) for i in U])>12
R=[]
for i in Q:
    for fl in(0,1):
        a=F[i].flip(2) if fl else F[i]; v,j=(nz(a.flatten(1))@UB.T*sd).max(1); R.append((round(float(v.median()),3),fl,nm(i),nm(int(uo[int(j[0])]))))
R.sort(reverse=True); print("train vs UCF, highest median frame correlation",R[:5])
D=[]
for x,i in enumerate(U):
    v=(nz(F[i].flatten(1))@UB.T); 
    for k in U[x+1:]:
        q=torch.tensor(uo==k).cuda(); s=float((v[:,q].max(1).values>.99).float().mean()); 
        if s>.3: D.append((round(s,2),nm(i),nm(k),m[i]["y"],m[k]["y"]))
print("inside UCF near-copies",len(D),sorted(D,reverse=True)[:8])
