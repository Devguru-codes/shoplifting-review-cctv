import json,numpy as np,collections as C
m={j["id"]:j for j in json.load(open("data/manifest/manifest.json"))}; K=np.load("data/sigs/clocks.npz"); T=json.load(open("data/sigs/clock_times.json"))
def strip(k,e):
    a=K[k][60*e:60*e+60]; a=a[:,::-1] if T[k]["flip"] else a
    return (a[28:52,460:690].min(2)>150).astype(np.float32)
hms=lambda t:"%02d%02d%02d"%(t//3600,t//60%60,t%60)
ok=[k for k,v in T.items() if v["t0"] and v["t1"] and abs(v["t1"]-v["t0"]-v["dur"])<=2.5]
S={(k,e):strip(k,e) for k in T for e in(0,1)}
M=np.mean([S[k,e] for k in ok for e in(0,1)],0).sum(0); print("column ink",M.round(0).astype(int).tolist())
runs=[];on=None
for x,v in enumerate(list(M)+[0]):
    if v>.5 and on is None: on=x
    if v<=.5 and on is not None: runs.append((on,x)); on=None
sl=[r[0] for r in runs if r[1]-r[0]>=9][-6:]; print("slots",sl)
c={d:np.mean([S[k,e][:,x:x+11] for k in ok for e in(0,1) for q,x in enumerate(sl) if hms(T[k]["t%d"%e])[q]==d],0) for d in"0123456789"}
def rd(k,e):
    s="".join(min(c,key=lambda d:((S[k,e][:,x:x+11]-c[d])**2).sum()) for x in sl); return int(s[:2])*3600+int(s[2:4])*60+int(s[4:])
print("agree with verified",np.mean([rd(k,e)==T[k]["t%d"%e] for k in ok for e in(0,1)]))
for k,v in T.items(): v["t0"],v["t1"]=rd(k,0),rd(k,1); v["ok"]=abs(v["t1"]-v["t0"]-v["dur"])<=2.5
bad=[(m[int(k)]["path"].split("/")[-1],hms(v["t0"]),hms(v["t1"]),v["dur"]) for k,v in T.items() if not v["ok"]]; print("consistent now",len(T)-len(bad),"bad",len(bad),bad[:12])
json.dump(T,open("data/sigs/clock_times2.json","w"))
G=sorted((v["t0"],v["t1"],m[int(k)]["y"],m[int(k)]["group"],m[int(k)]["fold"],k) for k,v in T.items() if v["ok"])
ov=[(a,b) for i,a in enumerate(G) for b in G[i+1:] if b[0]<a[1]-0]
print("time-overlapping pairs",len(ov),"cross-fold",sum(a[4]!=b[4] for a,b in ov),"cross-label",sum(a[2]!=b[2] for a,b in ov))
cl=set(); [cl.update((a[5],b[5])) for a,b in ov if a[4]!=b[4]]; print("clips involved in a cross-fold overlap",len(cl),"of",len(G))
e=0;gaps=[]
for g in G:
    if e: gaps.append(g[0]-e)
    e=max(e,g[1])
print("gaps >15s",sum(x>15 for x in gaps),">30",sum(x>30 for x in gaps),">60",sum(x>60 for x in gaps),">120",sum(x>120 for x in gaps),">300",sum(x>300 for x in gaps)); print("span",hms(G[0][0]),hms(e))
