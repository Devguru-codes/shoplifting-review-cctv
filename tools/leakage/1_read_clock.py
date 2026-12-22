import json,re,numpy as np,cv2,collections as C,easyocr
m={j["id"]:j for j in json.load(open("data/manifest/manifest.json"))}; K=np.load("data/sigs/clocks.npz"); rd=easyocr.Reader(["en"],gpu=True,verbose=False)
ref=np.median(np.stack([K[k][:60] for k in K.files[::9]]),0)
def read(im):
    x=cv2.resize(im[22:58,460:690],None,fx=3,fy=3,interpolation=cv2.INTER_CUBIC)
    t="".join(rd.recognize(x,detail=0,allowlist="0123456789-: "))
    d=re.sub(r"\D","",t)
    if len(d)!=14: return None
    h,mi,s=int(d[8:10]),int(d[10:12]),int(d[12:14]); return h*3600+mi*60+s if h<24 and mi<60 and s<60 else None
out={}
for k in K.files:
    a,b=K[k][:60],K[k][60:]; fl=np.abs(a[:,::-1]-ref).mean()<np.abs(a-ref).mean()
    if fl: a,b=a[:,::-1],b[:,::-1]
    out[k]=dict(flip=bool(fl),t0=read(np.ascontiguousarray(a)),t1=read(np.ascontiguousarray(b)),dur=m[int(k)]["seconds"])
json.dump(out,open("data/sigs/clock_times.json","w"))
print("flipped by picture",sum(v["flip"] for v in out.values()),"by name",sum("flip" in m[int(k)]["path"] for k in out))
ok=[k for k,v in out.items() if v["t0"] and v["t1"] and abs(v["t1"]-v["t0"]-v["dur"])<=2.5]
print("consistent",len(ok),"of",len(out)); bad=[(m[int(k)]["path"].split("/")[-1],v) for k,v in out.items() if k not in ok]; print("missing one",sum(v["t0"] is None or v["t1"] is None for v in out.values())); [print(b) for b in bad[:14]]
