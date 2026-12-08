"""ステップ5やり直し: 受け手に盲点型を追加、同じ乱数列(CRN)の対比較、相手配置は2通り。
真兎(P1)の配置×宣言を、椚(P0)の受け手タイプ別に評価。宣言なしとの対差(席の乱数を揃えた対比較)も出す。"""
import numpy as np, json, sys, time, hidden7
from multiprocessing import Pool
from hidden7 import U, n, Game
EPS=0.1
IDX={u:k for k,u in enumerate(U)}
MATO=[(22,32,42),(10,20,30),(13,23,33)]
OPP=[(8,12,15),(19,29,39)]
DEC={"なし":None,"42と45":(42,45),"36と42":(36,42),"20と30":(20,30)}
TYP=["L0","L1","L2","L0盲点","L2盲点"]
def recv(typ,D,truth):
    cons=np.ones(n,bool); pr=np.ones(n); base=typ.replace("盲点","")
    if D is None or base=="L0": return cons,pr
    if base=="L1":
        c=np.array([all(d in U[h] for d in D) for h in range(n)])
        return (c if c.any() else cons),pr
    c=np.array([not any(d in U[h] for d in D) for h in range(n)]); c[truth]=True
    if any(d in U[truth] for d in D): pr[truth]=EPS
    return c,pr
def job(a):
    mi,oi,typ,N=a; M=IDX[MATO[mi]]; O=IDX[OPP[oi]]; blind=typ.endswith("盲点")
    res={}
    for dn,D in DEC.items():
        cons,pr=recv(typ,D,M); w=[]
        for s in range(N):
            g=Game(O,M,priorA=pr,priorB=None,consA=cons,blind=(blind,False),seed=s); w.append(float(g.play()==1))
        res[dn]=w
    out={}; base=np.array(res["なし"])
    for dn,w in res.items():
        w=np.array(w); d=w-base
        out[dn]=(float(w.mean()),float(d.mean()),float(d.std(ddof=1)/np.sqrt(N)) if dn!="なし" else 0.0)
    return (mi,oi,typ),out
if __name__=="__main__":
    N=int(sys.argv[1]); jobs=[(mi,oi,t,N) for mi in range(3) for oi in range(2) for t in TYP]
    t0=time.time(); res={}
    with Pool(2) as p:
        for k,(key,out) in enumerate(p.imap_unordered(job,jobs)):
            res["|".join(map(str,key))]=out
            if k%5==0: print(k,len(jobs),round(time.time()-t0),flush=True)
    json.dump(res,open("../results/decl7.json","w"),ensure_ascii=False); print("done",round(time.time()-t0),flush=True)
