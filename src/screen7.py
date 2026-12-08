"""候補の拡張: 構造のある配置(等間隔など)とランダム配置を、強い4配置に対する全公開の厳密勝率でふるいにかける"""
import numpy as np, itertools, json, time
from multiprocessing import Pool
import hands4, hidden7
U=hidden7.U
probes=[(10,20,30),(13,23,33),(22,32,42),(19,29,39)]
pool=set()
for d,rng_,step in [(10,range(6,25),2),(9,range(8,28),3),(11,range(6,24),3),(12,range(6,22),3),(8,range(6,30),3)]:
    for a in rng_:
        if a%step==rng_[0]%step and a+2*d<=45: pool.add((a,a+d,a+2*d))
r=np.random.default_rng(5)
while len(pool)<60:
    s=tuple(sorted(r.choice(np.arange(8,45),3,replace=False)))
    if min(np.diff(s))>=7: pool.add(tuple(int(x) for x in s))
pool=[p for p in sorted(pool) if p not in U and p not in probes]
print(len(pool),"候補",flush=True)
def job(a):
    c,pr=a
    if set(c)&set(pr): return c,pr,None
    V,root=hands4.solve4(c,pr); return c,pr,root
if __name__=="__main__":
    jobs=[(c,p) for c in pool for p in probes]; t=time.time(); res={}
    with Pool(2) as p:
        for k,(c,pr,root) in enumerate(p.imap_unordered(job,jobs)):
            res[(c,pr)]=root
            if k%20==0: print(k,len(jobs),round(time.time()-t),flush=True)
    out=[]
    for c in pool:
        v=[res[(c,pr)] for pr in probes if res[(c,pr)] is not None]
        out.append((float(np.mean(v)),float(min(v)),len(v),c))
    out.sort(reverse=True); json.dump(out,open("../results/screen7.json","w"))
    for o in out[:25]: print(round(o[0],3),round(o[1],3),o[2],o[3])
