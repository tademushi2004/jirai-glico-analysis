import numpy as np, hidden7, json
from hidden7 import run,n,DISJ,U
out={}
pairs=[(0,1)]+[(i,j) for i,j in [(2,3),(4,5),(6,7),(8,9),(10,20),(12,24),(14,26)] if DISJ[i,j]]
for i,j in pairs:
    r=run(i,j,400,seed=3); out[f"{U[i]}|{U[j]}"]=r; print(U[i],U[j],{k:round(v,3) for k,v in r.items()},flush=True)
m=np.mean([v["turns"] for v in out.values()]); f=np.mean([v["fives"] for v in out.values()]); print("平均ターン",round(m,2),"あいこ5連続の回数/戦",round(f,3))
json.dump(out,open("../results/sim7.json","w"),ensure_ascii=False)
