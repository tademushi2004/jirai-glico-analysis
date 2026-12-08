import numpy as np, time, hidden7
from hidden7 import Game,n,U,ROOT
for (i,j) in [(10,20)]:
    if not hidden7.DISJ[i,j]: continue
    ci=np.array([k==j for k in range(n)]); cj=np.array([k==i for k in range(n)])
    rng=np.random.default_rng(1); N=5000; w=0; t=time.time()
    for _ in range(N):
        g=Game(i,j,rng=rng,consA=ci,consB=cj); w+= g.play()==0
    p=w/N; print((i,j),"sim",round(p,3),"±",round(1.96*np.sqrt(p*(1-p)/N),3),"exact",round(ROOT(i,j),3),round(time.time()-t),"s",flush=True)
