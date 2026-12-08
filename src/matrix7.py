"""36候補×36候補の勝率行列(隠れ情報・QMDP同士)。席を半々にして平均。prior(双方の相手への信念)を指定。"""
import numpy as np, itertools, json, sys, time, hidden7
from multiprocessing import Pool
n=hidden7.n
def load_prior(path):
    if path=="uniform": return np.ones(n)
    return np.load(path)
def job(a):
    i,j,N,pp=a; pr=load_prior(pp)
    h=N//2; w=0.0
    r0=hidden7.run(i,j,h,seed=10*i+j,priorA=pr,priorB=pr)       # i が P0
    r1=hidden7.run(j,i,h,seed=10*j+i+1000,priorA=pr,priorB=pr)  # j が P0
    return i,j,0.5*((1-r0["p1win"])+r1["p1win"])               # i の勝率
if __name__=="__main__":
    N=int(sys.argv[1]); pp=sys.argv[2]; out=sys.argv[3]
    pairs=[(i,j) for i,j in itertools.combinations(range(n),2) if hidden7.DISJ[i,j]]
    print("ペア",len(pairs),flush=True); t=time.time(); W=np.full((n,n),0.5)
    with Pool(2) as p:
        for k,(i,j,w) in enumerate(p.imap_unordered(job,[(i,j,N,pp) for i,j in pairs],chunksize=2)):
            W[i,j]=w; W[j,i]=1-w
            if k%50==0: print(k,round(time.time()-t),flush=True)
    np.save(out,W); print("done",round(time.time()-t),flush=True)
