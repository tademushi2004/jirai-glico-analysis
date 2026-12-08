"""新ルール(同じ手のあいこ)の全公開価値表を、ペアごとに tab7/V_i_j.npy (float16, shape 8,8,13,46,46,2) で保存。"""
import numpy as np, json, itertools, time, os
from multiprocessing import Pool
import hands5
U=[tuple(u) for u in json.load(open("U36.json"))]
def job(ij):
    i,j=ij
    f=f"tab7/V_{i}_{j}.npy"
    if os.path.exists(f): return i,j,float(np.load(f"tab7/r_{i}_{j}.npy")),0
    V,root,w=hands5.solve5(U[i],U[j])
    np.save(f,V.astype(np.float16)); np.save(f"tab7/r_{i}_{j}.npy",np.float64(root))
    return i,j,root,w
if __name__=="__main__":
    S=[set(u) for u in U]
    pairs=[(i,j) for i,j in itertools.combinations(range(len(U)),2) if not S[i]&S[j]]
    print("ペア数",len(pairs),flush=True); t=time.time()
    with Pool(2) as p:
        for k,_ in enumerate(p.imap_unordered(job,pairs)):
            if k%20==0: print(k,round(time.time()-t),"s",flush=True)
    print("done",round(time.time()-t),"s",flush=True)
