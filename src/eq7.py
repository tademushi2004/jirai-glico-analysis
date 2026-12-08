import numpy as np, sys, hidden7
from scipy.optimize import linprog
n=hidden7.n; U=hidden7.U; D=hidden7.DISJ
def eq(W):
    c=np.zeros(n+1); c[-1]=-1
    r=linprog(c,A_ub=np.hstack([-W.T,np.ones((n,1))]),b_ub=np.zeros(n),A_eq=[[1]*n+[0]],b_eq=[1],bounds=[(0,1)]*n+[(None,None)],method="highs")
    x=np.clip(r.x[:n],0,None); return x/x.sum()
W=np.load(sys.argv[1]); x=eq(W); print("均衡値",round(-linprog(np.r_[np.zeros(n),-1]*0+np.r_[np.zeros(n),-1],A_ub=np.hstack([-W.T,np.ones((n,1))]),b_ub=np.zeros(n),A_eq=[[1]*n+[0]],b_eq=[1],bounds=[(0,1)]*n+[(None,None)],method="highs").fun,3))
for k in np.argsort(-x)[:8]:
    if x[k]>0.005: print(U[k],round(x[k],3))
avg=[np.mean([W[a,c] for c in range(n) if D[a,c]]) for a in range(n)]
print("平均勝率上位",[(U[k],round(avg[k],3)) for k in np.argsort(avg)[::-1][:6]])
print("{8,12,15}",round(avg[0],3),"{22,32,42}",round(avg[1],3),"順位",int((np.array(avg)>avg[1]).sum())+1)
if len(sys.argv)>2: np.save(sys.argv[2],0.8*x+0.2*np.ones(n)/n)
