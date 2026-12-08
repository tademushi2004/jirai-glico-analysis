"""B: 統計処理。(1)宣言の対差に両側検定+ホルム補正 (2)36x36勝率行列からの均衡・平均勝率のパラメトリック・ブートストラップ"""
import numpy as np, json
from scipy.stats import norm
from scipy.optimize import linprog
import hidden7
out={}
# ---- (1) 宣言 ----
r=json.load(open("../results/decl7.json")); MATO=["{22,32,42}","{10,20,30}","{13,23,33}"]; OPP=["{8,12,15}","{19,29,39}"]
TYP=["L0","L1","L2","L0盲点","L2盲点"]; DN=["42と45","36と42","20と30"]
cells=[]
for mi in range(3):
  for oi in range(2):
    for t in TYP:
      for d in DN:
        m,diff,se=r[f"{mi}|{oi}|{t}"][d]
        cells.append(dict(mato=MATO[mi],kuki=OPP[oi],type=t,decl=d,diff=diff,se=se))
tested=[c for c in cells if c["se"]>0]
for c in tested: c["p"]=float(2*norm.sf(abs(c["diff"]/c["se"])))
ps=np.array([c["p"] for c in tested]); order=np.argsort(ps); m=len(ps); holm=np.zeros(m)
run=0
for k,i in enumerate(order):
    run=max(run,min(1,(m-k)*ps[i])); holm[i]=run
for c,h in zip(tested,holm): c["p_holm"]=float(h)
naive=[c for c in tested if c["p"]<0.05]; sig=[c for c in tested if c["p_holm"]<0.05]
print(f"宣言: 全{len(cells)}セル, うち受け手が宣言を無視(差が厳密に0)={len(cells)-len(tested)}, 検定対象={len(tested)}")
print(f"  補正なしでp<0.05: {len(naive)}セル (効果ゼロでも偶然で約{0.05*len(tested):.1f}セルは出る)")
for c in sorted(naive,key=lambda c:c["p"]): print(f"   {c['mato']} vs {c['kuki']} {c['type']} 「{c['decl']}」 差{c['diff']:+.3f} 95%CI±{1.96*c['se']:.3f} p={c['p']:.4f} ホルム補正後p={c['p_holm']:.3f}")
print(f"  ホルム補正後にp<0.05: {len(sig)}セル")
allm=np.mean([c["diff"] for c in tested]); allse=np.sqrt(np.sum([c["se"]**2 for c in tested]))/len(tested)
print(f"  検定対象の平均差 {allm:+.4f} 95%CI ±{1.96*allse:.4f}（セル間の相関は無視した概算）")
out["decl"]=dict(n_cells=len(cells),n_tested=len(tested),naive=naive,n_sig_holm=len(sig),mean=allm,ci=1.96*allse)
# ---- (2) ブートストラップ ----
U=hidden7.U; D=hidden7.DISJ; n=len(U); rng=np.random.default_rng(0); B=1000; NG=600
def eq(W):
    c=np.zeros(n+1); c[-1]=-1
    rr=linprog(c,A_ub=np.hstack([-W.T,np.ones((n,1))]),b_ub=np.zeros(n),A_eq=[[1]*n+[0]],b_eq=[1],bounds=[(0,1)]*n+[(None,None)],method="highs")
    x=np.clip(rr.x[:n],0,None); return x/x.sum()
iu=[(i,j) for i in range(n) for j in range(i+1,n) if D[i,j]]
for tag in ["r1","r2"]:
    W0=np.load(f"W7_{tag}.npy"); supp=np.zeros(n); wsum=np.zeros(n); avgs=[]
    for b in range(B):
        W=np.full((n,n),.5)
        for i,j in iu:
            w=rng.binomial(NG,W0[i,j])/NG; W[i,j]=w; W[j,i]=1-w
        x=eq(W); supp+=(x>0.01); wsum+=x
        avgs.append([np.mean([W[a,c] for c in range(n) if D[a,c]]) for a in range(n)])
    avgs=np.array(avgs); a0=np.array([np.mean([W0[a,c] for c in range(n) if D[a,c]]) for a in range(n)])
    print(f"\n均衡のブートストラップ({tag}, {B}回): 均衡に入った割合(重み>1%)の上位")
    top=np.argsort(-supp)[:10]
    for k in top: print(f"   {U[k]} {supp[k]/B:.2f}  平均重み{wsum[k]/B:.2f}")
    lo,hi=np.percentile(avgs,[2.5,97.5],axis=0)
    rank1=np.bincount(avgs.argmax(1),minlength=n)/B
    print("  平均勝率1位になった割合:",[(U[k],round(rank1[k],2)) for k in np.argsort(-rank1)[:5]])
    out[tag]=dict(support={str(U[k]):float(supp[k]/B) for k in range(n)},weight={str(U[k]):float(wsum[k]/B) for k in range(n)},
                  avg=a0.tolist(),avg_lo=lo.tolist(),avg_hi=hi.tolist(),rank1={str(U[k]):float(rank1[k]) for k in range(n)})
    print("  {22,32,42}の平均勝率",round(a0[1],3),"95%CI",round(lo[1],3),"-",round(hi[1],3),"| {8,12,15}",round(a0[0],3),round(lo[0],3),"-",round(hi[0],3))
json.dump(out,open("../results/expB7.json","w"),ensure_ascii=False,indent=1,default=float)
