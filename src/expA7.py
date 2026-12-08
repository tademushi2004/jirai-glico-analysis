"""A: 第19ターン(椚39・真兎27、椚の残り地雷15、真兎無傷)を隠れ情報で。椚の最初のジャンケン1回だけ手を固定し、以後は通常。
同じ乱数列(CRN)で、手ごとの勝率と差の95%信頼区間。あわせて椚の頭の中での見込み勝率(信念平均の行列で、相手の最適混合に対する各手の値)。"""
import numpy as np, sys, json
from multiprocessing import Pool
import hidden7
from hidden7 import Game, U, n, DISJ
from hidden import valx
KU=0; MA=U.index((22,32,42))
base=[h for h in range(n) if DISJ[KU,h] and 39 not in U[h] and 27 not in U[h]]
def types():
    pr2=np.ones(n); pr2[MA]=0.1
    return {
     "全知（真兎の配置を知る）":(np.array([h==MA for h in range(n)]),np.ones(n),False),
     "L0 宣言を無視":(np.array([h in base for h in range(n)]),np.ones(n),False),
     "L1 宣言を信じる（42と45に地雷）":(np.array([h in base and 42 in U[h] and 45 in U[h] for h in range(n)]),np.ones(n),False),
     "L2 42は安全と読む（原作の推理）":(np.array([(h in base and 42 not in U[h]) or h==MA for h in range(n)]),pr2,False),
     "L2＋連鎖を数えない":(np.array([(h in base and 42 not in U[h]) or h==MA for h in range(n)]),pr2,True)}
class G(Game):
    force=None
    def draw(self,p):
        if p==0 and self.force is not None:
            h=self.force; self.force=None; self.rngs[0].random(); return h
        return super().draw(p)
def make(cons,pr,blind,seed,force=None):
    g=G(KU,MA,priorA=pr,priorB=None,consA=cons,blind=(blind,False),seed=seed)
    g.pos=[39,27]; g.mask=[4,7]; g.expl=[set(),{8,12}]; g.started=True; g.f0=0; g.t=0
    g.alive[1]=np.array([U[h]==U[KU] for h in range(n)]); g.force=force
    return g
def job(a):
    name,N=a; cons,pr,blind=types()[name]
    W=np.zeros((4,N))   # 0..2 固定, 3 = 通常(固定なし)
    for s in range(N):
        for f in range(4):
            g=make(cons,pr,blind,s,None if f==3 else f); W[f,s]=float(g.play()==0)
    g=make(cons,pr,blind,0); M=g.matrix(0); v,x=valx(M[None]); _,y=valx((-M.T)[None])
    believed=(M@y[0]).tolist()
    return name,W.mean(1).tolist(),W,believed,x[0].tolist()
if __name__=="__main__":
    N=int(sys.argv[1]); names=list(types()); out={}
    with Pool(2) as p:
        for name,mean,W,bel,mix in p.imap_unordered(job,[(nm,N) for nm in names]):
            se=lambda d: d.std(ddof=1)/np.sqrt(N)
            d_cg=W[1]-W[0]; d_pg=W[2]-W[0]
            out[name]=dict(win=mean,ci=[1.96*np.sqrt(m*(1-m)/N) for m in mean],
                           choki_minus_gu=[float(d_cg.mean()),float(1.96*se(d_cg))],pa_minus_gu=[float(d_pg.mean()),float(1.96*se(d_pg))],
                           believed=bel,kuki_mix=mix)
            print(name,"| 実際 グー%.3f チョキ%.3f パー%.3f 通常%.3f (±%.3f)"%(*mean,1.96*np.sqrt(.25/N)),
                  "| チョキ−グー %+.3f±%.3f"%tuple(out[name]["choki_minus_gu"]),
                  "| 椚の見込み グー%.2f チョキ%.2f パー%.2f"%tuple(bel),"| 椚の混合",[round(v,2) for v in mix],flush=True)
    json.dump(out,open("../results/expA7.json","w"),ensure_ascii=False,indent=1)
