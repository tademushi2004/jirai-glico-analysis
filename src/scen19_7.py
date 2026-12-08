"""原作 第19ターン再現: 椚(P0,{8,12,15}) 39段, 真兎(P1,{22,32,42}) 27段。椚の8,12は爆発済み(15は残りミス公開済み)、真兎の地雷は無傷。
椚の信念のタイプ(宣言「42と45」への受け止め方)を変えて、椚の勝率・最初の手・42を踏む確率を比べる。"""
import numpy as np, sys, hidden7
from hidden7 import U, n, DISJ, Game
KU, MA = 0, 1
base=[h for h in range(n) if DISJ[KU,h] and 39 not in U[h] and 27 not in U[h]]   # 椚が39・真兎が27に無事止まった
def kuki_types(eps):
    T={}
    T["L0 宣言を無視"]=(np.array([h in base for h in range(n)]),np.ones(n))
    lit=[h for h in base if 42 in U[h] and 45 in U[h]]                       # 宣言を文字通り信じる
    T["L1 宣言を信じる"]=(np.array([h in lit for h in range(n)]),np.ones(n))
    no42=[h for h in base if 42 not in U[h]]                                 # 「宣言は真兎に不利だから42は安全」
    pr=np.ones(n); pr[MA]=eps
    T[f"L2 42は安全(真の配置への疑い{eps})"]=(np.array([h in no42 or h==MA for h in range(n)]),pr)
    T["全知(椚が真の配置を知る)"]=(np.array([h==MA for h in range(n)]),np.ones(n))
    return T
def make(rng,cons,pr,blind=False):
    g=Game(KU,MA,priorA=pr,priorB=None,rng=rng,consA=cons,blind=(blind,False))
    g.pos=[39,27]; g.mask=[4,7]; g.expl=[set(),{8,12}]; g.started=True; g.f0=0; g.t=0
    g.alive[1]=np.array([U[h]==U[KU] for h in range(n)])    # 真兎は椚の配置を完全に把握(8,12爆発・15ミス)
    return g
if __name__=="__main__":
    N=int(sys.argv[1]); eps=float(sys.argv[2]) if len(sys.argv)>2 else 0.05
    BL=len(sys.argv)>3 and sys.argv[3]=="blind"
    for name,(cons,pr) in kuki_types(eps).items():
        rng=np.random.default_rng(7); w=0; hit42=0; T=[]
        g0=make(rng,cons,pr,BL); x=g0.strategy(0)
        for _ in range(N):
            g=make(rng,cons,pr,BL); g.log=[]; r=g.play(); w+= (r==0); T.append(g.nturn)
            first=[e for e in g.log if e[1]==0]
            if first and 42 in first[0][3]: hit42+=1
        print(f"{'盲点 ' if BL else ''}{name:28s} 椚勝率 {w/N:.3f}  最初の椚の手 グー{x[0]:.2f} チョキ{x[1]:.2f} パー{x[2]:.2f}  最初の椚の着地で42被弾 {hit42/N:.2f}  平均{np.mean(T):.1f}ターン",flush=True)
