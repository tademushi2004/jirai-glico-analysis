"""第19ターン（椚39段・真兎27段）で、チョキのあいこが続いたときの椚の勝率と最適な出し方（全公開の厳密解）。記事5章。"""
import numpy as np
import analysis19_v5 as A
from hands5 import kof
T=A.Tab("same")
np.set_printoptions(precision=3,suppress=True)
M,X,Y,d=T.matrix(4,7,39,27)
print("t=0 M\n",M); v,x,y=A.mix_value(M); print("v",round(v,3),"椚",x,"真兎",y)
for h,nm in [(1,"チョキ"),(0,"グー"),(2,"パー")]:
    for t in range(1,5):
        k=kof(t,h)
        M,X,Y,d=T.matrix(4,7,39,27,0,k)
        v,x,y=A.mix_value(M)
        print(nm,"x",t,"回 値",round(v,3),"椚",x,"真兎",y,"diag",np.round(d,3))
print("X",X,"Y",Y)
