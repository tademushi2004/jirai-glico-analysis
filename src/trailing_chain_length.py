"""先行する側の連鎖の長さ（30だけ／30→20／30→20→10）別に、追う側の各手の勝率を出す。記事4章（折りたたみ）。"""
import numpy as np
import analysis19_v5 as A
np.set_printoptions(precision=3,suppress=True)
for name,mB in [("単発30",(30,1,2)),("2連鎖30-20",(30,20,1)),("3連鎖30-20-10",(30,20,10))]:
    A.MA=(4,5,7); A.MB=mB
    T=A.Tab("same")
    a=T.analyse(0,7,27,39); M,X,Y,d=T.matrix(0,7,27,39)
    print(name,"A勝率",round(a['value'],3),"A",a['kuki'],"B",a['mato']); print(M)
    # B repeats choki: A's best single-step vs チョキ and tie-chain values
    from hands5 import kof
    print("  vs Bチョキ: Aのグー/チョキ/パー", np.round(M[:,1],3))
