"""追う側が27段・先行する側が39段で、先行する側の連鎖が3段先にあるとき。相手だけ連鎖／自分も連鎖／差が小さい場合の、追う側の勝率（全公開）。記事4章（折りたたみ）。"""
import numpy as np
import analysis19_v5 as A
from hands5 import kof
np.set_printoptions(precision=3,suppress=True)
def run(name,pa,pb,mA,mB):
    A.MA=mA; A.MB=mB
    T=A.Tab("same")
    a=T.analyse(7,7,pa,pb)
    M,X,Y,d=T.matrix(7,7,pa,pb)
    print(f"[{name}] A(後ろ){pa} B(先行){pb} Aの地雷{mA} Bの地雷{mB}: A勝率{a['value']:.3f} A出し方{a['kuki']} B出し方{a['mato']}")
    print(M)
run("S1 相手の連鎖だけ",27,39,(1,2,4),(10,20,30))
run("S2 お互いに連鎖",27,39,(22,32,42),(10,20,30))
run("S3 自分は42だけ",27,39,(1,2,42),(10,20,30))
run("S4 差が小さい(A33,B39)",33,39,(1,2,4),(16,26,36))
run("S5 差が小さい+互いに連鎖",33,39,(22,32,42),(16,26,36))
