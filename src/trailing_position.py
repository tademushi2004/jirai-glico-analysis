"""追う側の位置を変えたときの勝率（27段と28段の比較など）。27は3の倍数で引き金の3段手前。記事4章（折りたたみ）。"""
import numpy as np
import analysis19_v5 as A
np.set_printoptions(precision=3,suppress=True)
A.MA=(1,2,4); A.MB=(10,20,30)
T=A.Tab("same")
print("B(先行)=39, Bの連鎖{10,20,30}, A(後ろ)の位置別: A勝率 / Aの出し方 / Bの出し方")
for pa in (21,24,25,26,27,28,29,30,31,32,33,34,35):
    a=T.analyse(0,7,pa,39); print(pa, pa%3, round(a['value'],3), a['kuki'], a['mato'])
print("B=36")
for pa in (24,25,26,27,28,29,30):
    a=T.analyse(0,7,pa,36); print(pa, pa%3, round(a['value'],3), a['kuki'], a['mato'])
