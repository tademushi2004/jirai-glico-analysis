"""互いに {13,23,33} を置いた対称な局面での、最適な出し方と勝率（全公開）。記事4章「自分の手が絞られたら」の被弾の落差。"""
import numpy as np
import analysis19_v5 as A
np.set_printoptions(precision=3,suppress=True)
A.MA=(13,23,33); A.MB=(13,23,33)
T=A.Tab("same")
print("root",round(T.root,4))
for pa,pb in [(0,0),(12,12),(18,18),(21,21),(24,24),(27,27),(30,30),(30,27),(27,30),(36,36),(39,39),(40,40),(42,42)]:
    a=T.analyse(7,7,pa,pb); M,X,Y,d=T.matrix(7,7,pa,pb)
    print(pa,pb,"A勝率",round(a['value'],3),"A出し方",a['kuki'],"B",a['mato'])
    if (pa,pb) in [(30,30),(27,27)]: print(M)
