"""地雷がない局面の最適な手の割合（全公開の厳密解）。記事4章「手の出し方の基本」の数字（0〜30段で グー40%・チョキ40%・パー20% など）を出す。"""
import numpy as np
import analysis19_v5 as A
T=A.Tab("same")
print("root",T.root)
for pa,pb in [(0,0),(10,10),(20,20),(30,30),(39,27),(27,39),(40,40),(43,43),(30,20),(20,30),(15,0),(0,15),(41,41),(44,44)]:
    a=T.analyse(0,0,pa,pb)
    print(pa,pb,"勝率",round(a['value'],3),"A mix",np.round(a['kuki'],3),"B mix",np.round(a['mato'],3))
