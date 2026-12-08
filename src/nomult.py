"""3の倍数の段に地雷がない配置の、全公開での勝率（約15%）。記事4章「絶対に避けたい置き方」。"""
import numpy as np, hands5, itertools, json
probes=[(10,20,30),(13,23,33),(22,32,42),(19,29,39)]
cands=[(10,22,34),(8,17,26),(14,25,37),(16,28,40),(7,19,31)]
for c in cands:
    assert all(x%3 for x in c)
    r=[]
    for p in probes:
        V,root,w=hands5.solve5(c,p); r.append(root)
    print(c,[round(x,3) for x in r],round(np.mean(r),3),flush=True)
# 3の倍数を含む構造の違う配置(参考)
for c in [(5,6,15),(22,32,45)]:
    r=[hands5.solve5(c,p)[1] for p in probes]; print(c,[round(x,3) for x in r],round(np.mean(r),3),flush=True)
