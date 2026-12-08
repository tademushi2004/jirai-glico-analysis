"""片方が地雷を気にせず固定の割合（40:40:20 や 1/3ずつ）で出し続け、相手が最善で迎え撃つときの勝率（全公開）。記事4章「自分の手が絞られたら」の7%。"""
from fixed_strategy import solveF
from hands5 import solve5
import numpy as np
for MA,MB in [((13,23,33),(13,23,33)),((10,20,30),(19,29,39)),((22,32,42),(8,12,15))]:
    for nm,p in [("40/40/20(地雷を気にしない)",(.4,.4,.2)),("1/3ずつ",(1/3,1/3,1/3))]:
        V,r=solveF(MA,MB,p)
        print(MA,MB,nm,"Aの勝率(Bは最善で迎え撃つ)",round(r,3),flush=True)
    V,r,_=solve5(MA,MB); print("  最適同士",round(r,3))
