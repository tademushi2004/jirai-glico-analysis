"""椚39段のとき、真兎（または椚）の位置を変えると、連鎖あり／なしで椚の勝率がどう変わるか（全公開の厳密解）。記事5章の「にじり寄り」の表。"""
import numpy as np
import analysis19_v5 as A
T=A.Tab("same")
np.set_printoptions(precision=2,suppress=True)
print("椚39, 真兎の位置別: 連鎖あり 椚勝率 / 椚mix / 真兎mix || 地雷なし 椚勝率")
for pb in (15,21,24,27,30,33,36,38,40,42,43):
    a1=T.analyse(4,7,39,pb); a0=T.analyse(4,0,39,pb)
    print(pb, round(a1['value'],3), a1['kuki'], a1['mato'], "||", round(a0['value'],3), a0['kuki'])
print("椚の位置別 (真兎27)")
for pa in (33,36,38,39,40,41,43,44):
    a1=T.analyse(4,7,pa,27); a0=T.analyse(4,0,pa,27)
    print(pa, round(a1['value'],3), a1['kuki'], a1['mato'], "||", round(a0['value'],3), a0['kuki'])
# one-step vs fixed choki
M,X,Y,d=T.matrix(4,7,39,27)
print(M)
mix=np.array([.221,.779,0])
print("椚の各手の勝率(真兎最善mix相手):", M@mix)
print("椚チョキ固定に対する真兎の各手(椚勝率):", M[1,:])
