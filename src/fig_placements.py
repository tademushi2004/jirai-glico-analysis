"""記事の図2（候補36配置の平均勝率）。"""
import numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
import hidden7
for f in fm.findSystemFonts():
    if "NotoSansCJK" in f: fm.fontManager.addfont(f)
plt.rcParams["font.family"]="Noto Sans CJK JP"
INK="#0b0b0b"; SUB="#52514e"; GRID="#e5e4e0"; BLUE="#2a78d6"; ORG="#eb6834"; GRAY="#b9b8b2"
U=hidden7.U; D=hidden7.DISJ; n=len(U)
W=(np.load('W7_r1.npy')+np.load('W7_r2.npy'))/2
avg=np.array([np.mean([W[a,c] for c in range(n) if D[a,c]]) for a in range(n)])
o=np.argsort(avg)  # ascending so best on top
ORIG={(8,12,15),(22,32,42)}
def col(k):
    if tuple(U[k]) in ORIG: return ORG
    return BLUE if sum(x%3==0 for x in U[k])==1 else GRAY
fig,ax=plt.subplots(figsize=(7.5,9))
y=np.arange(n)
ax.barh(y,avg[o]*100,color=[col(k) for k in o],height=0.7)
ax.set_yticks(y); ax.set_yticklabels(["{%d,%d,%d}"%tuple(U[k]) for k in o],fontsize=9,color=INK)
ax.axvline(50,color=SUB,lw=1,ls="--")
ax.set_xlim(20,65); ax.set_xlabel("平均勝率（%）。重ならない配置との総当たりの平均",color=SUB)
for yi,k in zip(y,o): ax.text(avg[k]*100+0.4,yi,f"{avg[k]*100:.1f}",va="center",fontsize=8,color=SUB)
for s in ("top","right"): ax.spines[s].set_visible(False)
ax.xaxis.grid(True,color=GRID); ax.set_axisbelow(True)
from matplotlib.patches import Patch
ax.legend(handles=[Patch(color=ORG,label="原作の2配置"),Patch(color=BLUE,label="3の倍数の段が1つだけ"),Patch(color=GRAY,label="3の倍数の段が2つ以上")],loc="lower right",frameon=False,fontsize=9)
ax.set_title("置き方の強さ（候補36配置の平均勝率）",loc="left",color=INK,fontsize=12)
fig.savefig("../results/figures/20261125_Jirai_Glico-02_image.png",dpi=160,bbox_inches="tight",facecolor="white")
