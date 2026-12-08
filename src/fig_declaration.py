"""記事の図3（宣言の効果）。"""
import json, numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
from scipy.stats import norm
for f in fm.findSystemFonts():
    if "NotoSansCJK" in f: fm.fontManager.addfont(f)
plt.rcParams["font.family"]="Noto Sans CJK JP"
INK="#0b0b0b"; SUB="#52514e"; GRID="#e5e4e0"; BLUE="#2a78d6"; ORG="#eb6834"; GRAY="#b9b8b2"
r=json.load(open("../results/decl7.json")); cells=[]
for k,v in r.items():
    for d,(m,diff,se) in v.items():
        if d!="なし" and se>0: cells.append((diff*100,se*100))
cells.sort()
d=np.array([c[0] for c in cells]); se=np.array([c[1] for c in cells]); p=2*norm.sf(abs(d/se))
y=np.arange(len(d)); col=[ORG if pp<0.05 else GRAY for pp in p]
fig,ax=plt.subplots(figsize=(7.5,6.2))
ax.hlines(y,d-1.96*se,d+1.96*se,colors=col,lw=1.6); ax.scatter(d,y,c=col,s=22,zorder=3)
ax.axvline(0,color=SUB,lw=1); ax.set_yticks([]); ax.set_ylim(-1,len(d))
ax.set_xlabel("宣言なしとの勝率の差（%分）。線は誤差の幅",color=SUB)
for s in ("top","right","left"): ax.spines[s].set_visible(False)
ax.xaxis.grid(True,color=GRID); ax.set_axisbelow(True)
ax.set_title(f"宣言の効果（{len(d)}通り）。橙は補正なしで偶然とは言いにくい4通り",loc="left",fontsize=11,color=INK)
ax.text(0.98,0.04,f"平均 {d.mean():+.2f}%分",transform=ax.transAxes,ha="right",color=INK,fontsize=10)
fig.savefig("../results/figures/20261125_Jirai_Glico-03_image.png",dpi=160,bbox_inches="tight",facecolor="white")
print(len(d),(p<0.05).sum(),d.min(),d.max())
