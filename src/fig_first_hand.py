"""記事の図4（第19ターン、椚の最初の手ごとの勝率）。"""
import json, numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
for f in fm.findSystemFonts():
    if "NotoSansCJK" in f: fm.fontManager.addfont(f)
plt.rcParams["font.family"]="Noto Sans CJK JP"
INK="#0b0b0b"; SUB="#52514e"; GRID="#e5e4e0"; C=["#eb6834","#2a78d6","#4aa36c"]
A=json.load(open("../results/expA7.json"))
keys=[("全知（真兎の配置を知る）","真兎の配置を\n知っている"),("L0 宣言を無視","配置を知らない\n（宣言を無視）"),("L2 42は安全と読む（原作の推理）","配置を知らない\n（42は安全と読む）")]
fig,ax=plt.subplots(figsize=(7.5,4.6)); w=0.26
for j,(h,c) in enumerate(zip(["グー","チョキ","パー"],C)):
    xs=np.arange(3)+(j-1)*w
    v=[A[k]["win"][j]*100 for k,_ in keys]; e=[A[k]["ci"][j]*100 for k,_ in keys]
    ax.bar(xs,v,w*0.92,color=c,label=h,yerr=e,error_kw=dict(ecolor=SUB,lw=1,capsize=3))
    for x,val in zip(xs,v): ax.text(x,val-1.2,f"{val:.0f}",ha="center",va="top",fontsize=9,color="white")
ax.set_xticks(range(3)); ax.set_xticklabels([l for _,l in keys],fontsize=10,color=INK)
ax.set_ylim(0,65); ax.set_ylabel("椚の勝率（%）\n最初の1手を固定",color=SUB)
for s in ("top","right"): ax.spines[s].set_visible(False)
ax.yaxis.grid(True,color=GRID); ax.set_axisbelow(True)
ax.legend(title="最初に出す手",frameon=False,loc="upper right",fontsize=9,title_fontsize=9)
ax.set_title("第19ターン、椚の最初の手ごとの勝率（300戦、棒の先は誤差の幅）",loc="left",fontsize=11,color=INK)
fig.savefig("../results/figures/20261125_Jirai_Glico-04_image.png",dpi=160,bbox_inches="tight",facecolor="white")
