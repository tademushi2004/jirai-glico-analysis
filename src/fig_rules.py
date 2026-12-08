"""記事の図1（ルールの図）。"""
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
for f in fm.findSystemFonts():
    if "NotoSansCJK-Regular" in f or "NotoSansCJK-Bold" in f: fm.fontManager.addfont(f)
plt.rcParams["font.family"]="Noto Sans CJK JP"
O="#f06a35"; B="#2b78e0"; G="#b8b8b0"
fig,ax=plt.subplots(figsize=(17.5,6),dpi=100)
ax.set_xlim(-1,47.5); ax.set_ylim(-4.6,4.6); ax.axis("off")
ax.text(-1,4.3,"グー +3 ／ チョキ +6 ／ パー +6（勝った手の歩幅だけ進み、必ず進む）　　相手の地雷を踏むと10段戻る（連鎖あり）",fontsize=17,va="center")
ax.plot([0,46],[0,0],color=G,lw=4,zorder=1)
for i in range(47):
    ax.plot([i,i],[-.18 if i%10 else -.3,.18 if i%10 else .3],color=G,lw=1.5)
for v in (0,10,20,30,40,46): ax.text(v,-0.9,str(v),ha="center",va="center",fontsize=17,color="#444")
ax.text(46.6,1.55,"ゴール",fontsize=17,color="#555",va="center")
ax.text(32,2.9,"地雷 {22, 32, 42}",ha="center",fontsize=17,color=O)
for m in (22,32,42):
    ax.plot(m,0,marker="X",color=O,ms=28,zorder=3); ax.text(m,1.15,str(m),ha="center",fontsize=19,color=O,fontweight="bold")
ax.plot(39,0,"o",color=B,ms=26,zorder=4)
ax.text(39,-1.75,"プレイヤー（39段）",ha="center",fontsize=17,color=B)
ax.annotate("",xy=(42.0,2.1),xytext=(39.2,2.1),arrowprops=dict(arrowstyle="-|>",color=B,lw=3))
ax.text(40.5,2.65,"グーで勝つと +3",ha="center",fontsize=17,color=B)
for a,b in ((41.6,32.4),(31.6,22.4),(21.6,12.2)):
    ax.annotate("",xy=(b,-3.1),xytext=(a,-3.1),arrowprops=dict(arrowstyle="-|>",color=O,lw=3))
    ax.text((a+b)/2,-3.6,"被弾 -10",ha="center",fontsize=16,color=O)
ax.text(12,-4.4,"連鎖して12段へ（地雷は踏むたびに消える）",fontsize=17,color=O,va="center")
fig.savefig("../results/figures/20261125_Jirai_Glico-01_image.png",bbox_inches="tight",facecolor="white")
