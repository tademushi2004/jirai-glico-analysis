"""第19ターン（椚39段・真兎27段、椚の地雷は15だけ残り、真兎は無傷）の全公開の厳密分析（hands5 版）。
旧ルール(any)と原作どおり(same)を並べて出す。旧版は fig_data19.py（hands4 + tables5.npz）。

出す数字（記事4-2・4-3・5章で使うもの）
  - 結果ごとの椚の勝率、ゲームの価値、最適な混ぜ方、実質2x2
  - あいこの回数ごとの椚の勝率（同じ手が続いたとき）
  - 比較: 真兎の地雷が42だけ / 地雷なし
  - 真兎の位置を変えたとき（連鎖の持ち主が先行する場合）
  - Q1の分解表
"""
import sys
import numpy as np
from scipy.optimize import linprog
from hands5 import solve5, kof, GOAL

MA, MB = (8, 12, 15), (22, 32, 42)     # A=椚, B=真兎
NAMES = ["グー", "チョキ", "パー"]


def mix_value(M):
    """行プレイヤー最大化。(値, 行の混ぜ方, 列の混ぜ方)"""
    c = np.array([0, 0, 0, -1.0])
    r = linprog(c, A_ub=np.hstack([-M.T, np.ones((3, 1))]), b_ub=np.zeros(3), A_eq=[[1, 1, 1, 0]], b_eq=[1],
                bounds=[(0, None)] * 3 + [(None, None)], method="highs")
    x = r.x[:3]; v = r.x[3]
    r2 = linprog(np.array([0, 0, 0, 1.0]), A_ub=np.hstack([M, -np.ones((3, 1))]), b_ub=np.zeros(3), A_eq=[[1, 1, 1, 0]], b_eq=[1],
                 bounds=[(0, None)] * 3 + [(None, None)], method="highs")
    return v, x, r2.x[:3]


class Tab:
    def __init__(self, tie_rule):
        self.V, self.root, _ = solve5(MA, MB, tie_rule=tie_rule)
        self.rule = tie_rule
        from hands5 import _land_table
        self.QA, self.SA = _land_table(np.array(MB, dtype=np.int64))
        self.QB, self.SB = _land_table(np.array(MA, dtype=np.int64))

    def parts(self, sA, sB, pa, pb, f=0, k=0):
        """(X, Y, diag): 椚が各手で勝ったときの値 / 真兎が各手で勝ったときの値 / 手 a であいこのときの値"""
        V = self.V

        def vA(step):
            p = pa + step; q = self.QA[sB, p]; s2 = self.SA[sB, p]
            return 1.0 if q >= GOAL else V[sA, s2, 0, q, pb, 1 if q == pb else 0]

        def vB(step):
            p = pb + step; q = self.QB[sA, p]; s2 = self.SB[sA, p]
            return 0.0 if q >= GOAL else V[s2, sB, 0, pa, q, 0]
        X = [vA(3), vA(6), vA(6)]; Y = [vB(3), vB(6), vB(6)]
        # あいこ（手 a）: 続いている状態 k から、同じ手なら+1、違えば1に戻る
        diag = []
        for a in range(3):
            if k == 0:
                k2 = kof(1, a)
            else:
                t = (k - 1) // 3 + 1; h = (k - 1) % 3
                if self.rule == "same":
                    t2 = t + 1 if h == a else 1
                else:
                    t2 = t + 1
                k2 = kof(t2, a) if t2 < 5 else None
            if k2 is None:
                lead = pa > pb or (pa == pb and f == 0)
                diag.append(max(X[0], X[1]) if lead else min(Y[0], Y[1]))
            else:
                diag.append(V[sA, sB, k2, pa, pb, f])
        return X, Y, diag

    def matrix(self, sA, sB, pa, pb, f=0, k=0):
        X, Y, diag = self.parts(sA, sB, pa, pb, f, k)
        M = np.empty((3, 3))
        for c in range(3):
            M[c, (c + 1) % 3] = X[c]; M[(c + 1) % 3, c] = Y[c]; M[c, c] = diag[c]
        return M, X, Y, diag

    def analyse(self, sA, sB, pa, pb):
        M, X, Y, diag = self.matrix(sA, sB, pa, pb)
        v, x, y = mix_value(M)
        return dict(value=v, kuki=x, mato=y, X=X, Y=Y, diag=diag)


def show(rule):
    T = Tab(rule)
    V = T.V
    print(f"\n==================== {rule} ====================")
    print(f"原作の2配置 椚{{8,12,15}} vs 真兎{{22,32,42}}: 真兎の開始勝率 {1 - T.root:.4f} （椚 {T.root:.4f}）")
    a = T.analyse(4, 7, 39, 27)
    print(f"第19ターン 椚の勝率（ゲームの価値） {a['value']:.4f}   {V[4, 7, 0, 39, 27, 0]:.4f}(表)")
    print("  椚がグーで勝つ:", round(a["X"][0], 3), " チョキ/パーで勝つ:", round(a["X"][1], 3),
          " 真兎がグーで勝つ:", round(a["Y"][0], 3), " 真兎が6段で勝つ:", round(a["Y"][1], 3),
          " あいこ(手別):", [round(d, 3) for d in a["diag"]])
    print("  椚の混ぜ方 グー/チョキ/パー", np.round(a["kuki"], 3), " 真兎", np.round(a["mato"], 3))
    # あいこ回数ごと（同じ手が続いたとき）の椚の勝率
    print("  あいこが続いたときの椚の勝率（状態の値）:")
    for h in range(3):
        row = [V[4, 7, kof(t, h), 39, 27, 0] for t in range(1, 5)]
        print(f"    手{NAMES[h]}が t=1..4 回続いたあと:", np.round(row, 3))
    # 比較
    print("  比較（椚39・真兎27、椚の勝率）: 真兎の地雷 42だけ", round(V[4, 4, 0, 39, 27, 0], 4), " 地雷なし", round(V[4, 0, 0, 39, 27, 0], 4))
    for sB, nm in [(4, "42だけ"), (0, "なし")]:
        a2 = T.analyse(4, sB, 39, 27)
        print(f"    真兎の地雷{nm}: 椚の混ぜ方", np.round(a2["kuki"], 2), "真兎", np.round(a2["mato"], 2), "値", round(a2["value"], 4))
    # Q1の分解
    print("  Q1の分解（椚の勝率）: 原作", round(V[4, 7, 0, 39, 27, 0], 4), "/ リード15段のまま(39 vs 24)", round(V[4, 7, 0, 39, 24, 0], 4),
          "/ 真兎に15も踏ませた(真兎17段・椚の15は爆発済み)", round(V[0, 7, 0, 39, 17, 0], 4),
          "/ 真兎の地雷が42だけ", round(V[4, 4, 0, 39, 27, 0], 4), "/ 地雷なし", round(V[4, 0, 0, 39, 27, 0], 4))
    # 真兎の位置を変える
    print("  真兎の位置を変える（椚39、連鎖あり／地雷なし／真兎の手）:")
    for pb in (27, 33, 38, 40, 43):
        a1 = T.analyse(4, 7, 39, pb); a0 = T.analyse(4, 0, 39, pb)
        print(f"    真兎{pb}: 連鎖あり {a1['value']:.3f} 真兎 {np.round(a1['mato'], 2)} / 地雷なし {a0['value']:.3f}")
    return T


if __name__ == "__main__":
    for rule in ("any", "same"):
        show(rule)
