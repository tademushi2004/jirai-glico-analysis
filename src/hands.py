"""手の選択を最適化したモデル（全地雷が両者に公開されている場合）。

状態 (pa, pb) ごとに 3x3 のゼロ和行列ゲームを解く価値反復。
  行 a = Aの手, 列 b = Bの手 (0=グー, 1=チョキ, 2=パー), グー>チョキ>パー>グー
  Aが勝つ(b==(a+1)%3): Aが step[a] 進む（相手の地雷で10段戻る、連鎖あり）
  Bが勝つ: Bが step[b] 進む
  あいこ: 状態不変（あいこ5連続ルールは無視）
値 = Aが勝つ確率。地雷は公開済み・自分の地雷は無害・1段1地雷・詰み配置は別途除外。
"""
import itertools
import numpy as np

GOAL = 46
STEP = [3, 6, 6]
_COMB2 = list(itertools.combinations(range(3), 2))


def val3(M):
    """M: (n,3,3) 行プレイヤー最大化の行列ゲームの価値をバッチで計算。"""
    n = M.shape[0]
    best = M.min(axis=2).max(axis=1)  # 純粋戦略
    # 2x2 サポート
    for S in _COMB2:
        for T in _COMB2:
            A = np.zeros((n, 3, 3))
            for r, j in enumerate(T):
                A[:, r, 0] = M[:, S[0], j]
                A[:, r, 1] = M[:, S[1], j]
                A[:, r, 2] = -1.0
            A[:, 2, 0] = 1.0
            A[:, 2, 1] = 1.0
            rhs = np.zeros((n, 3)); rhs[:, 2] = 1.0
            det = np.linalg.det(A)
            bad = np.abs(det) < 1e-10
            A[bad] = np.eye(3)
            sol = np.linalg.solve(A, rhs[:, :, None])[:, :, 0]
            x0, x1, v = sol[:, 0], sol[:, 1], sol[:, 2]
            colv = x0[:, None] * M[:, S[0], :] + x1[:, None] * M[:, S[1], :]
            ok = (~bad) & (x0 >= -1e-9) & (x1 >= -1e-9) & (colv >= v[:, None] - 1e-9).all(axis=1)
            best = np.where(ok, np.maximum(best, v), best)
    # 3x3 サポート
    A = np.zeros((n, 4, 4))
    for j in range(3):
        A[:, j, :3] = M[:, :, j]
        A[:, j, 3] = -1.0
    A[:, 3, :3] = 1.0
    rhs = np.zeros((n, 4)); rhs[:, 3] = 1.0
    det = np.linalg.det(A)
    bad = np.abs(det) < 1e-10
    A[bad] = np.eye(4)
    sol = np.linalg.solve(A, rhs[:, :, None])[:, :, 0]
    x, v = sol[:, :3], sol[:, 3]
    ok = (~bad) & (x >= -1e-9).all(axis=1)
    best = np.where(ok, np.maximum(best, v), best)
    return best


def landing(mines):
    """着地点p(0..51) -> 確定位置（相手の地雷 mines で止まれば10段戻る、連鎖、10以下はスタート）"""
    out = np.zeros(GOAL + 6, dtype=int)
    for p in range(GOAL + 6):
        q = p
        while q < GOAL and q in mines:
            q = q - 10 if q > 10 else 0
        out[p] = min(q, GOAL)
    return out


def solve_pair(MA, MB, tol=1e-10, max_it=3000, return_all=False):
    """Aの地雷MA, Bの地雷MB（相手の歩行者だけに効く）。Aの勝率 V[0,0] を返す。"""
    RA = landing(set(MB))   # Aの歩行者に効くのはBの地雷
    RB = landing(set(MA))
    pa = np.arange(GOAL)
    na = [RA[pa + STEP[a]] for a in range(3)]
    nb = [RB[pa + STEP[b]] for b in range(3)]
    V = np.full((GOAL, GOAL), 0.5)
    for it in range(max_it):
        Ve = np.ones((GOAL + 1, GOAL)); Ve[:GOAL] = V          # Aゴール=1
        Vf = np.zeros((GOAL, GOAL + 1)); Vf[:, :GOAL] = V      # Bゴール=0
        M = np.empty((GOAL, GOAL, 3, 3))
        for a in range(3):
            M[:, :, a, (a + 1) % 3] = Ve[na[a]]                 # Aが手aで勝つ
            M[:, :, (a + 1) % 3, a] = Vf[:, nb[a]]              # Bが手aで勝つ: a=bの手, 行=(b+1)%3
            M[:, :, a, a] = V
        Vn = val3(M.reshape(-1, 3, 3)).reshape(GOAL, GOAL)
        d = np.abs(Vn - V).max()
        V = Vn
        if d < tol:
            break
    return (V, it) if return_all else V[0, 0]


if __name__ == "__main__":
    # 検証1: 行列ゲームの価値を線形計画と比較
    from scipy.optimize import linprog
    rng = np.random.default_rng(0)
    Ms = rng.random((300, 3, 3))
    Ms[:100] = np.round(Ms[:100], 1)
    v1 = val3(Ms)
    v2 = []
    for M in Ms:
        c = np.array([0, 0, 0, -1.0])
        A_ub = np.hstack([-M.T, np.ones((3, 1))])
        r = linprog(c, A_ub=A_ub, b_ub=np.zeros(3), A_eq=[[1, 1, 1, 0]], b_eq=[1],
                    bounds=[(0, None)] * 3 + [(None, None)], method="highs")
        v2.append(r.x[3])
    print("val3 vs LP 最大誤差:", np.abs(v1 - np.array(v2)).max())
    # 検証2: 手が固定(一様ランダム)の解析値と近い値になるか→手の最適化で値が動く
    import time
    t = time.time()
    V, it = solve_pair((22, 32, 42), (8, 12, 15), return_all=True)
    print("真兎{22,32,42} vs 椚{8,12,15}: 手最適の勝率", V[0, 0], "反復", it, "時間", time.time() - t)
    V2 = solve_pair((8, 12, 15), (22, 32, 42))
    print("入れ替え:", V2, " 和 =", V[0, 0] + V2)
