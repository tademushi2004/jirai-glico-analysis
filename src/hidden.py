"""隠れ情報モデル（QMDP型の近似プレイヤー）

各プレイヤーは自分の地雷を知っているが、相手の地雷は踏むまで分からない。
- 相手の地雷の候補は、候補集合 U の中の「自分の配置と重ならない配置」
- 事前信念 prior（既定は一様）。観測で更新（ベイズ、尤度は0/1）:
    ・相手の地雷を踏んだ(=その段に相手の地雷がある)ことが公開される
    ・誰かが何事もなく止まった段には、(どちらの)地雷もない
    ・自分の地雷に止まると「ミス」で、その段に自分の地雷があると相手にバレる
- 手の選び方: 各仮説kについて「全地雷公開」の価値表 V_ik を使い、信念で平均した 3x3 の行列ゲームを解き、
  その混合戦略に従って手を出す（情報収集の価値は考えない近似）。
実際の勝敗は、真の配置(i,j)でモンテカルロ実行する。
"""
import numpy as np
from hands import landing, GOAL, STEP, _COMB2

U = [(8, 12, 15), (22, 32, 42), (10, 20, 30), (19, 29, 39), (5, 6, 15), (8, 9, 12),
     (13, 23, 33), (16, 26, 36), (36, 42, 45), (27, 42, 45)]
n = len(U)
R = np.array([landing(set(s)) for s in U])
MASK = np.zeros((GOAL + 1, n), dtype=bool)
for k, s in enumerate(U):
    for q in s:
        MASK[q, k] = True
OVER = np.array([[bool(set(U[a]) & set(U[b])) or a == b for b in range(n)] for a in range(n)])
_tab = None
_cache = {}


def OWN(a, b):
    """aの視点で、aの配置 vs 相手bの配置 の全公開価値表 V[t, pown, popp]"""
    global _tab
    if OVER[a, b]:
        return None
    if _tab is None:
        _tab = np.load("tables.npz")
    if (a, b) not in _cache:
        if a < b:
            _cache[(a, b)] = _tab[f"{a}_{b}"].astype(float)
        else:
            _cache[(a, b)] = 1.0 - _tab[f"{b}_{a}"].astype(float).transpose(0, 2, 1)
    return _cache[(a, b)]


def valx(M):
    """3x3行列ゲーム(行=最大化)の価値と行の最適混合戦略"""
    N = M.shape[0]
    ar = np.arange(N)
    rowmin = M.min(axis=2)
    ib = rowmin.argmax(axis=1)
    best = rowmin[ar, ib]
    x = np.zeros((N, 3)); x[ar, ib] = 1.0
    for S in _COMB2:
        for T in _COMB2:
            A = np.zeros((N, 3, 3))
            for r, j in enumerate(T):
                A[:, r, 0] = M[:, S[0], j]; A[:, r, 1] = M[:, S[1], j]; A[:, r, 2] = -1.0
            A[:, 2, 0] = 1.0; A[:, 2, 1] = 1.0
            rhs = np.zeros((N, 3)); rhs[:, 2] = 1.0
            bad = np.abs(np.linalg.det(A)) < 1e-10
            A[bad] = np.eye(3)
            sol = np.linalg.solve(A, rhs[:, :, None])[:, :, 0]
            x0, x1, v = sol[:, 0], sol[:, 1], sol[:, 2]
            colv = x0[:, None] * M[:, S[0], :] + x1[:, None] * M[:, S[1], :]
            ok = (~bad) & (x0 >= -1e-9) & (x1 >= -1e-9) & (colv >= v[:, None] - 1e-9).all(axis=1) & (v > best + 1e-12)
            best = np.where(ok, v, best)
            x[ok] = 0.0; x[ok, S[0]] = x0[ok]; x[ok, S[1]] = x1[ok]
    A = np.zeros((N, 4, 4))
    for j in range(3):
        A[:, j, :3] = M[:, :, j]; A[:, j, 3] = -1.0
    A[:, 3, :3] = 1.0
    rhs = np.zeros((N, 4)); rhs[:, 3] = 1.0
    bad = np.abs(np.linalg.det(A)) < 1e-10
    A[bad] = np.eye(4)
    sol = np.linalg.solve(A, rhs[:, :, None])[:, :, 0]
    xs, v = sol[:, :3], sol[:, 3]
    ok = (~bad) & (xs >= -1e-9).all(axis=1) & (v > best + 1e-12)
    best = np.where(ok, v, best)
    x[ok] = xs[ok]
    return best, x


def strategy(own, pown, popp, t, w, return_M=False):
    """信念wで平均した行列ゲームを解き、自分の手の混合戦略(N,3)を返す。"""
    N = len(pown)
    X = np.zeros((N, 3)); Y = np.zeros((N, 3)); Tie = np.zeros(N)
    tn = np.minimum(t + 1, 4)
    for k in range(n):
        wk = w[:, k]
        if not wk.any():
            continue
        Vk = OWN(own, k)
        for a in range(3):
            pn = R[k][pown + STEP[a]]
            X[:, a] += wk * np.where(pn >= GOAL, 1.0, Vk[0, pown, popp] * 0 + Vk[0, np.minimum(pn, GOAL - 1), popp])
            po = R[own][popp + STEP[a]]
            Y[:, a] += wk * np.where(po >= GOAL, 0.0, Vk[0, pown, np.minimum(po, GOAL - 1)])
        Tie += wk * Vk[tn, pown, popp]
    term = np.where(pown > popp, 1.0, np.where(pown < popp, 0.0, 0.5))
    Tie = np.where(t == 4, term, Tie)
    M = np.empty((N, 3, 3))
    for a in range(3):
        M[:, a, (a + 1) % 3] = X[:, a]
        M[:, (a + 1) % 3, a] = Y[:, a]
        M[:, a, a] = Tie
    _, x = valx(M)
    x = np.clip(x, 0, None)
    x = x / x.sum(axis=1, keepdims=True)
    return (x, M) if return_M else x


def _sample(x, rng):
    u = rng.random(len(x))[:, None]
    return (u > np.cumsum(x, axis=1)).sum(axis=1).clip(0, 2)


def _weights(prior, cons, valid):
    w = prior[None, :] * cons
    s = w.sum(axis=1)
    fb = s <= 0
    if fb.any():  # 仮説が全滅したら証拠を捨てて事前分布に戻す
        w[fb] = prior[None, :] * valid[None, :]
        s = w.sum(axis=1)
    return w / s[:, None]


def rollout(i, j, N, rng, priorA=None, priorB=None, consA0=None, consB0=None,
            mode="belief", tmax=400, exploitA=False, exploitB=False, stats=None):
    """真の配置 A=U[i], B=U[j] で N ゲーム。Aの勝率(引き分け0.5)を返す。
    mode: "belief"=信念つき最適化 / "uniform"=手は一様ランダム"""
    validA = ~OVER[i]; validB = ~OVER[j]
    pA = validA.astype(float) if priorA is None else priorA * validA
    pB = validB.astype(float) if priorB is None else priorB * validB
    consA = np.tile(validA & (np.ones(n, bool) if consA0 is None else consA0), (N, 1))
    consB = np.tile(validB & (np.ones(n, bool) if consB0 is None else consB0), (N, 1))
    pa = np.zeros(N, int); pb = np.zeros(N, int); t = np.zeros(N, int)
    res = np.full(N, np.nan)
    for _ in range(tmax):
        act = np.where(np.isnan(res))[0]
        if len(act) == 0:
            break
        if mode == "uniform":
            a = rng.integers(0, 3, len(act)); b = rng.integers(0, 3, len(act))
        else:
            wA = _weights(pA, consA[act], validA.astype(float))
            wB = _weights(pB, consB[act], validB.astype(float))
            xA, MA = strategy(i, pa[act], pb[act], t[act], wA, return_M=True)
            xB, MB = strategy(j, pb[act], pa[act], t[act], wB, return_M=True)
            a = _sample(xA, rng); b = _sample(xB, rng)
            # 搾取モード: 相手の(誤った信念に基づく)戦略を読んで、その最良応答(純粋戦略)を出す
            if exploitA:
                a = np.einsum("gab,gb->ga", MA, xB).argmax(axis=1)
            if exploitB:
                b = np.einsum("gab,gb->ga", MB, xA).argmax(axis=1)
        tie = a == b
        # あいこ
        ti = act[tie]
        t[ti] += 1
        end = ti[t[ti] >= 5]
        res[end] = np.where(pa[end] > pb[end], 1.0, np.where(pa[end] < pb[end], 0.0, 0.5))
        if stats is not None:
            stats["tie_end"] += len(end); stats["tie_end_Awin"] += int((res[end] == 1.0).sum())
        # 勝負あり
        mv = act[~tie]
        a_m = a[~tie]; b_m = b[~tie]
        Awin = ((b_m - a_m) % 3) == 1
        t[mv] = 0
        for moverA, own, opp in ((True, i, j), (False, j, i)):
            sel = mv[Awin] if moverA else mv[~Awin]
            hand = a_m[Awin] if moverA else b_m[~Awin]
            if len(sel) == 0:
                continue
            pos = (pa if moverA else pb)[sel] + np.array(STEP)[hand]
            pend = np.ones(len(sel), bool)
            for _c in range(6):
                if not pend.any():
                    break
                idx = np.where(pend)[0]
                g = sel[idx]; q = pos[idx]
                goal = q >= GOAL
                if goal.any():
                    res[g[goal]] = 1.0 if moverA else 0.0
                    pend[idx[goal]] = False
                live = ~goal
                g = g[live]; q = q[live]; idx = idx[live]
                if len(g) == 0:
                    break
                hit = MASK[q, opp]; own_m = MASK[q, own]
                if stats is not None:
                    np.add.at(stats["hitA" if moverA else "hitB"], q[hit], 1)
                m = MASK[q]
                cm = (consA if moverA else consB); co = (consB if moverA else consA)
                cm[g] &= np.where(hit[:, None], m, ~m)       # 動いた側: 踏んだ→含む / それ以外→含まない
                co[g] &= np.where(own_m[:, None], m, ~m)      # 相手側: 自爆(ミス)→含む / それ以外→含まない
                newq = np.where(hit, np.where(q > 10, q - 10, 0), q)
                pos[idx] = newq
                pend[idx[~hit | (newq == 0)]] = False
            arr = pa if moverA else pb
            arr[sel] = np.where(np.isnan(res[sel]), pos, arr[sel])
    rem = np.isnan(res)
    if stats is not None:
        stats["cap"] = int(rem.sum())
    res[rem] = np.where(pa[rem] > pb[rem], 1.0, np.where(pa[rem] < pb[rem], 0.0, 0.5))
    return res.mean()


if __name__ == "__main__":
    import sys, time
    rng = np.random.default_rng(1)
    t0 = time.time()
    print("検証1 uniform: 真兎vs椚", rollout(1, 0, 40000, rng, mode="uniform"), " (期待 0.4607 前後)", round(time.time() - t0, 1))
    one = lambda k: np.eye(n)[k]
    t0 = time.time()
    print("検証2 信念=真実(完全情報): 真兎vs椚", rollout(1, 0, 2000, rng, priorA=one(0), priorB=one(1)), " (期待 0.07 前後)", round(time.time() - t0, 1))
    t0 = time.time()
    print("本番 一様信念: 真兎vs椚", rollout(1, 0, 2000, rng), round(time.time() - t0, 1))
