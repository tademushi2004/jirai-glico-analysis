"""hands5.py の検証。
1. value3 が線形計画と一致する（ランダム行列・重複を含む行列）
2. 旧ルール(tie_rule="any")で hands4.py の価値表と一致する（hands4.py と同じフォルダで実行）
3. 同じ手のあいこルールで、手を一様ランダムにしたときの解析値が、独立に書いたモンテカルロと一致する
4. 地雷なしのときの値が、ブラウザゲームの v0.ts の表と一致する（v0_ref.json があるとき）
"""
import sys, time, json
import numpy as np
from scipy.optimize import linprog
import hands5
from hands5 import value3, solve5, kof, GOAL, STEP


def lp_value(M):
    c = np.array([0, 0, 0, -1.0]); A_ub = np.hstack([-M.T, np.ones((3, 1))])
    r = linprog(c, A_ub=A_ub, b_ub=np.zeros(3), A_eq=[[1, 1, 1, 0]], b_eq=[1], bounds=[(0, None)] * 3 + [(None, None)], method="highs")
    return r.x[3]


def test1():
    rng = np.random.default_rng(0)
    worst = 0.0
    for i in range(4000):
        M = rng.random((3, 3))
        if i % 3 == 0: M = np.round(M, 1)
        if i % 7 == 0: M = np.round(M * 3) / 3
        if i % 11 == 0: M[1] = M[0]                      # 同じ行（退化）
        worst = max(worst, abs(value3(M) - lp_value(M)))
    print(f"1. value3 vs LP: 4000個の最大誤差 {worst:.2e}", "OK" if worst < 1e-9 else "NG")
    return worst < 1e-9


def test2():
    import hands4
    ok = True
    for MA, MB in [((8, 12, 15), (22, 32, 42)), ((13, 23, 33), (16, 26, 36)), ((5, 6, 16), (10, 20, 30))]:
        V4, root4 = hands4.solve4(MA, MB)
        V5, root5, _ = solve5(MA, MB, tie_rule="any", legacy_zero=True)
        _, root5new, _ = solve5(MA, MB, tie_rule="any")
        d = 0.0; where = None
        for t in range(5):
            diff = np.abs(V4[:, :, t] - V5[:, :, kof(t, 0)])
            m = diff.max()
            if m > d: d = m
        print(f"2. 旧ルール hands5(any) vs hands4: {MA} vs {MB}: 開始勝率 hands4 {root4:.6f} / hands5 {root5new:.6f}  価値表の最大差(hands4と同じ0段の扱い) {d:.2e}")
        ok &= d < 1e-6
    return ok


def mc_same_hand(MA, MB, n, seed=1, tie_step=6):
    """原作どおり（同じ手のあいこ5連続）を、solve5 とは独立に書いたモンテカルロ。両者手は一様ランダム。"""
    rng = np.random.default_rng(seed)
    win = 0
    for _ in range(n):
        mA, mB = set(MA), set(MB)
        pa = pb = 0; arrived = [-1, -1]; clock = 0; ties = 0; last = -1
        while True:
            a, b = rng.integers(0, 3, 2)
            if a == b:
                ties = ties + 1 if last == a else 1
                last = a
                if ties < 5 or (pa == 0 and pb == 0):
                    continue
                ties = 0; last = -1
                w = 0 if (pa > pb or (pa == pb and arrived[0] < arrived[1])) else 1
                step = tie_step
            else:
                ties = 0; last = -1
                w = 0 if (b - a) % 3 == 1 else 1
                step = STEP[a if w == 0 else b]
            clock += 1
            if w == 0:
                pa += step
                if pa >= GOAL: win += 1; break
                while pa in mB: mB.discard(pa); pa = max(pa - 10, 0)
                arrived[0] = clock
            else:
                pb += step
                if pb >= GOAL: break
                while pb in mA: mA.discard(pb); pb = max(pb - 10, 0)
                arrived[1] = clock
    return win / n


def test3(n=60000):
    ok = True
    for MA, MB in [((22, 32, 42), (8, 12, 15)), ((8, 12, 15), (5, 6, 16)), ((13, 23, 33), (16, 26, 36))]:
        _, v, _ = solve5(MA, MB, tie_rule="same", mode="uniform", tie_step=6)
        w = mc_same_hand(MA, MB, n)
        se = (w * (1 - w) / n) ** 0.5
        z = abs(v - w) / se
        print(f"3. 同じ手あいこ・一様ランダム {MA} vs {MB}: 解析 {v:.4f} / MC {w:.4f} ±{1.96 * se:.4f} (z={z:.1f})")
        ok &= z < 3.5
    return ok


def test4(path):
    """check_v0.mjs が書き出した JSON(v0.ts の表の抜粋)と、地雷なしの hands5 を比べる"""
    ref = json.load(open(path))
    V, _, _ = solve5((50, 51, 52), (50, 51, 52))   # 地雷が盤の外にある = 地雷なし（landing が着地点をそのまま返す）
    d = 0.0
    for r in ref:
        a, b, k, f, v = r["a"], r["b"], r["k"], r["f"], r["v"]
        if a == 0 and b == 0: continue
        d = max(d, abs(V[7, 7, k, a, b, f] - v))
    print(f"4. 地雷なし hands5 vs v0.ts: {len(ref)}点の最大差 {d:.2e}  (v0.ts は Float32)")
    return d < 1e-5


if __name__ == "__main__":
    import os
    res = [test1(), test2(), test3()]
    ref = sys.argv[1] if len(sys.argv) > 1 else "v0_ref.json"
    if os.path.exists(ref):
        res.append(test4(ref))
    else:
        print("4. v0_ref.json が無いので省略（check_v0_dump.ts で作る。README 参照）")
    print("全部OK" if all(res) else "NGあり")
