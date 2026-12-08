"""手最適化モデル v5（原作どおりのあいこルール）。全地雷公開・厳密解。

hands4.py からの変更点（これが修正の本体）
  あいこ5連続を「あいこの回数」ではなく「同じ手によるあいこの回数」で数える。
    原作: 「一ターン内で同じ手によるあいこが五回連続した場合、そのターンのジャンケンは
          〝立っている位置がゴールに近いプレイヤー〟の勝ちとさせていただきます。
          勝ったプレイヤーは三段か六段、好きなほうを選んで階段を上れます。
          両者が同じ段に立っていた場合は、先に来ていたほうのプレイヤーを〝ゴールに近い〟と見なします」
  状態に「続いている手 h」を足す。手 x であいこになったとき、続いていた手が x なら回数+1、
  違う手（または続いていない）なら「x で1回目」に戻る（ブラウザゲームの jirai-kaidan/src/ai/v0.ts と同じ）。
  1回目に戻る経路があるので、同じ位置の中で状態が循環する。各位置で値が収束するまで繰り返し計算する
  （あいこが続く確率は1未満なので収束する）。

  もう1点（小さな修正）: 両者が0段に並んだとき（開始直後だけでなく、爆発で両者が0段に戻った場合も）は
  先着がないので、あいこの決着は起きず、じゃんけんを続ける（jirai-kaidan の rules.ts と同じ）。
  hands4.py は開始直後だけをこう扱い、爆発で両者が0段に戻った状態では先着を仮に置いていた。

  tie_rule="any" で旧ルール（手を区別せずあいこの回数だけ数える）に切り替えられる。新旧の比較用。

状態: V[sA, sB, k, pa, pb, f]
  sA, sB: 残っている A / B の地雷（3bit。bit i が MA[i] / MB[i] に対応）
  k: 0 = あいこが続いていない。1..12 = 1 + (t-1)*3 + h （t=1..4 回続いている、続いている手 h=0:グー 1:チョキ 2:パー）
  f: 同じ段のとき 0 = A が先着, 1 = B が先着
値 = A の勝率。

速さ: numba があれば全体を機械語にコンパイルして解く（1ペア数秒）。numba が無いときは動かない（pip install numba）。
"""
import itertools
import numpy as np
from numba import njit

GOAL = 46
STEP = (3, 6, 6)
NK = 13  # あいこの状態数
FULL = 7


def kof(t, h):
    return 0 if t == 0 else 1 + (t - 1) * 3 + h


# ------------------------------------------------------------------ 3x3 ゼロ和ゲームの値（行が最大化）
@njit(cache=True)
def value3(M0):
    """M0: (3,3)。行プレイヤーが最大化する。候補（純粋、2x2の等化、3x3の等化）の保証値の最大を返す。
    値が極端に小さい行列でも閾値が効かないよう、最大の絶対値で割って解き、あとで戻す。"""
    mx = 0.0
    for i in range(3):
        for j in range(3):
            if abs(M0[i, j]) > mx:
                mx = abs(M0[i, j])
    if mx < 1e-300:
        return 0.0
    M = M0 / mx
    best = -1e18
    for i in range(3):
        g = min(M[i, 0], min(M[i, 1], M[i, 2]))
        if g > best:
            best = g
    pr0 = (0, 0, 1)
    pr1 = (1, 2, 2)
    for p in range(3):
        r0 = pr0[p]
        r1 = pr1[p]
        for q in range(3):
            c0 = pr0[q]
            c1 = pr1[q]
            a = M[r0, c0]
            b = M[r0, c1]
            c = M[r1, c0]
            d = M[r1, c1]
            den = a + d - b - c
            if abs(den) < 1e-13:
                continue
            x0 = (d - c) / den
            if x0 < -1e-12 or x0 > 1 + 1e-12:
                continue
            x1 = 1.0 - x0
            g = x0 * M[r0, 0] + x1 * M[r1, 0]
            g1 = x0 * M[r0, 1] + x1 * M[r1, 1]
            g2 = x0 * M[r0, 2] + x1 * M[r1, 2]
            g = min(g, min(g1, g2))
            if g > best:
                best = g
    # 3x3 全サポート: M^T y = 1 を解き x = y / sum(y)
    a00 = M[0, 0]; a01 = M[1, 0]; a02 = M[2, 0]   # A = M^T
    a10 = M[0, 1]; a11 = M[1, 1]; a12 = M[2, 1]
    a20 = M[0, 2]; a21 = M[1, 2]; a22 = M[2, 2]
    det = (a00 * (a11 * a22 - a12 * a21) - a01 * (a10 * a22 - a12 * a20) + a02 * (a10 * a21 - a11 * a20))
    if abs(det) > 1e-13:
        y0 = ((a11 * a22 - a12 * a21) - (a01 * a22 - a02 * a21) + (a01 * a12 - a02 * a11)) / det
        y1 = (-(a10 * a22 - a12 * a20) + (a00 * a22 - a02 * a20) - (a00 * a12 - a02 * a10)) / det
        y2 = ((a10 * a21 - a11 * a20) - (a00 * a21 - a01 * a20) + (a00 * a11 - a01 * a10)) / det
        s = y0 + y1 + y2
        if abs(s) > 1e-13:
            x0 = y0 / s
            x1 = y1 / s
            x2 = y2 / s
            if x0 >= -1e-12 and x1 >= -1e-12 and x2 >= -1e-12:
                g = x0 * M[0, 0] + x1 * M[1, 0] + x2 * M[2, 0]
                g1 = x0 * M[0, 1] + x1 * M[1, 1] + x2 * M[2, 1]
                g2 = x0 * M[0, 2] + x1 * M[1, 2] + x2 * M[2, 2]
                g = min(g, min(g1, g2))
                if g > best:
                    best = g
    return best * mx


@njit(cache=True)
def _mean3(M):
    s = 0.0
    for i in range(3):
        for j in range(3):
            s += M[i, j]
    return s / 9.0


@njit(cache=True)
def _land_table(mines):
    """walker が p(0..51) に着地、相手の残り地雷集合 s(3bit) のとき → (確定位置 q, 残り集合 s')"""
    Q = np.zeros((8, GOAL + 6), dtype=np.int64)
    S = np.zeros((8, GOAL + 6), dtype=np.int64)
    for s in range(8):
        for p in range(GOAL + 6):
            q = p
            ss = s
            while q < GOAL:
                hit = -1
                for k in range(3):
                    if ((ss >> k) & 1) == 1 and mines[k] == q:
                        hit = k
                        break
                if hit < 0:
                    break
                ss = ss & ~(1 << hit)
                q = max(q - 10, 0)
            Q[s, p] = min(q, GOAL)
            S[s, p] = ss
    return Q, S


@njit(cache=True)
def _solve(QA, SA, QB, SB, same_hand, uniform, tie_step, legacy_zero, order, tol, maxit):
    V = np.zeros((8, 8, NK, GOAL, GOAL, 2))
    M = np.zeros((3, 3))
    u = np.zeros(NK)
    X = np.zeros(3)
    Y = np.zeros(3)
    worst = 0
    for oi in range(order.shape[0]):
        sA = order[oi, 0]
        sB = order[oi, 1]
        for S in range(2 * (GOAL - 1), -1, -1):
            for pa in range(max(0, S - (GOAL - 1)), min(S, GOAL - 1) + 1):
                pb = S - pa
                # --- 勝ったときの次の局面の値（あいこの状態は 0 に戻る）
                v3A = 0.0; v6A = 0.0; v3B = 0.0; v6B = 0.0
                for si in range(2):
                    step = 3 if si == 0 else 6
                    p = pa + step
                    q = QA[sB, p]
                    if q >= GOAL:
                        val = 1.0
                    else:
                        sBn = SA[sB, p]
                        f2 = 1 if q == pb else 0
                        val = V[sA, sBn, 0, q, pb, f2]
                    if si == 0:
                        v3A = val
                    else:
                        v6A = val
                    p = pb + step
                    q = QB[sA, p]
                    if q >= GOAL:
                        val = 0.0
                    else:
                        sAn = SB[sA, p]
                        val = V[sAn, sB, 0, pa, q, 0]
                    if si == 0:
                        v3B = val
                    else:
                        v6B = val
                X[0] = v3A; X[1] = v6A; X[2] = v6A
                Y[0] = v3B; Y[1] = v6B; Y[2] = v6B
                if tie_step == 0:
                    tA = max(v3A, v6A)      # あいこ5連続で勝った側は、3段と6段のよいほうを選ぶ
                    tB = min(v3B, v6B)
                elif tie_step == 3:
                    tA = v3A
                    tB = v3B
                else:
                    tA = v6A
                    tB = v6B

                if pa == 0 and pb == 0 and legacy_zero == 0:
                    # 両者0段: 先着がないので、あいこは何回でも続く（状態は変わらない）
                    v = 0.5
                    for it in range(500):
                        for a in range(3):
                            for b in range(3):
                                M[a, b] = v
                        for a in range(3):
                            M[a, (a + 1) % 3] = X[a]
                            M[(a + 1) % 3, a] = Y[a]
                        vn = _mean3(M) if uniform else value3(M)
                        if abs(vn - v) < 1e-15:
                            v = vn
                            break
                        v = vn
                    for k in range(NK):
                        for f in range(2):
                            V[sA, sB, k, 0, 0, f] = v
                    continue

                nf = 2 if pa == pb else 1
                for f in range(nf):
                    leadA = (pa > pb) or (pa == pb and f == 0)
                    term = tA if leadA else tB
                    for k in range(NK):
                        u[k] = 0.5
                    for it in range(maxit):
                        delta = 0.0
                        for t in range(4, -1, -1):
                            nh = 3 if t > 0 else 1
                            for h in range(nh):
                                for a in range(3):
                                    # 手 a であいこになったときの次の状態
                                    if same_hand == 1:
                                        t2 = t + 1 if (t > 0 and h == a) else 1
                                    else:
                                        t2 = t + 1
                                    if t2 >= 5:
                                        dg = term
                                    else:
                                        dg = u[kof_nb(t2, a)]
                                    for b in range(3):
                                        M[a, b] = dg if a == b else 0.0
                                for a in range(3):
                                    M[a, (a + 1) % 3] = X[a]
                                    M[(a + 1) % 3, a] = Y[a]
                                vv = _mean3(M) if uniform else value3(M)
                                kk = kof_nb(t, h)
                                dd = abs(vv - u[kk])
                                if dd > delta:
                                    delta = dd
                                u[kk] = vv
                        if delta < tol:
                            break
                    if it + 1 > worst:
                        worst = it + 1
                    for k in range(NK):
                        V[sA, sB, k, pa, pb, f] = u[k]
                if nf == 1:
                    for k in range(NK):
                        V[sA, sB, k, pa, pb, 1] = V[sA, sB, k, pa, pb, 0]
    return V, worst


@njit(cache=True)
def kof_nb(t, h):
    if t == 0:
        return 0
    return 1 + (t - 1) * 3 + h


def solve5(MA, MB, tie_rule="same", mode="opt", tie_step=0, legacy_zero=False, tol=1e-9, maxit=500):
    """戻り値: (V, root, worst_iter)。root = ゲーム開始時の A の勝率。
    tie_rule: "same"=原作(同じ手のあいこ) / "any"=旧ルール(あいこの回数だけ数える)
    mode: "opt"=両者が最適 / "uniform"=両者が手を一様ランダムに出す（検証用）
    tie_step: 0=あいこ5連続の勝者が3段/6段を最適に選ぶ（原作） / 3,6=固定（検証用）
    legacy_zero: True で hands4 と同じ「両者0段の扱い」にする（検証用。V のうち開始局面 root は意味を持たない）"""
    MA = np.array(MA, dtype=np.int64)
    MB = np.array(MB, dtype=np.int64)
    QA, SA = _land_table(MB)   # A の歩行者は B の地雷で被弾する
    QB, SB = _land_table(MA)
    pairs = sorted(itertools.product(range(8), range(8)), key=lambda x: bin(x[0]).count("1") + bin(x[1]).count("1"))
    order = np.array(pairs, dtype=np.int64)
    V, worst = _solve(QA, SA, QB, SB, 1 if tie_rule == "same" else 0, 1 if mode == "uniform" else 0, tie_step, 1 if legacy_zero else 0, order, tol, maxit)
    return V, float(V[FULL, FULL, 0, 0, 0, 0]), int(worst)


if __name__ == "__main__":
    import time
    for rule in ("any", "same"):
        t = time.time()
        V, root, it = solve5((8, 12, 15), (22, 32, 42), tie_rule=rule)
        print(f"[{rule}] 椚{{8,12,15}} vs 真兎{{22,32,42}}: 椚の開始勝率 {root:.4f} / 第19ターン(椚39・真兎27) {V[4, 7, 0, 39, 27, 0]:.4f}"
              f"  (反復の最大 {it}, {time.time() - t:.1f}s)")
