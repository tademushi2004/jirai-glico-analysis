"""手最適化モデル v4（原作どおり: 爆発した地雷は消える）。全地雷公開・厳密解。

ルール（原作小説で確認）
- 46段、先に46段目を通過した方が勝ち。グー+3 / チョキ+6 / パー+6。勝ったら必ず進む。
- 相手の地雷で止まると〈被弾〉: 10段下がる(0未満は0)。爆発した地雷は消える。下がった先の地雷も発動(連鎖)。
- 自分の地雷は〈ミス〉: ペナルティなし（爆発しないので消えない）。
- 一ターン内で同じ手のあいこが5回連続 → そのターンは「ゴールに近い方」の勝ち（同段なら先に来ていた方）。
  勝者は3段か6段を選ぶ。開始直後(両者0段・誰も動いていない)は先着がないので、ジャンケンを続ける（ユーザー確認）。

状態: (残っているAの地雷 sA, 残っているBの地雷 sB, 連続あいこ t, pa, pb, f)
  f: 同段のとき 0=Aが先着, 1=Bが先着。
被弾のたびに地雷が1つ減り、地雷が減らない限り位置の和は3以上ずつ増えるので、ゲームは有向非巡回。
→ 反復なしで後ろから厳密に解ける（地雷の少ない状態から、位置の和の大きい帯から順に）。
値 = Aの勝率。
"""
import itertools
import numpy as np
from hands import val3, GOAL, STEP

FULL = 7


def land_table(mines):
    """walker が p(0..51) に着地、相手の残り地雷集合 s(3bit) のとき → (確定位置 q, 残り集合 s')"""
    Q = np.zeros((8, GOAL + 6), dtype=int)
    S = np.zeros((8, GOAL + 6), dtype=int)
    for s in range(8):
        for p in range(GOAL + 6):
            q, ss = p, s
            while q < GOAL:
                hit = [k for k in range(3) if (ss >> k) & 1 and mines[k] == q]
                if not hit:
                    break
                ss &= ~(1 << hit[0])
                q = max(q - 10, 0)
            Q[s, p] = min(q, GOAL)
            S[s, p] = ss
    return Q, S


def solve4(MA, MB, mode="opt", tie_step="opt"):
    """戻り値: (V, root) V[sA,sB,t,pa,pb,f], root = ゲーム開始時のAの勝率"""
    MA, MB = tuple(MA), tuple(MB)
    QA, SA_ = land_table(MB)   # Aの歩行者: Bの地雷(残り sB)で被弾 → sB が減る
    QB, SB_ = land_table(MA)
    V = np.zeros((8, 8, 5, GOAL, GOAL, 2))
    pairs = sorted(itertools.product(range(8), range(8)), key=lambda x: bin(x[0]).count("1") + bin(x[1]).count("1"))
    pos = np.arange(GOAL)
    PAall, PBall = np.meshgrid(pos, pos, indexing="ij")
    sums = PAall + PBall

    def mats(sA, sB, PA, PB, Vt_next):
        """PA,PB(k,) の状態について、各 t に共通な手番の値を計算"""
        def valA(step):
            p = PA + step
            q = QA[sB, p]; sBn = SA_[sB, p]
            qc = np.minimum(q, GOAL - 1)
            f = (qc == PB).astype(int)
            return np.where(q >= GOAL, 1.0, V[sA, sBn, 0, qc, PB, f])

        def valB(step):
            p = PB + step
            q = QB[sA, p]; sAn = SB_[sA, p]
            qc = np.minimum(q, GOAL - 1)
            return np.where(q >= GOAL, 0.0, V[sAn, sB, 0, PA, qc, 0])
        v3A, v6A, v3B, v6B = valA(3), valA(6), valB(3), valB(6)
        X = [v3A, v6A, v6A]; Y = [v3B, v6B, v6B]
        if tie_step == "opt":
            tA = np.maximum(v3A, v6A); tB = np.minimum(v3B, v6B)
        else:
            tA = valA(tie_step); tB = valB(tie_step)
        return X, Y, tA, tB

    def solve(M):
        return val3(M) if mode == "opt" else M.mean(axis=(1, 2))

    for sA, sB in pairs:
        for S0 in range(2 * (GOAL - 1), -1, -3):   # 和の帯 [S0, S0+2] を大きい順に(最後は和0を含む)
            sel = (sums >= S0) & (sums <= S0 + 2)
            PA, PB = PAall[sel], PBall[sel]
            k = len(PA)
            X, Y, tA, tB = mats(sA, sB, PA, PB, None)
            for f in (0, 1):
                leadA = (PA > PB) | ((PA == PB) & (f == 0))
                term = np.where(leadA, tA, tB)
                for t in range(4, -1, -1):
                    diag = term if t == 4 else V[sA, sB, t + 1, PA, PB, f]
                    M = np.empty((k, 3, 3))
                    for a in range(3):
                        M[:, a, (a + 1) % 3] = X[a]
                        M[:, (a + 1) % 3, a] = Y[a]
                        M[:, a, a] = diag
                    V[sA, sB, t, PA, PB, f] = solve(M)
    # 開始状態: 先着なし → あいこが何回続いてもジャンケンを続ける（あいこ=同じ状態）
    X, Y, _, _ = mats(FULL, FULL, np.array([0]), np.array([0]), None)
    v = 0.5
    for _ in range(500):
        M = np.empty((1, 3, 3))
        for a in range(3):
            M[:, a, (a + 1) % 3] = X[a]; M[:, (a + 1) % 3, a] = Y[a]; M[:, a, a] = v
        vn = float(solve(M)[0])
        if abs(vn - v) < 1e-15:
            break
        v = vn
    return V, v


def mc4(MA, MB, n, seed=1, tie_step=6):
    """検証用モンテカルロ（両者一様ランダム）。戻り値: Aの勝率, 平均ターン数(決着したジャンケン数)"""
    rng = np.random.default_rng(seed)
    win = 0.0; turns = 0
    for _ in range(n):
        mA, mB = set(MA), set(MB)
        pa = pb = 0; arr = [-1, -1]; clock = 0; ties = 0; moved = False
        while True:
            a, b = rng.integers(0, 3, 2)
            if a == b:
                ties += 1
                if ties < 5:
                    continue
                ties = 0
                if not moved:
                    continue          # 開始時は先着なし → 続ける
                if pa != pb:
                    w = 0 if pa > pb else 1
                else:
                    w = 0 if arr[0] < arr[1] else 1
                step = tie_step
            else:
                ties = 0
                w = 0 if (b - a) % 3 == 1 else 1
                step = STEP[a if w == 0 else b]
            moved = True; clock += 1; turns += 1
            if w == 0:
                pa += step
                if pa >= GOAL: win += 1; break
                while pa in mB: mB.discard(pa); pa = max(pa - 10, 0)
                arr[0] = clock
            else:
                pb += step
                if pb >= GOAL: break
                while pb in mA: mA.discard(pb); pb = max(pb - 10, 0)
                arr[1] = clock
    return win / n, turns / n


if __name__ == "__main__":
    import time
    for MA, MB in [((22, 32, 42), (8, 12, 15)), ((8, 12, 15), (5, 6, 16)), ((13, 23, 33), (16, 26, 36))]:
        t = time.time(); _, v = solve4(MA, MB, mode="uniform", tie_step=6); ta = time.time() - t
        w, tr = mc4(MA, MB, 40000)
        print(f"検証 uniform {MA} vs {MB}: 解析 {v:.4f} / MC {w:.4f} (平均ターン {tr:.1f})  解析時間 {ta:.1f}s", flush=True)
    t = time.time()
    V, v = solve4((22, 32, 42), (8, 12, 15))
    print(f"手最適: 真兎{{22,32,42}} vs 椚{{8,12,15}} 真兎の勝率 {v:.4f}  ({time.time()-t:.1f}s)")
    np.save("V4_mato_kunugi.npy", V.astype(np.float32))
