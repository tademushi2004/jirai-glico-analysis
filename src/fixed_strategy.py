"""fixed_strategy_test.py が使う解き方。hands5.py の _solve をもとに、片方の手の割合を固定して、もう片方が最善で応じる。"""
import numpy as np
from numba import njit
import itertools
from hands5 import *
from hands5 import kof_nb, value3, _mean3, _land_table, NK, GOAL, FULL

@njit(cache=True)
def _fixA(M, pA):
    best = 1e9
    for b in range(3):
        s = 0.0
        for a in range(3):
            s += pA[a] * M[a, b]
        if s < best:
            best = s
    return best

@njit(cache=True)
def _solveF(QA, SA, QB, SB, same_hand, pA, tie_step, legacy_zero, order, tol, maxit):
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
                        vn = _fixA(M, pA)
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
                                vv = _fixA(M, pA)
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



def solveF(MA, MB, pA):
    MA=np.array(MA,dtype=np.int64); MB=np.array(MB,dtype=np.int64)
    QA,SA=_land_table(MB); QB,SB=_land_table(MA)
    pairs = sorted(itertools.product(range(8), range(8)), key=lambda x: bin(x[0]).count("1") + bin(x[1]).count("1"))
    order=np.array(pairs,dtype=np.int64)
    V,w=_solveF(QA,SA,QB,SB,1,np.array(pA,dtype=np.float64),0,0,order,1e-9,500)
    return V, float(V[FULL,FULL,0,0,0,0])
