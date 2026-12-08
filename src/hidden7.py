"""隠れ情報エンジン v7（あいこ=同じ手5連続の原作ルール。tab7/ の hands5 価値表を使う）
v5/v6からの変更: 状態にあいこの手(th)を持ち、d(あいこ後の値)は k=kof(t,h) で引く。両者0段のあいこは決着せず続く。
旧説明: 隠れ情報エンジン v5（正しいルール: 被弾で地雷は消える／ミスは地雷が残り位置がバレる）

各プレイヤーは自分の地雷を知り、相手の地雷は「仮説(候補配置)」の信念で持つ。
手の選び方(QMDP): 仮説hごとに全公開の厳密な価値表(hands4)から3x3行列を作り、信念で平均して解く。
観測による信念更新(尤度0/1):
  ・自分が相手の地雷を踏んだ → その段は相手の地雷(仮説はそれを含む必要がある)。踏んだ地雷は消える
  ・誰かが事故なく止まった段 → その段に(残っている)相手の地雷はない
  ・相手が自分の地雷に止まった(ミス) → その段は相手の地雷として公開、地雷は残る
"""
import numpy as np
import hands4
import hands5
import os
from hands import GOAL, STEP
from hidden import valx

import json
U = [tuple(u) for u in json.load(open('U36.json'))]
n = len(U)
SETS = [set(u) for u in U]
DISJ = np.array([[not (SETS[a] & SETS[b]) for b in range(n)] for a in range(n)])
LT = [hands4.land_table(u) for u in U]

_tabs = None
_cache = {}
_ORDER = []
CAP = 120


def _find(key):
    return np.load(f"tab7/{key}.npy")


def tie_k(t, th):
    return hands5.kof(t, th)


def OWN(a, b):
    """aの視点: V[sa,sb,t,pa,pb,f]  (f=0: 自分が先着)。値=aの勝率 (float16)"""
    if (a, b) not in _cache:
        if a < b:
            v = _find(f"V_{a}_{b}").astype(np.float16)
        else:
            V = _find(f"V_{b}_{a}").astype(np.float32)
            v = (1.0 - V.transpose(1, 0, 2, 4, 3, 5)[..., ::-1]).astype(np.float16)
        _cache[(a, b)] = v; _ORDER.append((a, b))
        if len(_ORDER) > CAP:
            del _cache[_ORDER.pop(0)]
    return _cache[(a, b)]


def ROOT(a, b):
    return float(_find(f"r_{a}_{b}")) if a < b else 1.0 - float(_find(f"r_{b}_{a}"))


_SC = {}


def sample(x, rng):
    x = np.clip(x, 0, None); x = x / x.sum()
    return int(rng.choice(3, p=x))


class Game:
    def __init__(self, i, j, priorA=None, priorB=None, rng=None, modes=("opt", "opt"), tie_step="belief",
                 consA=None, consB=None, trace=False, blind=(False, False), seed=None):
        self.blind = blind
        self.rngs = None if seed is None else [np.random.default_rng([seed, 0]), np.random.default_rng([seed, 1])]
        self.idx = [i, j]
        self.pos = [0, 0]
        self.mask = [7, 7]
        self.expl = [set(), set()]        # expl[p]: pで爆発させた相手の地雷の段
        self.prior = []
        self.alive = []
        for p, (pr, cons) in enumerate(((priorA, consA), (priorB, consB))):
            me = self.idx[p]
            pr = np.ones(n) if pr is None else np.asarray(pr, float).copy()
            al = DISJ[me].copy()
            if cons is not None:
                al &= np.asarray(cons, bool)
            self.prior.append(pr); self.alive.append(al)
        self.f0 = 0; self.started = False; self.t = 0; self.th = 0
        self.rng = rng or np.random.default_rng(0)
        self.modes = modes; self.tie_step = tie_step
        self.nturn = 0; self.hits = [0, 0]; self.fives = 0
        self.log = [] if trace else None

    # ---- 信念 ----
    def weights(self, p):
        w = self.prior[p] * self.alive[p]
        s = w.sum()
        if s <= 0:   # 仮説が全滅(誤った信念が崩れた): 確実な証拠(爆発・ミスで公開された段)だけで作り直す
            me = self.idx[p]
            al = DISJ[me].copy()
            for h in range(n):
                if not all(x in U[h] for x in self.expl[p]):
                    al[h] = False
            self.alive[p] = al
            w = self.prior[p] * al
            s = w.sum()
            if s <= 0:
                w = al.astype(float); s = w.sum()
        return w / s

    def rem(self, p, h):
        """pの視点で、仮説hの残り地雷マスク(pが爆発させた段を除く)"""
        return sum(1 << k for k, x in enumerate(U[h]) if x not in self.expl[p])

    def qvals(self, p, h):
        a = self.idx[p]; Tab = OWN(a, h); Qh, Sh = LT[h]; Qa, Sa = LT[a]
        sa = self.mask[p]; pa = self.pos[p]; po = self.pos[1 - p]; sh = self.rem(p, h)
        fown = self.f0 if p == 0 else 1 - self.f0

        def vme(step):
            pp = pa + step; q = Qh[sh, pp]; s2 = Sh[sh, pp]
            if self.blind[p] and pp < GOAL:      # 盲点: 連鎖を考えず、最初の被弾の10段下がりだけを見る
                hk = [k for k in range(3) if (sh >> k) & 1 and U[h][k] == pp]
                if hk:
                    q = max(pp - 10, 0); s2 = sh & ~(1 << hk[0])
            if q >= GOAL:
                return 1.0
            return float(Tab[sa, s2, 0, q, po, 1 if q == po else 0])

        def vop(step):
            pp = po + step; q = Qa[sa, pp]; s2 = Sa[sa, pp]
            if q >= GOAL:
                return 0.0
            return float(Tab[s2, sh, 0, pa, q, 0])
        return a, Tab, sa, sh, pa, po, fown, vme, vop

    def tie_d(self, Tab, sa, sh, pa, po, fown, t, th, c, X, Y):
        """手cであいこになったときの値(aの視点)。同じ手の連続なら回数+1、違えば1回目。5回で近いほうの勝ち。"""
        if pa == 0 and po == 0:
            return float(Tab[sa, sh, 0, 0, 0, 0])
        nt = t + 1 if (t > 0 and th == c) else 1
        if nt >= 5:
            return max(X[0], X[1]) if (pa > po or (pa == po and fown == 0)) else min(Y[0], Y[1])
        return float(Tab[sa, sh, tie_k(nt, c), pa, po, fown])

    def matrix(self, p):
        w = self.weights(p); M = np.zeros((3, 3))
        for h in np.nonzero(w > 1e-12)[0]:
            a, Tab, sa, sh, pa, po, fown, vme, vop = self.qvals(p, h)
            X = [vme(3), vme(6), vme(6)]; Y = [vop(3), vop(6), vop(6)]
            Mh = np.empty((3, 3))
            for c in range(3):
                Mh[c, (c + 1) % 3] = X[c]; Mh[(c + 1) % 3, c] = Y[c]
                Mh[c, c] = self.tie_d(Tab, sa, sh, pa, po, fown, self.t, self.th, c, X, Y)
            M += w[h] * Mh
        return M

    def mat_state(self, p, w, sa, pa, po, expl, t, fown, started, th=0):
        """明示した状態での、信念wで平均した3x3行列（QMDPの葉）"""
        a = self.idx[p]; Qa, Sa = LT[a]; M = np.zeros((3, 3))
        for h in np.nonzero(w > 1e-12)[0]:
            Tab = OWN(a, h); Qh, Sh = LT[h]
            sh = sum(1 << k for k, x in enumerate(U[h]) if x not in expl)

            def vme(step):
                pp = pa + step; q = Qh[sh, pp]; s2 = Sh[sh, pp]
                if self.blind[p] and pp < GOAL:
                    hk = [k for k in range(3) if (sh >> k) & 1 and U[h][k] == pp]
                    if hk:
                        q = max(pp - 10, 0); s2 = sh & ~(1 << hk[0])
                if q >= GOAL:
                    return 1.0
                return float(Tab[sa, s2, 0, q, po, 1 if q == po else 0])

            def vop(step):
                pp = po + step; q = Qa[sa, pp]; s2 = Sa[sa, pp]
                if q >= GOAL:
                    return 0.0
                return float(Tab[s2, sh, 0, pa, q, 0])
            X = [vme(3), vme(6), vme(6)]; Y = [vop(3), vop(6), vop(6)]
            Mh = np.empty((3, 3))
            for c in range(3):
                Mh[c, (c + 1) % 3] = X[c]; Mh[(c + 1) % 3, c] = Y[c]
                Mh[c, c] = self.tie_d(Tab, sa, sh, pa, po, fown, t, th, c, X, Y)
            M += w[h] * Mh
        return M

    def matrix_look(self, p):
        """1手先読み: 手の結果で信念がどう変わるか(被弾/ミス/無事)を考え、次の局面の値を「信念で平均した行列ゲームの値」で見る"""
        w = self.weights(p); a = self.idx[p]; Qa, Sa = LT[a]
        sa = self.mask[p]; pa = self.pos[p]; po = self.pos[1 - p]; expl = self.expl[p]
        fown = self.f0 if p == 0 else 1 - self.f0
        Mb = self.mat_state(p, w, sa, pa, po, expl, self.t, fown, self.started, self.th)
        hs = np.nonzero(w > 1e-12)[0]

        def look_me(step):
            groups = {}; win = 0.0
            for h in hs:
                Qh, Sh = LT[h]; sh = sum(1 << k for k, x in enumerate(U[h]) if x not in expl)
                pp = pa + step; q = int(Qh[sh, pp]); s2 = int(Sh[sh, pp])
                if q >= GOAL:
                    win += w[h]; continue
                hits = tuple(U[h][k] for k in range(3) if ((sh >> k) & 1) and not ((s2 >> k) & 1))
                groups.setdefault((q, hits), []).append(h)
            tot = win
            for (q, hits), hl in groups.items():
                wg = np.zeros(n); wg[hl] = w[hl]; m = wg.sum(); wg /= m
                Mg = self.mat_state(p, wg, sa, q, po, expl | set(hits), 0, 1 if q == po else 0, True)
                tot += m * valx(Mg[None])[0][0]
            return tot

        def look_op(step):
            pp = po + step; q = int(Qa[sa, pp]); s2 = int(Sa[sa, pp])
            if q >= GOAL:
                return 0.0
            groups = {True: [], False: []}
            for h in hs:
                remh = [x for x in U[h] if x not in expl]
                groups[q in remh].append(h)
            tot = 0.0
            for miss, hl in groups.items():
                if not hl:
                    continue
                wg = np.zeros(n); wg[hl] = w[hl]; m = wg.sum(); wg /= m
                Mg = self.mat_state(p, wg, s2, pa, q, expl, 0, 0, True)
                tot += m * valx(Mg[None])[0][0]
            return tot
        X = [look_me(3), look_me(6), look_me(6)]; Y = [look_op(3), look_op(6), look_op(6)]
        M = np.empty((3, 3))
        for c in range(3):
            M[c, (c + 1) % 3] = X[c]; M[(c + 1) % 3, c] = Y[c]; M[c, c] = Mb[c, c]
        return M

    def strategy(self, p):
        if self.modes[p] == "opt":
            key = (p, self.idx[p], self.mask[p], tuple(self.pos), frozenset(self.expl[p]), self.t, self.th, self.f0,
                   self.started, self.alive[p].tobytes(), self.prior[p].tobytes(), self.blind[p])
            if key not in _SC:
                if len(_SC) > 400000: _SC.clear()
                M = self.matrix(p); _SC[key] = valx(M[None])[1][0]
            return _SC[key]
        if self.modes[p] == "look":
            return valx(self.matrix_look(p)[None])[1][0]
        if self.modes[p] == "uniform":
            return np.ones(3) / 3
        M = self.matrix(p)
        return valx(M[None])[1][0]

    def choose_step(self, p):
        """pがあいこ5回で勝ち、3か6を選ぶ"""
        if self.tie_step != "belief":
            return self.tie_step
        if self.modes[p] == "uniform":
            return 6
        w = self.weights(p); s3 = s6 = 0.0
        for h in np.nonzero(w > 1e-12)[0]:
            _, _, _, _, _, _, _, vme, _ = self.qvals(p, h)
            s3 += w[h] * vme(3); s6 += w[h] * vme(6)
        return 3 if s3 > s6 else 6

    # ---- 真の進行 ----
    def move(self, m, step):
        o = 1 - m
        Q, S = LT[self.idx[o]]
        p = self.pos[m] + step
        q = int(Q[self.mask[o], p]); s2 = int(S[self.mask[o], p])
        gone = [U[self.idx[o]][k] for k in range(3) if ((self.mask[o] >> k) & 1) and not ((s2 >> k) & 1)]
        for x in gone:     # 被弾: mの信念の更新→地雷が消える
            self.alive[m] &= np.array([(x in U[h]) and (x not in self.expl[m]) for h in range(n)])
            self.expl[m].add(x)
        self.mask[o] = s2; self.hits[m] += len(gone)
        ev = "hit" if gone else "ok"
        if q >= GOAL:
            self.pos[m] = GOAL
            if self.log is not None: self.log.append((self.nturn, m, step, gone, q, "goal"))
            return m
        own_mine = q in [U[self.idx[m]][k] for k in range(3) if (self.mask[m] >> k) & 1]
        # mの信念: qに(残っている)相手の地雷はない
        self.alive[m] &= np.array([q not in [x for x in U[h] if x not in self.expl[m]] for h in range(n)])
        # oの信念: mがqに止まった(ミスなら地雷あり、無事ならなし)
        remo = [[x for x in U[h] if x not in self.expl[o]] for h in range(n)]
        if own_mine:
            self.alive[o] &= np.array([q in remo[h] for h in range(n)]); ev += "+miss"
        else:
            self.alive[o] &= np.array([q not in remo[h] for h in range(n)])
        self.pos[m] = q
        self.f0 = 1 if m == 0 else 0     # 後から着いたほうが後着
        self.started = True
        if self.log is not None: self.log.append((self.nturn, m, step, gone, q, ev))
        return None

    def draw(self, p):
        x = self.strategy(p)
        if self.rngs is None:
            return sample(x, self.rng)
        x = np.clip(x, 0, None); x = x / x.sum()
        return int(min(np.searchsorted(np.cumsum(x), self.rngs[p].random()), 2))

    def play(self, max_turns=400):
        while self.nturn < max_turns:
            hs = [self.draw(p) for p in (0, 1)]
            if hs[0] == hs[1]:
                c = hs[0]
                if self.pos[0] == 0 and self.pos[1] == 0:
                    self.t = 0; continue      # 先着がないので決着せず続く
                self.t = self.t + 1 if (self.t > 0 and self.th == c) else 1
                self.th = c
                if self.t < 5:
                    continue
                self.t = 0; self.fives += 1
                pa, pb = self.pos
                m = 0 if (pa > pb or (pa == pb and self.f0 == 0)) else 1
                step = self.choose_step(m)
            else:
                m = 0 if (hs[1] - hs[0]) % 3 == 1 else 1
                step = STEP[hs[m]]; self.t = 0
            self.nturn += 1
            r = self.move(m, step)
            if r is not None:
                return r
        return -1


def run(i, j, N, seed=0, **kw):
    rng = np.random.default_rng(seed)
    w1 = 0; T = []; H = np.zeros(2); F = 0; unf = 0
    for _ in range(N):
        g = Game(i, j, rng=rng, **kw)
        r = g.play()
        if r == 1: w1 += 1
        if r < 0: unf += 1
        T.append(g.nturn); H += g.hits; F += g.fives
    return dict(p1win=w1 / N, turns=float(np.mean(T)), hits0=H[0] / N, hits1=H[1] / N, fives=F / N, unfinished=unf)
