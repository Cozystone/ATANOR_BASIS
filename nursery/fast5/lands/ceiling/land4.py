"""The land of fast5/LANDS.md on the processor, and beings written by hand that live in it (exam form and childhood form).
world(...)   draws lives: everything that happens, before anybody acts.
live(...)    one being in all those lives.  brain 0: keeps every possible land in mind (exact for hands, sign, thing, place, shift; the taste by resample-and-move
             over directions that fit everything seen so far, separately for each of the three signs).  brain 1: a habit with a list of the last few things met.
"""
import os
os.environ['CUDA_VISIBLE_DEVICES'] = '-1'; os.environ.setdefault('NUMBA_NUM_THREADS', '6'); os.environ['OMP_NUM_THREADS'] = '6'
import itertools, math
import numpy as np, numba as nb
PERMS = np.array(list(itertools.permutations(range(4))), dtype=np.int64)      # PERMS[0] is the straight one
RK = np.array(list(itertools.permutations(range(3))), dtype=np.int64)      # an order of three things, the one with the largest t.x first
LUT = np.zeros(8, dtype=np.int64)
for _h, _r in enumerate(RK):
    _z = np.zeros(3); _z[_r] = [3, 2, 1]; LUT[int(_z[0] > _z[1]) * 4 + int(_z[0] > _z[2]) * 2 + int(_z[1] > _z[2])] = _h
NEVER = [3, 4, 7, 8, 12, 17]; LIVED = [q for q in range(18) if q not in NEVER]
name = lambda q: ('straight', 'crossed')[q % 2] + ' ' + ('none', 'lamp', 'bell')[q // 2 % 3] + ' ' + ('thing', 'place', 'taste')[q // 6]
unit = lambda x: x / np.linalg.norm(x, axis=-1, keepdims=True)

def world(kinds, seed, T=128, S=8, lawless=None, pool=None, child=False):
    """lawless: None | 'all' (hands, sign, worth, taste drawn again at every door among the kinds of the pool) | 'rule' (the hands stay, the rest is drawn again) | 'hands' (only the hands are drawn again)"""
    g = np.random.default_rng(seed); q0 = np.asarray(kinds); n = len(q0)
    if child: ln = g.integers(5, 12, (n, T // 5 + 1)); end = ln.cumsum(1); rid = np.stack([(end <= t).sum(1) for t in range(T)], 1)
    else: rid = np.broadcast_to(np.arange(T) // S, (n, T)).copy()
    R = int(rid.max()) + 1; q = np.repeat(q0[:, None], R, 1); wire1 = PERMS[g.integers(24, size=(n, R))]; taste = unit(g.standard_normal((n, R, 8)))
    pool = np.asarray(sorted(set(q0.tolist())) if pool is None else pool); again = pool[g.integers(len(pool), size=(n, R))]
    hands = (q0 % 2)[:, None].repeat(R, 1)
    if lawless in ('all', 'hands'): hands[:, 1:] = again[:, 1:] % 2
    else: wire1[:] = wire1[:, :1]
    if lawless in ('all', 'rule'): q[:, 1:] = again[:, 1:]
    else: taste[:] = taste[:, :1]
    wire = np.where((hands == 1)[:, :, None], wire1, np.arange(4)); sign = q // 2 % 3; worth = q // 6
    flip = lambda: (g.integers(2, size=(n, 1)) + (g.random((n, T)) < .15).cumsum(1)) % 2
    lamp, bell = flip(), flip(); order = g.random((n, T, 3)).argsort(2); base = unit(g.standard_normal((n, R, 3, 8))); good = g.integers(3, size=(n, R)); shift = 1 + g.integers(2, size=(n, R))
    i = np.arange(n)[:, None]; sg, wo = sign[i, rid], worth[i, rid]; c = np.where(sg == 1, lamp, np.where(sg == 2, bell, 0)); gd = (good[i, rid] + c * shift[i, rid]) % 3
    z = (base * taste[:, :, None]).sum(3)[i, rid]; z = np.take_along_axis(z, order, 2) * (1 - 2 * c)[:, :, None]
    best = np.where(wo == 0, (order == gd[:, :, None]).argmax(2), np.where(wo == 1, gd, z.argmax(2)))
    I = lambda x: np.ascontiguousarray(x).astype(np.int64)
    return dict(n=n, T=T, R=R, rid=I(rid), wire=I(wire), sign=I(sign), worth=I(worth), taste=np.ascontiguousarray(taste), base=np.ascontiguousarray(base), lamp=I(lamp), bell=I(bell), order=I(order), best=I(best), kinds=q0)

@nb.njit(fastmath=True)
def closed(x, p):
    """how likely each of the six orders of three looks is, for a direction not known at all (an angle in a plane)"""
    for h in range(6):
        a, b, c = RK[h]; s = n1 = n2 = 0.
        for d in range(8): u = x[a, d] - x[b, d]; v = x[b, d] - x[c, d]; s += u * v; n1 += u * u; n2 += v * v
        p[h] = (math.pi - math.acos(max(-1., min(1., s / math.sqrt(n1 * n2))))) / (2 * math.pi)

@nb.njit(fastmath=True)
def viol(z0, z1, z2, m):
    z = (z0, z1, z2); b = 1e9
    for h in range(6):
        if (m >> h) & 1: v = max(z[RK[h, 1]] - z[RK[h, 0]], z[RK[h, 2]] - z[RK[h, 1]], 0.); b = min(b, v)
    return b

@nb.njit(fastmath=True)
def moves(t, z, X, mask, act, na, M, mv, lev):
    """slice moves along random great circles; every room in act keeps its allowed orders, the last of them only up to lev if lev >= 0"""
    zn = np.empty(3 * na); nu = np.empty(8); L = act[na - 1]
    for i in range(M):
        for _ in range(mv):
            for d in range(8): nu[d] = np.random.normal()
            for j in range(na):
                k = act[j]
                for a in range(3):
                    s = 0.
                    for d in range(8): s += nu[d] * X[k, a, d]
                    zn[3 * j + a] = s
            th = 2 * math.pi * np.random.random(); lo = th - 2 * math.pi; hi = th
            for it in range(100):
                c = math.cos(th); s = math.sin(th); ok = True
                for j in range(na - 1, -1, -1):
                    k = act[j]; z0 = c * z[i, 3 * k] + s * zn[3 * j]; z1 = c * z[i, 3 * k + 1] + s * zn[3 * j + 1]; z2 = c * z[i, 3 * k + 2] + s * zn[3 * j + 2]
                    if lev >= 0 and k == L:
                        if viol(z0, z1, z2, mask[k]) > lev: ok = False; break
                    elif not (mask[k] >> LUT[(z0 > z1) * 4 + (z0 > z2) * 2 + (z1 > z2) * 1]) & 1: ok = False; break
                if ok:
                    for d in range(8): t[i, d] = c * t[i, d] + s * nu[d]
                    for j in range(na):
                        k = act[j]
                        for a in range(3): z[i, 3 * k + a] = c * z[i, 3 * k + a] + s * zn[3 * j + a]
                    break
                if th < 0: lo = th
                else: hi = th
                th = lo + (hi - lo) * np.random.random()

@nb.njit(fastmath=True)
def pick(t, z, keep, nk, M, K):
    """the kept ones (keep[0..nk-1]) are copied over the others, evenly"""
    t2 = np.empty((M, 8)); z2 = np.empty((M, 3 * K)); u = np.random.random()
    for i in range(M): j = keep[int((i + u) * nk / M) % nk]; t2[i] = t[j]; z2[i] = z[j, :3 * K]
    t[:] = t2; z[:, :3 * K] = z2

@nb.njit(fastmath=True)
def onward(t, z, X, mask, K, M, mv):
    """room K-1 is over: from directions that fit rooms 0..K-2 to directions that fit rooms 0..K-1. False if none can be found"""
    act = np.empty(K, np.int64); na = 0; keep = np.empty(M, np.int64)
    for k in range(K):
        if mask[k] != 63: act[na] = k; na += 1
    if na == 0: return True
    k = K - 1
    if mask[k] != 63:
        for lap in range(25):
            nk = 0
            for i in range(M):
                if (mask[k] >> LUT[(z[i, 3 * k] > z[i, 3 * k + 1]) * 4 + (z[i, 3 * k] > z[i, 3 * k + 2]) * 2 + (z[i, 3 * k + 1] > z[i, 3 * k + 2]) * 1]) & 1: keep[nk] = i; nk += 1
            if nk >= M // 10: break
            v = np.empty(M)
            for i in range(M): v[i] = viol(z[i, 3 * k], z[i, 3 * k + 1], z[i, 3 * k + 2], mask[k])
            lev = np.sort(v)[M // 4]; nk = 0
            for i in range(M):
                if v[i] <= lev: keep[nk] = i; nk += 1
            pick(t, z, keep, nk, M, K); moves(t, z, X, mask, act, na, M, mv, lev); nk = 0
        if nk == 0: return False
        pick(t, z, keep, nk, M, K)
    moves(t, z, X, mask, act, na, M, mv, -1.); return True

@nb.njit(parallel=True, fastmath=True, cache=True)
def _live(n, T, R, rid, wire, sign, worth, taste, base, lamp, bell, order, best, seed, M, mv, PI, brain, tell, keep, crit, beta, habit, mod, drain, floor, wrong, belly, ends):
    """tell: (sign, worth, taste, hands) told at birth.  keep: over a door (rule, hands, inner state, last act and its end though the hands are forgotten); keep[0] = 2: rule kept but taste forgotten; keep[4] = 1: everything wiped at every look
    habit: (what is remembered 0 thing 1 place, sign heeded 0 none 1 lamp 2 bell 3 both, how many, in an unknown state go back to what fed in the other, hands 0 notebook with a guess for untried acts, forget at doors)
    mod: (warm: chance of a random act at birth, its fading in looks, chance of a random act x (1 - belly), rests when a new room begins: chance at the first door, its fading per door, looks of rest, pain above which it rests, feeling (x 10) from which an outcome is surely noticed: weaker ones are noticed less often)"""
    for i in nb.prange(n):
        np.random.seed(seed + i); w = np.zeros((3, 3, 6)); E = np.ones((3, 3)); p6 = np.zeros((3, 6)); L0 = 1.; L1 = np.ones(24) / 24; t_ = np.empty((3, M, 8)); z_ = np.empty((3, M, 3 * R)); mask = np.zeros((3, R), np.int64); dead = np.zeros(3, np.int64)
        GG = np.zeros((2, 3)); tot = np.zeros(2); PW = np.zeros((2, 4, 4)); sc = np.zeros(4); pos = np.zeros(3, np.int64); en = np.zeros(T, np.int64); okk = np.zeros(T, np.int64); acts = np.zeros(T, np.int64); g6 = np.zeros(6, np.int64)
        led = np.full((4, 4), .1); mk = np.zeros(6, np.int64); mc = np.zeros(6, np.int64); mg = np.zeros(6, np.int64); nm = 0
        for a in range(4): led[a, a] = .7
        for s in range(3):
            for m in range(M):
                for d in range(8): t_[s, m, d] = np.random.normal()
        S = .5; dw = 0.; since = 0; doors = 0; still = 0; ends[i] = T; r0 = 0; t0 = 0
        for t in range(T):
            r = rid[i, t]; door = t == 0 or r != rid[i, t - 1]; wipe = keep[4] == 1 and t > 0
            if door or wipe:
                if t > 0:
                    if keep[1] == 0 or wipe:
                        L0 = 1.; L1[:] = 1. / 24; led[:] = .1
                        for a in range(4): led[a, a] = .7
                        if keep[3] == 1:      # the last act and where it led is still felt
                            a = acts[t - 1]; e = en[t - 1]; led[a] = 0.; led[a, e] = 1.
                            if a != e: L0 = 0.
                            for h in range(24): L1[h] = L1[h] if PERMS[h, a] == e else 0.
                    if keep[2] == 0 or wipe: since = 0; doors = 0; still = 0
                    if habit[5] == 1 or wipe: nm = 0
                tl = t0; t0 = t; r0 = r if door else r0
                if door: doors += 1
                if door and mod[9] == 1: S = .5      # the belly is set back at every door (nothing of it is felt)
                if brain == 0:
                    if t > 0 and keep[0] > 0 and not wipe:
                        tt = 0.
                        for s in range(3):
                            for o in range(3):
                                E[s, o] = w[s, o].sum(); tt += E[s, o]
                                if o == 2:
                                    mask[s, r - 1] = 0
                                    for h in range(6):
                                        if w[s, 2, h] > 0: mask[s, r - 1] |= 1 << h
                        E /= max(tt, 1e-300)
                    else: E[:] = 1.
                    for s in range(3):
                        for o in range(3):
                            if (tell[0] == 1 and s != sign[i, r]) or (tell[1] == 1 and o != worth[i, r]): E[s, o] = 0.
                    if tell[2] == 1:
                        z0, z1, z2 = 0., 0., 0.
                        for d in range(8): z0 += taste[i, r, d] * base[i, r, 0, d]; z1 += taste[i, r, d] * base[i, r, 1, d]; z2 += taste[i, r, d] * base[i, r, 2, d]
                        p6[:] = 0.; p6[:, LUT[(z0 > z1) * 4 + (z0 > z2) * 2 + (z1 > z2) * 1]] = 1.
                    elif r == 0 or keep[0] != 1 or wipe:
                        for s in range(3): closed(base[i, r], p6[s])
                    if keep[0] == 3 and t > 0 and not wipe:      # only what the last room told of the land is kept, and that for one room
                        al = np.ones((3, 3, 6)); pc = np.zeros(6)
                        for u in range(tl, t):
                            if en[u] == 3: continue
                            for j in range(3): pos[order[i, u, j]] = j
                            for s in range(3):
                                c = lamp[i, u] if s == 1 else (bell[i, u] if s == 2 else 0)
                                for o in range(3):
                                    for h in range(6):
                                        k = (h % 3 + c * (1 + h // 3)) % 3 if o < 2 else RK[h, 2 * c]; k = k if o == 1 else pos[k]
                                        if (k == en[u]) != (okk[u] == 1): al[s, o, h] = 0.
                        closed(base[i, r - 1], pc)
                        for s in range(3):
                            E[s, 0] = al[s, 0].sum() / 6; E[s, 1] = al[s, 1].sum() / 6; E[s, 2] = (al[s, 2] * pc).sum(); mask[s, :] = 63; mask[s, r - 1] = 0
                            for h in range(6):
                                if al[s, 2, h] > 0: mask[s, r - 1] |= 1 << h
                            if E[s, 2] <= 0: continue
                            for k in (r - 1, r):
                                for m in range(M):
                                    for a in range(3):
                                        x = 0.
                                        for d in range(8):
                                            if k == r - 1 and a == 0: t_[s, m, d] = np.random.normal()
                                        for d in range(8): x += t_[s, m, d] * base[i, k, a, d]
                                        z_[s, m, 3 * k + a] = x
                                if k == r - 1:
                                    if not onward(t_[s], z_[s], base[i], mask[s], r, M, mv): E[s, 2] = 0.
                            p6[s] = .05
                            for m in range(M): p6[s, LUT[(z_[s, m, 3 * r] > z_[s, m, 3 * r + 1]) * 4 + (z_[s, m, 3 * r] > z_[s, m, 3 * r + 2]) * 2 + (z_[s, m, 3 * r + 1] > z_[s, m, 3 * r + 2]) * 1]] += 1
                            p6[s] /= p6[s].sum()
                    if keep[0] == 1 and tell[2] == 0 and not wipe:
                        for s in range(3):
                            if E[s, 2] < 1e-7: E[s, 2] = 0.; dead[s] = 1
                            if dead[s] == 1: continue
                            if r > 0:
                                if not onward(t_[s], z_[s], base[i], mask[s], r, M, mv): E[s, 2] = 0.; dead[s] = 1; continue
                                p6[s] = .05
                            for m in range(M):
                                for a in range(3):
                                    x = 0.
                                    for d in range(8): x += t_[s, m, d] * base[i, r, a, d]
                                    z_[s, m, 3 * r + a] = x
                                if r > 0: p6[s, LUT[(z_[s, m, 3 * r] > z_[s, m, 3 * r + 1]) * 4 + (z_[s, m, 3 * r] > z_[s, m, 3 * r + 2]) * 2 + (z_[s, m, 3 * r + 1] > z_[s, m, 3 * r + 2]) * 1]] += 1
                            if r > 0: p6[s] /= p6[s].sum()
                    for s in range(3):
                        for h in range(6): w[s, 0, h] = E[s, 0] / 6; w[s, 1, h] = E[s, 1] / 6; w[s, 2, h] = E[s, 2] * p6[s, h]
            for j in range(3): pos[order[i, t, j]] = j
            # which act
            if brain == 0:
                GG[:] = 0.; tot[:] = 0.
                for s in range(3):
                    c = lamp[i, t] if s == 1 else (bell[i, t] if s == 2 else 0)
                    for o in range(3):
                        if E[s, o] <= 0: continue
                        for h in range(6):
                            if w[s, o, h] <= 0: continue
                            k = (h % 3 + c * (1 + h // 3)) % 3 if o < 2 else RK[h, 2 * c]; k = k if o == 1 else pos[k]
                            for b in range(2): x = PI[b, s, o] * w[s, o, h]; GG[b, k] += x; tot[b] += x
                PW[:] = 0.
                if tell[3] == 1:
                    for a in range(4): PW[:, a, wire[i, r, a]] = 1.
                else:
                    for a in range(4):
                        PW[0, a, a] = L0
                        for h in range(24): PW[1, a, PERMS[h, a]] += L1[h]
                nrm = 0.
                for b in range(2): nrm += tot[b] * (PW[b, 0, 0] + PW[b, 0, 1] + PW[b, 0, 2] + PW[b, 0, 3])
                for a in range(4):
                    pr = pl = inf = 0.
                    for j in range(3):
                        u = (PW[0, a, j] * GG[0, j] + PW[1, a, j] * GG[1, j]) / nrm; v = (PW[0, a, j] * tot[0] + PW[1, a, j] * tot[1]) / nrm; pr += u; pl += v
                        if beta > 0:
                            if u > 1e-12: inf -= u * math.log(u)
                            if v - u > 1e-12: inf -= (v - u) * math.log(v - u)
                    if beta > 0 and 1 - pl > 1e-12: inf -= (1 - pl) * math.log(1 - pl)
                    sc[a] = (1.5 * pr - .5 * pl if crit == 0 else pr) + beta * inf + 1e-7 * np.random.random()
                act = int(sc.argmax()); rest = int((PW[0, :, 3] * tot[0] + PW[1, :, 3] * tot[1] + 1e-9 * np.random.random(4)).argmax())
            else:
                c = 0 if habit[1] == 0 else (lamp[i, t] if habit[1] == 1 else (bell[i, t] if habit[1] == 2 else lamp[i, t] + 2 * bell[i, t])); want = -1; bad = 0
                for k in range(nm):
                    if mc[k] == c and mg[k] == 0: bad |= 1 << mk[k]
                for k in range(nm):
                    if mc[k] == c and mg[k] == 1: want = mk[k]; break
                if want < 0 and habit[3] == 1:
                    for k in range(nm):
                        if mg[k] == 1 and not (bad >> mk[k]) & 1: want = mk[k]; break
                if want < 0:
                    x = -1.
                    for k in range(3):
                        u = np.random.random() + (0. if (bad >> k) & 1 else 1.)
                        if u > x: x = u; want = k
                if habit[0] == 0: want = pos[want]
                for a in range(4): sc[a] = (1. * (wire[i, r, a] == want) if tell[3] == 1 else led[a, want]) + 1e-6 * np.random.random()
                act = int(sc.argmax()); rest = 0
                for a in range(4): sc[a] = (1. * (wire[i, r, a] == 3) if tell[3] == 1 else led[a, 3]) + 1e-6 * np.random.random()
                rest = int(sc.argmax())
            # what bends it
            if door and mod[3] > 0 and np.random.random() < mod[3] * mod[4] ** (doors - 1): still = int(mod[5])
            if mod[6] > 0 and t > 0 and -10 * dw > mod[6]: still = max(still, 1)
            if still > 0: act = rest; still -= 1
            elif np.random.random() < mod[0] * math.exp(-since / mod[1]) + mod[2] * (1 - S): act = np.random.randint(4)
            since += 1
            e = wire[i, r, act]; ok = e == best[i, t]; wrong[i, t] = not ok; acts[t] = act; en[t] = e; okk[t] = ok
            s0 = S; S = min(1., max(floor, S + (.15 if ok else (-.075 if e < 3 else 0.)) - (min(drain, .05) if t < mod[8] else drain))); belly[i, t] = S; dw = (1 - s0) ** 2 - (1 - S) ** 2
            if S <= 0: ends[i] = t + 1; belly[i, t:] = 0.; wrong[i, t + 1:] = 2; break
            # what is learnt
            led[act] = 0.; led[act, e] = 1.; seen = not (mod[7] > 0 and np.random.random() * mod[7] > 10 * abs(dw))
            if brain == 0:
                for lap in range(2):      # a second lap only if nothing fits any more (a lawless land): begin again and take this room into account
                    lo = t if lap == 0 else t0
                    if lap == 1: L0 = 1.; L1[:] = 1. / 24
                    x = 0.
                    for u in range(lo, t + 1):
                        if acts[u] != en[u]: L0 = 0.
                        for h in range(24):
                            if PERMS[h, acts[u]] != en[u]: L1[h] = 0.
                    if L0 + L1.sum() > 0: break
                for lap in range(2):
                    lo = t if lap == 0 else t0
                    if lap == 1:
                        E[:] = 1.; dead[:] = 1
                        for s in range(3):
                            closed(base[i, r], p6[s])
                            for h in range(6): w[s, 0, h] = w[s, 1, h] = 1. / 6; w[s, 2, h] = p6[s, h]
                        if keep[0] == 1:      # the taste starts afresh too
                            for s in range(3):
                                mask[s, :r] = 63; dead[s] = 0
                                for m in range(M):
                                    for d in range(8): t_[s, m, d] = np.random.normal()
                                    for a in range(3):
                                        x = 0.
                                        for d in range(8): x += t_[s, m, d] * base[i, r, a, d]
                                        z_[s, m, 3 * r + a] = x
                    for u in range(lo, t + 1):
                        if en[u] == 3 or not seen: continue
                        for j in range(3): pos[order[i, u, j]] = j
                        for s in range(3):
                            c = lamp[i, u] if s == 1 else (bell[i, u] if s == 2 else 0)
                            for o in range(3):
                                for h in range(6):
                                    if w[s, o, h] <= 0: continue
                                    k = (h % 3 + c * (1 + h // 3)) % 3 if o < 2 else RK[h, 2 * c]; k = k if o == 1 else pos[k]
                                    if (k == en[u]) != (okk[u] == 1): w[s, o, h] = 0.
                    if w.sum() > 0: break
            elif e < 3 and seen:
                c = 0 if habit[1] == 0 else (lamp[i, t] if habit[1] == 1 else (bell[i, t] if habit[1] == 2 else lamp[i, t] + 2 * bell[i, t])); q = order[i, t, e] if habit[0] == 0 else e; k = 0
                while k < nm:
                    if mk[k] == q and mc[k] == c:
                        for j in range(k, nm - 1): mk[j] = mk[j + 1]; mc[j] = mc[j + 1]; mg[j] = mg[j + 1]
                        nm -= 1
                    else: k += 1
                nm = min(nm + 1, habit[2])
                for j in range(nm - 1, 0, -1): mk[j] = mk[j - 1]; mc[j] = mc[j - 1]; mg[j] = mg[j - 1]
                mk[0] = q; mc[0] = c; mg[0] = ok

EVEN = np.full((2, 3, 3), 1 / 18.)
def childhood(eps=0.):
    """what a being knows of the kinds that has counted its childhood: the twelve lived ones, eps of its trust left for the six others"""
    p = np.zeros((2, 3, 3))
    for q in range(18): p[q % 2, q // 2 % 3, q // 6] = eps / 6 if q in NEVER else (1 - eps) / 12
    return p
def live(W, seed=1, M=600, mv=4, prior=EVEN, sage=True, tell=(0, 0, 0, 0), keep=(1, 1, 1, 0, 0), crit=0, beta=0., habit=(0, 0, 3, 0, 0, 1), mod=(0., 8., 0., 0., 1., 0., 0., 0.), drain=.05, floor=.2):
    n, T = W['n'], W['T']; wrong = np.zeros((n, T), np.int8); belly = np.zeros((n, T)); ends = np.zeros(n, np.int64)
    if not sage or keep[0] not in (1, 3) or tell[2] or keep[4]: M = 1
    _live(n, T, W['R'], W['rid'], W['wire'], W['sign'], W['worth'], W['taste'], W['base'], W['lamp'], W['bell'], W['order'], W['best'], seed * 1000003 % 2**31, M, mv, np.asarray(prior, float), 0 if sage else 1, np.array(tell, np.int64), np.array(keep, np.int64), crit, beta, np.array(habit, np.int64), np.array(tuple(mod) + (0.,) * (10 - len(mod)), float), drain, floor, wrong, belly, ends)
    return wrong, belly, ends
TOLD, LEARNS, FORGETS, HANDS, RULE = dict(tell=(1, 1, 1, 1)), {}, dict(keep=(0, 0, 0, 0, 0)), dict(keep=(0, 1, 0, 0, 0)), dict(keep=(1, 0, 0, 0, 0))
FIVE = dict(told=TOLD, learns=LEARNS, forgets_all=FORGETS, keeps_hands=HANDS, keeps_rule=RULE)
