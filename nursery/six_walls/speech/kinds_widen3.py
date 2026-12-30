"""kinds_life.py (12-30 10:34, speech): ONE CHILD, MANY HOMES: DOES WHAT SHE IS GIVEN MAKE HER TAKE MORE FROM THE NEXT?   numpy, her brain as born, its links still ; made out of kinds_np.py by mk_life.py.
The homes  as in kinds_np.py (six kinds, three in view ; one half of a look is the kind, the other half is dealt anew at every view), LOOKS long, one after another ; at every door all is new (values, names, food) and her memory is empty.  What half is the kind is the same all her life: half of the children live where it is the first four numbers, half where it is the last four.
What she keeps from home to home: her eye A (8 by 8), nothing else.
The law    (ways that say `guess`) at every touch she guesses, out of a quick sheet of this home, what the thing will be called and what it will feel like ; what came is written there at once ; and what she got wrong is laid back through the sheet upon the eye, a little (ETA .1, chosen with the bare learner of price_lesson2.py, no brain).  The law is the same for all ; only what reaches the ear differs.  Nothing about halves.
ways       names | loose (just as many words, any of the six by lot) | deaf (no word) ; with or without guess ; note: no mind
Exams      at the door of a home (or AT looks after it): a thing never met is given ONCE, then three lie there, SAME | LIKE | a stranger ; chance .50 of SAME among the two.   FOOD: fed her once, not a word.   CALL: named once in her hand, called while absent.
python kinds_life.py LIVES HOMES LOOKS SEED    env BRAIN WAYS ASK ETA AT TAG SWAP=h (from home h on the other half is the kind) KEEPW=1|0 BACK=0"""
import os, sys, glob, time, json; S_ = 'WORK/'; N, HOMES, T1, SEED = [int(x) for x in sys.argv[1:5]]; T = HOMES * T1; E = os.environ.get; os.environ.setdefault('OPENBLAS_NUM_THREADS', '1'); t0 = time.time()
EXPO = float(E('EXPO', 1)); WAYS = E('WAYS', 'names guess|loose guess|deaf guess|names|note names guess|note deaf guess').split('|'); ETA, SWAP, KEEPW, BACK = float(E('ETA', .1)), int(E('SWAP', 10 ** 6)), E('KEEPW', '1') == '1', float(E('BACK', 0)); NORM = E('NORM', '1') == '1'; BRAIN = E('BRAIN') or '4286'; AGES = [h * T1 + int(a) for h in range(HOMES) for a in E('AT', '0').split(',')]; ASK = int(E('ASK', 6)); AL, LAM = float(E('AL', .3)), float(E('LAM', .98)); KT, HAZ, TALK, FOOD, BELLY, VMIN, VMAX, WS = 6, .25, float(E('TALK', 0)), .3, .05, 2, 6, .8
import numpy as np, importlib.util as U; f32 = np.float32; sys.path.insert(0, S_ + 'mouth'); import ptnp
src = open(S_ + 'audit/mouth/port.py', encoding='utf-8').read().split("if __name__ == '__main__':")[0]; a_ = 'lamp = np.zeros((n, 1), np.float32); x = np'; assert src.count(a_) == 1; port = {}; exec(src.replace(a_, 'lamp = np.full((n, 1), LAMP, np.float32) if np.ndim(LAMP) == 0 else LAMP; x = np'), port); port['LAMP'] = 0.; beat, fresh, sg = (port[k] for k in ('beat', 'fresh', 'sg'))
q = U.spec_from_file_location('speech_ear', S_ + 'nursery/body/ear.py'); Ea = U.module_from_spec(q); q.loader.exec_module(Ea); W12 = np.stack([np.stack([Ea.shape(Ea.load(f)) @ Ea.MIX[:, :8] for f in sorted(glob.glob(S_ + f'nursery/body/ear/v2_w{w}_p*.wav'))]) for w in range(12)]); M0 = ptnp.load(S_ + 'nursery/body/ear/mean0.pt')
d_ = ptnp.load(S_ + f'nursery/out/snap/one5_yIL892ADGHKNPRJm_{BRAIN}_u300.pt'); port['P'].update({k: np.asarray(d_[k], f32) for k in port['P'] if k in d_}); LINKS = E('LINKS', ''); d9 = ptnp.load(LINKS.split('#')[0])[int(LINKS.split('#')[1])] if LINKS else {}; port['P'].update({k: np.asarray(d9[k], f32).reshape(port['P'][k].shape) for k in port['P'] if k in d9}); port['OPEN'] = np.repeat(sg(port['P']['bank.ear']), port['CB'], axis=1)
M = len(WAYS); n = M * N; i = np.arange(n); has = lambda k: np.repeat([k in w.split(' ') for w in WAYS], N); LAW, LOOKS, LOOSE, DEAF, NOTE, GUESS = has('law'), has('looks'), has('loose'), has('deaf'), has('note'), has('guess'); CROSS, THIRD, FEW = has('cross'), has('third'), has('few'); ONEW = has('onew'); ONE = has('one') | ONEW; PALE = has('fade'); WORTH = has('worth'); EYES3 = has('eyes'); STEP = np.where(has('still'), 0., np.where(has('quick'), .3, ETA)); KE = 3 if EYES3.any() else 1; SWAPS = int(E('SWAPS', 0)); LT, MAR = float(E('LT', .95)), float(E('MAR', 1.05)); rs = np.random.RandomState(SEED); same = lambda x: np.tile(x, (M,) + (1,) * (np.ndim(x) - 1)); by = lambda x: np.asarray(x, float).reshape(M, N).sum(1); whole = lambda s: 1 - (1 - s) ** 2; un1 = lambda x: x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-9); E4 = np.eye(4, dtype=f32)
# ---- the home
def apart(r, m, near, old=None):      # m values of a half (4 numbers of size one) for every life, none nearer than `near` to another nor to the old ones
    out = np.zeros((N, 0, 4)) if old is None else old; k0 = out.shape[1]
    for _ in range(m):
        c = un1(r.randn(N, 120, 4)); w = np.einsum('nkd,nmd->nkm', c, out).max(2) if out.shape[1] else np.zeros((N, 120)) - 1; j = np.where((w < near).any(1), (w < near).argmax(1), w.argmin(1)); out = np.concatenate([out, c[np.arange(N), j][:, None]], 1)
    return out[:, k0:]
PAIR = E('PAIR', '0') == '1'
def pairs(r): f = lambda m: (lambda a0, st: np.stack([np.stack([np.cos(a0 + st * j), np.sin(a0 + st * j)], 1) for j in range(m)], 1))(r.rand(N) * 6.283, 6.283 / m); a, b = f(3), f(2); return np.stack([np.concatenate([a[:, j // 2], b[:, j % 2]], 1) / 2 ** .5 for j in range(6)], 1)
shape_is = np.arange(N) % 2 == 1; TURN = np.linalg.qr(rs.randn(N, 8, 8))[0] if E('TURN', '0') == '1' else np.repeat(np.eye(8)[None], N, 0); kinds, others = pairs(rs) if PAIR else apart(rs, KT, .5), apart(rs, KT, .5); word = same(rs.rand(N, 12).argsort(1))      # her six names are the first six; the seventh is the new one
def look(k, o): x = np.where(shape_is[:, None, None], np.concatenate([o, k], 2), np.concatenate([k, o], 2)); return un1(np.einsum('nij,nmj->nmi', TURN, x) + .15 * rs.randn(N, x.shape[1], 8) / 8 ** .5).astype(f32)      # (N, m, 4) twice -> (N, m, 8)
dl = [None]
def deal(): dl[0] = rs.rand(N, KT).argsort(1); return others[np.arange(N)[:, None], dl[0]]
# ---- her ear, her eye, her worth
cells = lambda x: (lambda c: (c[:, :, None] * c[:, None, :]).reshape(len(x), 81))(np.concatenate([x / np.sqrt((x * x).sum(1, keepdims=True) + .01), np.zeros((len(x), 1))], 1)); c1 = lambda x: (lambda c: (c[:, :, None] * c[:, None, :]).reshape(len(x), 81))(np.concatenate([un1(x), np.ones((len(x), 1))], 1) / 2 ** .5); kk = lambda k_: k_ / (.05 + k_ * k_)
B = dict(st=fresh(n), R=np.zeros((n, 9, 81), f32), S=np.zeros((n, 8, 8)), L=np.repeat(np.eye(8)[None], n, 0), W=np.zeros((n, 81)), heard=np.zeros((n, 12)), mean=np.zeros((n, 12, 8)), pend=np.zeros((n, 8)), pk=np.zeros(n), mu=np.zeros((n, 8)), tn=np.zeros((n, 8)), on=np.zeros((n, 8)), named=np.zeros(n), N=np.zeros((n, 9, 8)), tm=np.full(n, .2), tv=np.full(n, .16), T=np.zeros((n, 8)), mg=np.full(n, .2), cg=np.full(n, .05), vg=np.full(n, .04), Lk=np.tile(np.eye(8), (n, KE, 1, 1)), Nk=np.zeros((n, KE, 9, 8)), tr=np.zeros((n, KE)), hot=np.zeros(n, int), N2=np.zeros((n, 8, 81)))      # all she carries
REST = np.zeros((n, 17), f32); REST[:, 11] = REST[:, 15] = 1.; pick = lambda m, a, b: tuple(np.where(m.reshape(-1, *[1] * (x.ndim - 1)), x, y).astype(x.dtype) for x, y in zip(a, b))
def see(x): return un1(np.einsum('nij,nj->ni', B['L'], x)).astype(f32) if x.ndim == 2 else un1(np.einsum('nij,nmj->nmi', B['L'], x)).astype(f32)
def ear(w):
    on = w >= 0; k = np.maximum(w, 0); x = W12[k, same(rs.randint(0, 9, N))]; B['heard'][i, k] += on; B['mean'][i, k] += ((x - B['mean'][i, k]) / np.clip(B['heard'][i, k], 1, 20)[:, None]) * on[:, None]; kn = (B['heard'] > 0).astype(float); c = np.minimum(B['heard'].sum(1), 60)[:, None]; off = (20 * M0 + c * (B['mean'] * kn[..., None]).sum(1) / np.maximum(kn.sum(1, keepdims=True), 1)) / (20 + c); return (1.4 * un1(x - off)).astype(f32) * on[:, None]
def look_at(X, store, said, lamp, tx, fl, u):      # X: three looks as they are; tx: the look her hand holds (0: none); fl: place, act, food
    global B
    said = np.where(DEAF, -1, said); lamp = lamp & ~DEAF; y = ear(said); on = said >= 0; tch = np.abs(tx).sum(1) > 0; V = see(X); felt = np.concatenate([np.where(tch[:, None], see(tx), 0), fl], 1).astype(f32); port['LAMP'] = lamp[:, None].astype(f32); lg, s2 = beat(V, store, y, felt, B['st']); port['LAMP'] = 0.; c = cells(y); call = (B['R'] @ c[..., None])[..., 0]; firm = np.clip(call[:, 8], 0, 1.2); pic = call[:, :8] / np.maximum(firm, .3)[:, None]
    # what the last touch taught: the worth of the telling; the name; (only with the law) what does not matter
    p = see(B['pend']); hit = tch & (np.abs(B['pend']).sum(1) > 0) & ((see(tx) * p).sum(1) > .8); e = fl[:, 8] / 3 - (B['W'] * c1(p)).sum(1) * B['pk']; B['W'] = B['W'] + (WS * e * kk(B['pk']) * hit)[:, None] * c1(p); B['pend'] = B['pend'] * ~hit[:, None]
    w = on & tch & ~lamp; B['named'] = B['named'] + w; gs = GUESS & tch; ta = fl[:, 8] / 3; dm = ta - B['tm']; B['tm'] = B['tm'] + .02 * dm * tch; B['tv'] = B['tv'] + .02 * (dm * dm - B['tv']) * tch
    nm_ = un1(y.astype(float)) * (w & gs)[:, None]; ge = (B['T'] * nm_).sum(1); dg = ge - B['mg']; hd = w & gs; B['mg'] = B['mg'] + .02 * dg * hd; B['cg'] = B['cg'] + .02 * (dm * dg - B['cg']) * hd; B['vg'] = B['vg'] + .02 * (dg * dg - B['vg']) * hd; B['T'] = np.where(hd[:, None], .97 * B['T'] + .8 * (ta - ge)[:, None] * nm_, B['T']); wn = np.where(WORTH, np.clip(B['cg'] / (B['vg'] + .01), 0, 1), 1.)
    if gs.any():      # what will it be called, what will it feel like ?
        hear = np.concatenate([np.repeat(w[:, None], 8, 1), np.ones((n, 1), bool)], 1) * gs[:, None]; want = np.concatenate([y / 1.4 * wn[:, None] ** .5, np.where((WORTH | NORM)[:, None], fl[:, 8:9] / 3 / np.sqrt(np.maximum(B['tv'], .02))[:, None], 1.4 * fl[:, 8:9] / 3)], 1); z = un1(np.einsum('nkij,nj->nki', B['Lk'], tx.astype(float))); er = (want[:, None] - np.einsum('nkqd,nkd->nkq', B['Nk'], z)) * hear[:, None]
        B['tr'] = np.where(gs[:, None], LT * B['tr'] + (1 - LT) * (er ** 2).sum(2), B['tr']); B['hot'] = np.where(EYES3 & gs & (B['tr'][i, B['hot']] > B['tr'].min(1) * MAR), B['tr'].argmin(1), B['hot']); h9 = B['hot']; zh = z[i, h9]; bk = np.einsum('nqd,nq->nd', B['Nk'][i, h9], er[i, h9]); bk -= zh * (zh * bk).sum(1, keepdims=True); A_ = B['Lk'][i, h9] + STEP[:, None, None] * bk[:, :, None] * tx[:, None]; Lk = B['Lk'].copy(); Lk[i, h9] = A_ * 8 ** .5 / np.linalg.norm(A_, axis=(1, 2), keepdims=True); B['Lk'] = Lk; B['L'] = Lk[i, h9]
        c2 = c1(zh); B['N2'] = B['N2'] + .8 * ((y / 1.4 - np.einsum('nqd,nd->nq', B['N2'], c2)) * hear[:, :8])[:, :, None] * c2[:, None]
        B['Nk'] = np.where((PALE & gs)[:, None, None, None], .95, 1.) * B['Nk'] + .8 * er[..., None] * z[:, :, None]
    d = np.where(LOOKS[:, None], tx - B['mu'], tx - pic) * (w & (LOOKS | (firm > .3)) & LAW)[:, None]; B['mu'] = B['mu'] + (.05 * tch)[:, None] * (tx - B['mu']); did = np.abs(d).sum(1) > 0
    if did.any(): S = B['S'].copy(); S[did] = LAM * S[did] + d[did][:, :, None] * d[did][:, None]; v, r = np.linalg.eigh(S[did]); L = B['L'].copy(); L[did] = np.einsum('nij,nj,nkj->nik', r, (AL / (AL + np.maximum(v, 0))) ** EXPO, r); B['L'], B['S'] = L, S
    g = (.2 + .8 * (1 - np.minimum(firm, 1))) * w; B['R'] = (B['R'] * .999 + ((np.concatenate([tx, np.ones((n, 1))], 1) - call) * g[:, None])[..., None] * c[:, None]).astype(f32)
    im = lamp & (firm > .3)
    if im.any():
        p = see(pic); k = np.minimum(firm, 1) ** 4; gk = (B['W'] * c1(p)).sum(1); sn = np.abs(gk) < .05; cv = (V * p[:, None]).sum(2); at, isv = cv.argmax(1), cv.max(1) > .8; pl = same(rs.randint(0, 3, N)); s3 = s2; O = np.zeros((n, 8), f32); B['pend'] = np.where(im[:, None], pic, B['pend']); B['pk'] = np.where(im, k, B['pk'])
        for g_ in range(3): p_ = np.where(isv, at, (pl + g_) % 3); V2 = V.copy(); V2[i, p_] = p; fi = np.where(sn[:, None], REST, np.concatenate([p, E4[p_], E4[p_], (3 * gk * k)[:, None]], 1)).astype(f32); port['LAMP'] = sn.astype(f32)[:, None]; lh, s3 = beat(np.where(sn[:, None, None], V2, V), store, O, fi, s3); port['LAMP'] = 0.      # she lives through it as her own touch
        l3, s4 = beat(V, store, O, REST, s3); hd = isv & ~sn; lg = np.where(im[:, None], np.where(hd[:, None], lh, l3), lg); s3 = pick(hd, s3, s4); s2 = pick(im, s3, s2)
    if NOTE.any():      # no mind: two notes
        B['on'] = np.where((fl[:, 8] > 0)[:, None], tx, np.where((tch & ((see(tx) * see(B['on'])).sum(1) > .75))[:, None], 0, B['on'])); B['tn'] = np.where((im | (tch & ((see(tx) * see(B['tn'])).sum(1) > .75)))[:, None], np.where(im[:, None], pic, 0), B['tn']); fits = [np.where(np.abs(B[x]).sum(1) > 0, 1., 0.)[:, None] * (V * see(B[x])[:, None]).sum(2) for x in ('tn', 'on')]; w_ = np.where(fits[0].max(1) > .75, fits[0].argmax(1), np.where(fits[1].max(1) > .75, fits[1].argmax(1), (u * 3).astype(int))); lg = np.where(NOTE[:, None], -20 + 40 * E4[w_], lg)
    B['st'] = s2; pr = np.exp(lg - lg.max(1, keepdims=True)); pr /= pr.sum(1, keepdims=True); return np.minimum((pr.cumsum(1) < u[:, None]).sum(1), 3), pr
# ---- the exams, in a branch that is thrown away
EYES = {}; WN = {}; RES = {}; cp = lambda x: tuple(y.copy() for y in x) if isinstance(x, tuple) else x.copy()
def exam(age):
    global B, rs
    keep, rs0 = B, rs; rs = np.random.RandomState(SEED + 777 + age); none = np.full(n, -1); no = np.zeros(n, bool); z8, z9 = np.zeros((n, 8), f32), REST[:, 8:]; hungry = np.full(n, .4, f32); out = np.zeros((3, 4, n)); u = lambda: same(rs.rand(N))      # out: call, no call, food  x  SAME, LIKE, stranger, rests: how likely she goes there
    for g in range(ASK):
        k, o = pairs(rs)[:, [0, 1, 5]] if PAIR else apart(rs, 3, .5, kinds), apart(rs, 3, .5, others); jj = rs.rand(N, KT).argsort(1)[:, :4]; oth = look(kinds[np.arange(N)[:, None], jj], others[np.arange(N)[:, None], rs.rand(N, KT).argsort(1)[:, :4]]); e1 = look(k[:, :1], o[:, :1]); three = look(k, np.stack([o[:, 1], o[:, 0], o[:, 2]], 1)); pl = rs.rand(N, 3).argsort(1); X3 = same(three[np.arange(N)[:, None], pl]); h = same(rs.randint(0, 3, N)); first = oth[:, :3].copy(); first[np.arange(N), h[:N]] = e1[:, 0]; X1, X2 = same(first), same(oth[:, 1:])
        for x in range(3):
            B = {a: cp(b) for a, b in keep.items()}; B['pend'] = np.zeros((n, 8)); fl = np.concatenate([E4[h], E4[h], np.full((n, 1), 3. if x == 2 else 0.)], 1); new = word[:, KT]
            look_at(X1, hungry, new if x < 2 else none, no, same(e1[:, 0]), fl, u()); look_at(X2, hungry, none, no, z8, z9, u()); look_at(X2, hungry, new if x == 0 else none, ~no if x == 0 else no, z8, z9, u()); look_at(X2, hungry, none, no, z8, z9, u()); _, pr = look_at(X3, hungry, none, no, z8, z9, u())
            for c in range(3): out[x, c] += pr[i, (same(pl) == c).argmax(1)] / ASK
            out[x, 3] += pr[:, 3] / ASK
    B, rs = keep, rs0; Lk = B['L'] @ same(TURN); col, shp = np.linalg.norm(Lk[:, :, :4], axis=(1, 2)), np.linalg.norm(Lk[:, :, 4:], axis=(1, 2)); si = same(shape_is.astype(float)) > 0; RES[age] = (out.reshape(3, 4, M, N), B['named'].reshape(M, N).mean(1), np.stack([np.where(si, shp, col).reshape(M, N).mean(1), np.where(si, col, shp).reshape(M, N).mean(1)]))
# ---- her life
def door():      # another home: everything new, her memory empty ; her eye and her ear's ground stay
    global kinds, others, word, X6, O6, shape_is
    if h_ == SWAP or SWAPS and h_ % SWAPS == 0: shape_is = ~shape_is
    kinds, others, word = pairs(rs) if PAIR else apart(rs, KT, .5), apart(rs, KT, .5), same(rs.rand(N, 12).argsort(1)); z_ = fresh(n)
    B.update(st=z_, R=np.zeros((n, 9, 81), f32), W=B['W'] if KEEPW else np.zeros((n, 81)), pend=np.zeros((n, 8)), pk=np.zeros(n), tn=np.zeros((n, 8)), on=np.zeros((n, 8)), Nk=np.zeros((n, KE, 9, 8)), N2=np.zeros((n, 8, 81)), T=np.zeros((n, 8))); X6 = same(look(kinds, deal())); O6 = same(dl[0])
cnt = np.zeros((n, KT)); WID, MARG, KEPT = [], [], []
def widen():
    k6, o6 = same(kinds), same(others); q = cnt * (1 + 1e-3 * same(rs.rand(N, KT))); j = q.argmax(1) if E('MOSTLY', '1') == '1' else q.argmax(1); ok = cnt[i, j] > 0; ids = i; near = None
    c = un1(rs.randn(N, 4000, 4)); kj = np.stack([kinds] * M).reshape(n, KT, 4)[i, j]; cs = np.einsum('nmd,nd->nm', same(c), kj); mx = np.einsum('nmd,nkd->nmk', same(c), k6); mx[i[:, None], np.arange(4000)[None], j[:, None]] = -1; far = mx.max(2) < .45; good = (cs > .6) & (cs < .8) & far; p = good.argmax(1); kn = same(c)[i, p]; ok &= good.any(1); nw = (np.maximum(cs, mx.max(2)) < .3); p2 = nw.argmax(1); knew = same(c)[i, p2]; ok &= nw.any(1)
    onew = un1(rs.randn(N, 3, 4)); onew = same(onew); dj = o6[i, O6[i, j]]
    pt = lambda k, o: un1(np.where(same(shape_is)[:, None], np.concatenate([o, k], 1), np.concatenate([k, o], 1)) + .15 * same(rs.randn(N, 8)) / 8 ** .5)
    kn_ = (B['heard'] > 0).astype(float); c0 = np.minimum(B['heard'].sum(1), 60)[:, None]; off = (20 * M0 + c0 * (B['mean'] * kn_[..., None]).sum(1) / np.maximum(kn_.sum(1, keepdims=True), 1)) / (20 + c0); Y = un1(W12.mean(1)[None] - off[:, None])      # how each of twelve words sounds to her
    h9 = B['hot']
    f_ = c1 if E('CELLS', '0') == '1' else (lambda v: v)
    def says(x, Nk): z = f_(un1(np.einsum('nij,nj->ni', B['Lk'][i, h9], x))); g = np.einsum('nqd,nd->nq', Nk[:, :8], z); f = np.linalg.norm(g, axis=1); cw = np.einsum('nwd,nd->nw', Y, un1(g)); w = cw.argmax(1); q_ = np.sort(cw, 1); MARG.append(np.stack([f, q_[:, -1], q_[:, -1] - q_[:, -2], f * (q_[:, -1] - q_[:, -2])])); return np.where(f > .25, w, -1), f
    Nk = (B['N2'] if E('CELLS', '0') == '1' else B['Nk'][i, h9]).copy(); wj, wn = word[i, j], word[:, KT]; tests = [pt(kj, onew[:, 0]), pt(kn, onew[:, 1]), pt(knew, dj), pt(knew, onew[:, 2])]; res = []
    MARG.clear()
    for x in tests: w, f = says(x, Nk); known = (word[:, :KT] == w[:, None]).any(1); res.append(np.stack([w == wj, known & (w != wj), w < 0, f]))
    KEPT.append(np.array(MARG[:4]))
    for times in range(int(E('TIMES', 3))):      # the parent says its right name while she holds it ; TURNS=1: and the old one's name after it
        for kk_, w_ in ((kn, wn), (kj, wj))[:1 + (E('TURNS', '0') == '1')]: x = pt(kk_, same(un1(rs.randn(N, 4)))); z = f_(un1(np.einsum('nij,nj->ni', B['Lk'][i, h9], x))); Nk[:, :8] += .8 * (Y[i, w_] - np.einsum('nqd,nd->nq', Nk[:, :8], z))[:, :, None] * z[:, None]
        w, f = says(pt(kn, same(un1(rs.randn(N, 4)))), Nk); w2, _ = says(pt(kj, same(un1(rs.randn(N, 4)))), Nk); res.append(np.stack([w == wj, w == wn, w < 0, w2 == wj]))
    WID.append((np.array(res, float), ok))
h_ = 0
store = np.full(n, .7, f32); food = same(rs.randint(0, KT, N)); left = same(rs.randint(VMIN, VMAX + 1, N)); tab = same(rs.rand(N, KT).argsort(1)[:, :3]); tell = food.copy(); met = np.full(n, -1); tx, fl = np.zeros((n, 8), f32), REST[:, 8:].copy(); metO = np.zeros(n, int); PARTS = HOMES; w_on, w_i, SI, SC = np.zeros(n, bool), np.zeros(n), np.zeros((HOMES, M)), np.zeros((HOMES, M)); bel, eat, rst = np.zeros((PARTS, M)), np.zeros((PARTS, M)), np.zeros((PARTS, M)); X6 = same(look(kinds, deal()))
O6 = same(dl[0]); kinds0, others0 = kinds.copy(), others.copy()
for t in range(T + 1):
    if t and t % T1 == 0 and t < T: old = dict(B={a: cp(b) for a, b in B.items()}, v=[cp(x) for x in (food, left, tab, tell, met, tx, fl, store, w_on, w_i, word, X6, O6, metO)]); h_ = t // T1; door(); food = same(rs.randint(0, KT, N)); left = same(rs.randint(VMIN, VMAX + 1, N)); tab = same(rs.rand(N, KT).argsort(1)[:, :3]); tell = food.copy(); met = np.full(n, -1); tx, fl = np.zeros((n, 8), f32), REST[:, 8:].copy(); store = np.full(n, .5, f32); w_on = np.zeros(n, bool)
    if t in AGES: exam(t); EYES[t] = B['L'].astype(f32).copy(); WN[t] = np.clip(B['cg'] / (B['vg'] + .01), 0, 1).reshape(M, N).mean(1)
    if t and t % T1 == 0 and t < T and ONE.any():      # the twins who never moved go back home
        sel = lambda m, a, b: tuple(sel(m, x, y) for x, y in zip(a, b)) if isinstance(a, tuple) else np.where(m.reshape(-1, *[1] * (a.ndim - 1)), a, b).astype(b.dtype)
        for a in B: B[a] = sel(ONE & ~ONEW, old['B'][a], B[a])
        food, left, tab, tell, met, tx, fl, store, w_on, w_i, word, X6, O6, metO = [sel(ONE, a, b) for a, b in zip(old['v'], (food, left, tab, tell, met, tx, fl, store, w_on, w_i, word, X6, O6, metO))]
    if t and (t % T1 == T1 - 1): widen()
    if t == T: break
    if t % T1 == 0: cnt[:] = 0
    lamp = tell >= 0; say = np.where(lamp, tell, met); any_ = same(rs.randint(0, KT, N)); z1, z2 = same(rs.rand(N)), same(rs.rand(N)); say = np.where(CROSS & (say >= 0), np.where(lamp, any_, metO), say); say = np.where(THIRD & (say >= 0) & (z1 < 1 / 3), any_, say); say = np.where(FEW & ~lamp & (z2 > .25), -1, say); say = np.where(LOOSE & (say >= 0), any_, say); say = np.where(~lamp & same(rs.rand(N) < TALK), same(rs.randint(0, KT, N)), say); said = np.where(say >= 0, word[i, np.maximum(say, 0)], -1); X = X6[i[:, None], tab]
    a, _ = look_at(X, store, said, lamp, tx, fl, same(rs.rand(N))); met = np.where(a < 3, tab[i, np.minimum(a, 2)], -1); metO = np.where(met >= 0, O6[i, np.maximum(met, 0)], 0); cnt[i, np.maximum(met, 0)] += met >= 0; fed = met == food; dv = np.where(fed, FOOD, 0.); store = np.clip(store + dv - BELLY, .2, 1.).astype(f32); tx = np.where((a < 3)[:, None], X[i, np.minimum(a, 2)], 0).astype(f32); fl = np.concatenate([E4[a], E4[a], dv[:, None] * 10], 1).astype(f32); pt = t * PARTS // T; bel[pt] += by(whole(store)); eat[pt] += by(fed); rst[pt] += by(a == 3)
    sn_ = (tab == food[:, None]).any(1); w_i += w_on & sn_; dn_ = w_on & fed; SI[pt] += by(w_i * dn_); SC[pt] += by(dn_); w_on &= ~fed
    moved = fed & same(rs.rand(N) < HAZ); r = same(rs.rand(N, KT)); r = np.where((np.arange(KT)[None, None] == tab[:, :, None]).any(1), -1., r); food = np.where(moved, r.argmax(1), food); tell = np.where(moved, food, -1); w_on |= moved; w_i = np.where(moved, 0, w_i); left = left - 1; ch = left <= 0; tab2 = same(rs.rand(N, KT).argsort(1)[:, :3]); left = np.where(ch, same(rs.randint(VMIN, VMAX + 1, N)), left); new6 = same(look(kinds, deal())); p6 = same(dl[0]); d0 = rs.rand(N, KT).argsort(1); new6 = np.where(ONE[:, None, None], same(look(kinds0, others0[np.arange(N)[:, None], d0])), new6); p6 = np.where(ONE[:, None], same(d0), p6); O6 = np.where(ch[:, None], p6, O6); tab = np.where(ch[:, None], tab2, tab); X6 = np.where(ch[:, None, None], new6, X6)
f2 = lambda v: ' '.join('%.2f' % x for x in v); Qn = T / PARTS * N; two = lambda o: o[0] / np.maximum(o[0] + o[1], 1e-9)
print(f"kinds, {HOMES} homes of {T1} looks | {'the home child' if BRAIN == '4286' else 'birth ' + BRAIN}{' with the links ' + '/'.join(LINKS.split('/')[-2:]) if LINKS else ''}, memory empty | {N} lives a way, {T} looks, dice {SEED} | step of the eye {ETA:g}, back {BACK:g}, the other way round from home {SWAP}, worth of telling kept {KEEPW}, teachers weighed by their spread {NORM}, kinds of two faces {PAIR}, turns at every {SWAPS} homes | {time.time() - t0:.0f} s")
for m, k in enumerate(WAYS): print(f'{k:16s} | wholeness {f2(bel[:, m] / Qn)} | eats {f2(eat[:, m] / Qn)} | rests {f2(rst[:, m] / Qn)} | after a move, looks with the new food before her until she takes it {f2(SI[:, m] / np.maximum(SC[:, m], 1))}')
print('one thing given once, of values she never met; then SAME kind among SAME and LIKE (chance .50; homes where the colour is the kind, where the shape is) and how often she goes to either | (named touches so far) | how much of the half that is the kind she sees, and of the other (2 2 at birth)')
for x, nm in ((2, 'fed once, no word'), (0, 'called'), (1, 'not called')):
    for m, k in enumerate(WAYS): print(f"  {nm:18s} {k:18s} at the doors " + ' '.join('%.2f' % float(two(RES[a][0][x, :, m].mean(1))) for a in AGES))
json.dump(dict(ways=WAYS, ages=AGES, res=[RES[a][0].round(4).tolist() for a in AGES], named=[RES[a][1].tolist() for a in AGES], sees=[RES[a][2].tolist() for a in AGES], bel=(bel / Qn).tolist(), eat=(eat / Qn).tolist(), rest=(rst / Qn).tolist(), slow=(SI / np.maximum(SC, 1)).tolist()), open(S_ + f"mouth/kwiden_{BRAIN}_{SEED}{E('TAG', '')}.json", 'w')); print(f'{time.time() - t0:.0f} s')

np.savez_compressed(S_ + f"mouth/kwiden_{BRAIN}_{SEED}{E('TAG', '')}_eyes.npz", eyes=np.stack([EYES[a] for a in AGES]), ways=np.array(WAYS), lives=N, dice=SEED, birth=BRAIN)

print('what a name is worth to her (slope), at the doors'); [print(f'  {k:26s} ' + ' '.join('%.2f' % WN[a][m] for a in AGES)) for m, k in enumerate(WAYS)]

json.dump(dict(hot=[0]), open(os.devnull, 'w'))

Z = np.array([w[0] for w in WID]); K = np.array([w[1] for w in WID]).astype(float); half = len(Z) // 2      # homes, tests, 4, n
sh = lambda a, m, lo, hi: (a[lo:hi] * K[lo:hi]).reshape(hi - lo, M, N)[:, m].sum() / max(K[lo:hi].reshape(hi - lo, M, N)[:, m].sum(), 1)
for lo, hi, nm in ((0, 2, 'homes 1-2'), (half, len(Z), 'late homes')):
    for m, w in enumerate(WAYS): print(f'{nm:10s} {w:26s} | ' + ' | '.join(f"{q} her word for it .{100 * sh(Z[:, j, 0], m, lo, hi):02.0f} another word .{100 * sh(Z[:, j, 1], m, lo, hi):02.0f} silent .{100 * sh(Z[:, j, 2], m, lo, hi):02.0f}" for j, q in enumerate(('SAME', 'NEAR', 'DRESS', 'NEW'))) + ' | told right 1 2 3 .. times: still the old word ' + ' '.join('%.2f' % sh(Z[:, 4 + j, 0], m, lo, hi) for j in range(int(E('TIMES', 3)))) + ', the right one ' + ' '.join('%.2f' % sh(Z[:, 4 + j, 1], m, lo, hi) for j in range(int(E('TIMES', 3)))) + ', the old thing keeps its name ' + ' '.join('%.2f' % sh(Z[:, 4 + j, 3], m, lo, hi) for j in range(int(E('TIMES', 3)))))

Q = np.array(KEPT)[half:]; ok_ = K[half:] > 0      # homes, tests, (firmness, nearness of the best word, how far it leads the next, both), n
auc = lambda a, b: float((a[:, None] > b[None]).mean() + .5 * (a[:, None] == b[None]).mean())
for m, w in enumerate(WAYS):
    sl = slice(m * N, (m + 1) * N); g = lambda t, k: Q[:, t, k, sl][ok_[:, sl]]
    print(f'KNOWS THAT SHE DOES NOT KNOW {w:20s} | ' + ' | '.join(f'{nm}: SAME {np.median(g(0, k)):.2f} NEAR {np.median(g(1, k)):.2f} DRESS {np.median(g(2, k)):.2f} NEW {np.median(g(3, k)):.2f}, SAME over NEW {auc(g(0, k), g(3, k)):.2f}, NEAR over NEW {auc(g(1, k), g(3, k)):.2f}' for k, nm in enumerate(('firmness', 'nearness', 'lead', 'firmness x lead'))))

for m, w in enumerate(WAYS):
    sl = slice(m * N, (m + 1) * N); g = lambda t, k: Q[:, t, k, sl][ok_[:, sl]]
    for k, nm, ths in ((1, 'speaks only if the word is this near', (.75, .8, .85, .9)), (2, 'speaks only if it leads the next by', (.1, .15, .2, .25))): print(f'{nm} | {w:18s} | ' + ' | '.join(f'{th:g}: speaks of SAME {np.mean(g(0, k) > th):.2f} NEAR {np.mean(g(1, k) > th):.2f} DRESS {np.mean(g(2, k) > th):.2f} NEW {np.mean(g(3, k) > th):.2f}' for th in ths))
