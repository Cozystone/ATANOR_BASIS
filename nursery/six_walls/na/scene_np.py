"""scene.py (fourth make) once more in numpy, for the light copy of the brain (12-30 06:55, seat na).  n lives; the fast memory is one row of numbers a life."""
import numpy as np; f32 = np.float32; P0, SAME = 100., .9; un = lambda x: x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-6)
class Scene:
    def __init__(s, n, V, wide=256, few=.02, fade=.9, sharp=None, pic=64, tune=.03, seed=5, lot=False):
        g = np.random.default_rng(seed); s.R = un(g.normal(size=(wide, 8))).astype(f32); q = un(g.normal(size=(20000, 8))); s.th = np.quantile(q @ s.R.T, 1 - few); s.Rp = un(g.normal(size=(max(pic, 1), 8))).astype(f32); s.tp = np.quantile(q @ s.Rp.T, 1 - tune); s.mp = np.maximum(q @ s.Rp.T - s.tp, 0).mean(0).astype(f32); s.pic, s.fade, s.sharp = pic, fade, sharp if sharp is not None else 2. if pic else 4.
        s.n, s.V, s.w = n, V, wide; s.T = np.zeros((n, V + pic, wide), f32); s.P = np.repeat((np.eye(wide) * P0)[None], n, 0); s.just, s.at, s.held, s.face = np.zeros((n, wide)), np.zeros((n, wide)), np.zeros((n, V + pic), f32), np.zeros((n, pic), f32); s.lot, s.g = lot, g; s.way, s.saw = np.repeat(np.arange(wide)[None], n, 0), np.zeros((n, wide)); s.go = s.known = np.zeros(n)
    def enter(s, f, look, on=1.):      # f: n V (the memory), look: n K 8 -> f with what was held here, where the view is a known one
        n = s.n; c = un(np.maximum(look @ s.R.T - s.th, 0).sum(1))
        if s.lot: ch = ((c * s.saw).sum(1) < SAME) & (c.sum(1) > 0); s.way = np.where(ch[:, None], s.g.random((n, s.w)).argsort(1), s.way); s.saw = np.where(ch[:, None], c, s.saw); c = np.take_along_axis(c, s.way, 1)
        new = ((c * s.at).sum(1) < SAME) & (c.sum(1) > 0); s.go, s.known = np.zeros(n), np.ones(n); face = un((np.maximum(look @ s.Rp.T - s.tp, 0) - s.mp).sum(1)) if s.pic else s.face; f = f.copy()
        for i in np.nonzero(new)[0]:
            T, P, o, q = s.T[i], s.P[i], s.at[i], c[i]
            if o.sum() > 0: Pc = P @ o; l = max(float(o @ Pc), 1e-6); nz = np.nonzero(o)[0]; er = s.held[i] - T[:, nz] @ o[nz].astype(f32); T += np.outer(er, (Pc / l).astype(f32)); P -= np.outer(Pc, Pc) * max(l - 1, 0) / l ** 2
            nz = np.nonzero(q)[0]; said = T[:, nz] @ q[nz].astype(f32); sp = said[s.V:]; kn = min(max(float(sp @ face[i]), 0), 1) * min(max(float(sp @ face[i]) / max(np.linalg.norm(sp), 1e-6), 0), 1) if s.pic else min(max(1 - float(q @ P @ q) / P0, 0), 1)
            seen = np.minimum(q, 2 * s.just[i]).sum() / q.sum(); go = kn ** s.sharp * min(max(1 - seen, 0), 1); s.go[i], s.known[i] = go, kn; f[i] += go * on * (said[:s.V] - f[i]); s.at[i], s.face[i] = q, face[i]
        s.just = np.maximum(s.fade * s.just, c); return f
    def keep(s, f): s.held = np.concatenate([f, s.face], 1)
class Mem:      # the light copy's state <-> one row a life; `last` (this very moment) and the sound before are left out
    def __init__(m, st): m.shape = [x.shape[1:] for x in m.parts(st)]; m.size = [int(np.prod(z)) for z in m.shape]; m.V = sum(m.size); m.cut = np.cumsum([0] + m.size); m.h = m.size[0]
    def parts(m, st): h, SS, last, Sb, d, dv = st; return [h, SS, Sb, d['Lr'], d['Fe'], d['Pd'], d['Sp'], dv]
    def flat(m, st): return np.concatenate([x.reshape(len(x), -1) for x in m.parts(st)], 1).astype(f32)
    def back(m, f, st): x = [f[:, a:b].reshape(len(f), *z) for a, b, z in zip(m.cut, m.cut[1:], m.shape)]; h, SS, last, Sb, d, dv = st; return (x[0], x[1], last, x[2], {**d, 'Lr': x[3], 'Fe': x[4], 'Pd': x[5], 'Sp': x[6]}, x[7])
