"""Side by side: old grow41 code against fast.py on the same seeds.   python check.py lock|free|exam|rooms ...
lock  the old being lives; the fast being gets the same worlds and, whenever its own act differs, is put back on the old act by copying the old state
      (so EVERY beat is a fair comparison). Counts: act differences, their score margin, and the largest gap of every quantity.
free  both live on their own; reports the first beat at which anything differs, per lineage."""
import boot, sys, time, json
import numpy as np, torch
import grow41 as G, fast as Fa
from grow41 import M, W, sw, room
from world32 import Rooms
def beat(c, w):
    x = M.sense9(w.picture(), c.r, w.store, c.last, w.body()); a = c.act(x); al = w.alive.clone(); st = w.store.clone(); dr, hit, _ = w.step(a); c.feel(a, al, dr, hit >= 0); return x, a, al, hit
def make(tag, n, seed, kind): return Fa.small(Rooms, n, seed) if kind == 'rooms' else Fa.small(room, n, seed, 'color')
def lock(tags, n, T, seed, kind, arm='grown'):
    c0 = [G.model(t) for t in tags]; th = [Fa.theta(t, arm) for t in tags]; K = len(tags)
    cs = [G.being(c, n, h) for c, h in zip(c0, th)]; ws = [make(t, n, seed + j, kind) for j, t in enumerate(tags)]
    cf = [G.being(c, n, h) for c, h in zip(c0, th)]; wf = [make(t, n, seed + j, kind) for j, t in enumerate(tags)]
    Fa._ENG.clear(); s = Fa.engine(K, n); s.trace_lg = torch.zeros(s.N, 9, device=G.M.DEV); s.load(cf, wf); gap = {}; flips = []; tot = 0; near = 0; exact = dict(x=0, h=0); margins = []
    cat = lambda f: torch.cat([f(c) for c in cs]); ncat = lambda k: np.concatenate([getattr(w, k) for w in ws])
    for t in range(T):
        s.think(); d = s.wait().copy(); r = [beat(c, w) for c, w in zip(cs, ws)]; x, a, al, hit = (torch.cat(v) for v in zip(*r)); tot += int(al.sum())
        top = s.trace_lg.topk(2, 1).values; mg = (top[:, 0] - top[:, 1]); margins.append(mg[al].cpu()); dif = (a != s.a) & al
        if dif.any(): flips += [(t, int(i), float(mg[i])) for i in dif.nonzero()[:, 0]]
        exact['x'] += int((x == s.x).all()); g = lambda k, u, v: gap.__setitem__(k, max(gap.get(k, 0.), float((u.float() - v.float()).abs().max())))
        ok = ~(a != s.a); g('x', x[ok], s.x[ok]); g('h', cat(lambda c: c.h)[ok], s.h[ok]); g('p', cat(lambda c: c.p)[ok], s.p[ok]); assert torch.equal(al, s.al)
        for k in ('r', 'last', 'keys', 'val', 'age', 'trace', 'freq', 'tk', 'tv', 'tt'): g(k, cat(lambda c: getattr(c, k))[ok], getattr(s, k)[ok])
        if dif.any() or (a != s.a).any():                                                  # back on the old line
            for k in Fa.STATE: getattr(s, k).copy_(cat(lambda c: getattr(c, k)))
            for k in Fa.WORLD[:4]: getattr(s, k).copy_(torch.cat([getattr(w, k) for w in ws]))
            ae = torch.where(al & (torch.tensor(t >= s.darkt, device=al.device)), a, 0); d = torch.stack([ae, hit, al]).int().cpu().numpy()
        g('store', torch.cat([w.store for w in ws]), s.store); assert torch.equal(torch.cat([w.alive for w in ws]), s.alive)
        s.move(d); g('body', torch.tensor(ncat('q')), torch.tensor(s.q)); g('touch', torch.tensor(ncat('touch')), torch.tensor(s.touch)); g('box', torch.tensor(ncat('boxn')), torch.tensor(s.boxn))
        assert np.array_equal(torch.cat([w.role for w in ws]).cpu().numpy(), s.role)
    mg = torch.cat(margins); q = [float(v) for v in torch.quantile(mg[torch.randperm(len(mg))[:200000]], torch.tensor([.0001, .001, .01, .5]))]
    print(f'LOCK {kind} {tags} n={n} T={T}: acts compared {tot}, different {len(flips)} {flips[:6]}; beats with picture+senses bit-equal {exact["x"]}/{T}', flush=True)
    print('  largest gaps', {k: float(f'{v:.2g}') for k, v in gap.items()}); print('  score margin quantiles .01% .1% 1% 50%', [float(f'{v:.2g}') for v in q], flush=True); Fa._ENG.clear()
def free(tags, n, T, seed, kind, arm='grown'):
    c0 = [G.model(t) for t in tags]; th = [Fa.theta(t, arm) for t in tags]
    rng = lambda: [np.random.default_rng(5 + j) for j in range(len(tags))]; at = [[T // 3, T // 2 + j] for j in range(len(tags))]; still = torch.arange(n, device=G.M.DEV) % 3 == 0
    R = rng(); old = []; t0 = time.time()
    for j, t in enumerate(tags):
        w = make(t, n, seed + j, kind); c = G.being(c0[j], n, th[j]); y, l = G.live(c, w, T, at[j] if kind != 'rooms' else None, R[j], still); old.append((y, l, w, c)); w.pool.shutdown()
    t1 = time.time(); ws = [make(t, n, seed + j, kind) for j, t in enumerate(tags)]; cs = [G.being(c, n, h) for c, h in zip(c0, th)]
    new = Fa.live_many(cs, ws, T, at if kind != 'rooms' else None, rng(), [still] * len(tags)); t2 = time.time()
    for j, t in enumerate(tags):
        y, l, w, c = old[j]; Y, L = new[j]; dif = (l != L).any(2).any(0).nonzero()[:, 0]
        print(f'FREE {kind} {t}: log equal {torch.equal(l, L)} first different beat {int(dif[0]) if len(dif) else None}; wholeness {y.mean():.5f} / {Y.mean():.5f}; alive {l[:, -1, 2].float().mean():.4f} / {L[:, -1, 2].float().mean():.4f}; meals {l[:, :, 1].sum() / n:.4f} / {L[:, :, 1].sum() / n:.4f}',
              '; final state', {k: float(f'{float((getattr(c, k).float() - getattr(cs[j], k).float()).abs().max()):.2g}') for k in ('h', 'tk', 'tv', 'val')}, 'store', float((w.store - ws[j].store).abs().max()), 'role', torch.equal(w.role, ws[j].role), 'body', float(np.abs(w.q - ws[j].q).max()), flush=True)
    print(f'  seconds old {t1 - t0:.1f} new {t2 - t1:.1f} (with building worlds)')
def record(tags, n, T, seed, kind, arm='grown'):
    """rear43.lived against fast.lived_many: the record a gradient step reads."""
    import rear43 as R; c0 = [G.model(t) for t in tags]; th = [Fa.theta(t, arm) for t in tags]; ar = [R.lived(c.net, c.genes, h, make(t, n, seed + j, 'rooms')) for j, (t, c, h) in enumerate(zip(tags, c0, th))]
    for sp in (False, True):
        if sp and len(tags) < 2: continue
        br = Fa.lived_many([c.net for c in c0], [c.genes for c in c0], th, [make(t, n, seed + j, 'rooms') for j, t in enumerate(tags)], split=sp)
        for t, a, b in zip(tags, ar, br):
            d = ((a['A'] != b['A']) & a['AL']).any(1).nonzero()[:, 0]; k = int(d[0]) if len(d) else len(a['A'])
            print(f'RECORD {t} split {sp}: first beat with another act {k if len(d) else None}; before it equal', {q: torch.equal(a[q][:k + (q == "X")], b[q][:k + (q == "X")]) for q in ('X', 'F', 'AL')}, f"alive at end {a['AL'][-1].float().mean():.3f} / {b['AL'][-1].float().mean():.3f}", flush=True)
if __name__ == '__main__':
    m, tags, n, T, seed = sys.argv[1], sys.argv[2].split(','), *(int(v) for v in sys.argv[3:6]); kind = sys.argv[6] if len(sys.argv) > 6 else 'color'
    with torch.no_grad(): dict(lock=lock, free=free, record=record)[m](tags, n, T, seed, kind, sys.argv[7] if len(sys.argv) > 7 else 'grown')
