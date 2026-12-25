"""checker, room G: own test of 'all practice infants keep one liking per thing and no order', without showing any pair more often than another.
The hand is led exactly as in led.py (list of 8, neighbours only, the better one taken in .75 of the looks, every pair equally likely).  From what happened in each single life the likings of the surprise rule are reckoned (V taken +, V left -, by what the difference did not foretell).
Then the inner pairs 2-4, 3-5, 2-5 are asked.  In some lives the likings happen to point to the wrong one.  Whoever keeps the order is as often right there as elsewhere; whoever keeps likings is wrong there.
   python v_love.py N SEED"""
import sys as _s
argv = _s.argv; _s.argv = [argv[0], argv[1], argv[2]]
from read import *
N, SEED = int(argv[1]), int(argv[2])
@torch.no_grad()
def run(files, op, n, seed, m=8, far=44, rates=(.15, .25, .35), pairs=((2, 4), (3, 5), (2, 5))):
    p = Pl.load(files); M = len(files); g = torch.Generator().manual_seed(seed); R = lambda *s: torch.rand(*s, generator=g); i = torch.arange(n); b = torch.randn(n, m, 8, generator=g); b = b / b.norm(dim=2, keepdim=True)
    st = Pl.fresh(M, n, opts=op); store = torch.full((n,), .5); felt = torch.zeros(n, 17); on = torch.ones(n, dtype=torch.bool); wh = lambda s: 1 - (1 - s) ** 2; E_ = lambda x: x.expand(M, *x.shape); z1, z8 = torch.zeros(n), torch.zeros(n, 8); V = {r: torch.zeros(n, m) for r in rates}; won, met = torch.zeros(n, m), torch.zeros(n, m)
    def scene(lo, hi): at = R(n, 3).argsort(1); look = torch.zeros(n, 3, 8); look[i, at[:, 0]] = b[i, lo]; look[i, at[:, 1]] = b[i, hi]; return look, at
    pair_seen = torch.zeros(n, m - 1)
    for t in range(far):
        lo = (R(n) * (m - 1)).long().clamp(max=m - 2); look, at = scene(lo, lo + 1); _, _, _, st = Pl.beat(p, E_(look), E_(store), E_(z1), E_(z8), E_(felt), st, op); k = (R(n) >= .75).long(); a = at[i, k]; new = (store + torch.where(k == 0, .15, -.15) - .05).clamp(.2, 1.); r = wh(new) - wh(store); store = new; felt = Pl.felt_of(look, a, a, r, on)
        if op & 1: led = st[3].view(M, n, 4, 4); led[:, i, a] = torch.eye(4)[a]
        took, left, y = lo + k, lo + 1 - k, 1. - 2. * k; pair_seen[i, lo] += 1
        for q in rates: v = V[q]; d = y - (v[i, took] - v[i, left]).clamp(-1, 1); v[i, took] += q * d; v[i, left] -= q * d
    out = {}
    for x, y in pairs:
        look, at = scene(torch.full_like(i, x), torch.full_like(i, y)); w, *_ = Pl.beat(p, E_(look), E_(store), E_(z1), E_(z8), E_(felt), st, op); out[x, y] = (w[:, i, at[:, 0]] > w[:, i, at[:, 1]]).float()      # M x n, right = the one higher in the order
    chain = {(x, y): (pair_seen[:, x:y] > 0).all(1) for x, y in pairs}      # lives in which every link between the two was seen at least once: the order can be known
    return out, V, chain
G = {}
for b in range(4271, 4287): G.setdefault(GIFTS[b], []).append(b)
print(f'{N} lives; right share on 2-4, 3-5, 2-5 (all links seen), split by where the likings of the surprise rule (reckoned from that very life) point; in brackets the standard error')
for op, bs in G.items():
    out, V, chain = run([os.path.join(E.NUR, 'out', 'snap', f'tp_ADGHKNPR_{b}_u600.pt') for b in bs], op, N, SEED)
    for m, b in enumerate(bs):
        s = f'{b}'
        for q, v in V.items():
            hit, tot = torch.zeros(2), torch.zeros(2)
            for (x, y), o in out.items():
                c = chain[x, y]; good = v[:, x] > v[:, y] + 1e-6; bad = v[:, x] < v[:, y] - 1e-6
                for j, z in enumerate((good, bad)): hit[j] += (o[m] * (z & c)).sum(); tot[j] += (z & c).sum()
            r = hit / tot; e = (r * (1 - r) / tot).sqrt(); s += f' | rate {q}: likings right {float(r[0]):.3f} ({float(e[0]):.3f}), likings wrong {float(r[1]):.3f} ({float(e[1]):.3f}), wrong in {float(tot[1] / tot.sum()):.2f}'
        print(s, flush=True)
