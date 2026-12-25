# nobody holds the belly, the dead count as wrong.  price: room A, a hand-made player with a perfect table instead of a sheet.  What does "what I ate last" add to the question "does this pay now"?   python tmp/g3lead/tableA.py CONFIGS LIVES
import sys, os; sys.path.insert(0, 'D:/claude-tmp/claude/s/395610002517/scratchpad/nursery/fast4'); ARGS = sys.argv[1:]; sys.argv = sys.argv[:1] + ['-']
import torch, plain_5 as J
from plain_5 import I, DEV, A, L, K, D
@torch.no_grad()
def play(kind, c, n, seed, split=False):
    """tables of value and of trust: T0[thing], T1[lamp, thing], T2[last eaten, thing], T3[last eaten, lamp, thing], T4[last two eaten, thing]; the same for places"""
    C = len(c); N = C * n; gw = torch.Generator(device=DEV).manual_seed(seed + 5); I.Base.floor = 0.; w = I.WORLDS['A'](N, torch.Generator(device=DEV).manual_seed(seed), True); i = torch.arange(N, device=DEV); q = c.repeat_interleave(n, 0); f = lambda j: q[:, j]
    sizes = {'0': 1, '1': 2, '2': 4, '3': 8, '4': 16, '5': 32}; use = kind.split('+'); V = {(k, z): torch.zeros(N, sizes[k], K, device=DEV) for k in use for z in 'tp'}
    last = torch.full((N, 2, 2), 3, device=DEV); hit = ask = 0.; b = w.w.b; own = (b['pa'][:, :, 0] == b['val'].argmax(2)).float().mean(1); hits, asks = torch.zeros(N, device=DEV), torch.zeros(N, device=DEV); prev = None
    for t in range(L):
        w.sense(); lamp = w.lamp.long(); slot = w.w.slot; score = torch.zeros(N, K, device=DEV); ix = {}
        for z_, z in enumerate('tp'):
            l1, l2 = last[:, z_, 0], last[:, z_, 1]; row = {'0': lamp * 0, '1': lamp, '2': l1, '3': l1 * 2 + lamp, '4': l1 * 4 + l2, '5': (l1 * 4 + l2) * 2 + lamp}
            for k in use:
                v = V[k, z][i, row[k]]; ix[k, z] = row[k]
                if z == 't': v = v.gather(1, slot)
                score += v * (f(int(k)) * (f(6) if z == 't' else 1 - f(6)))[:, None]
        a = (score + 1e-4 * torch.rand(N, K, device=DEV, generator=gw)).argmax(1); thing = slot[i, a]; r, e, ok, pr, _ = w.step(a); hits += (ok & pr).float(); asks += pr.float()
        pay = ((r > 1e-6) | (w.store > .999)).float(); hurt = (r < -.03).float() * (1 - pay); y = pay - f(7) * (1 - pay) - f(8) * hurt
        for z_, z in enumerate('tp'):
            what = thing if z == 't' else a
            for k in use:
                old = V[k, z][i, ix[k, z], what]; rate = f(9) if k in '01' else f(10); V[k, z] *= (1 - f(11) * .1)[:, None, None]; V[k, z][i, ix[k, z], what] = old + rate * (y - old)
            nw = torch.where(pay > 0, what, last[:, z_, 0]); o2 = torch.where(pay > 0, last[:, z_, 0], last[:, z_, 1]); last[:, z_, 0], last[:, z_, 1] = nw, o2
    I.Base.floor = 0.; H, Q = hits.view(C, n), asks.view(C, n); own = own.view(C, n); s = H.sum(1) / (44. * n); return (s, [(H * m).sum(1) / (44. * m.sum(1).clamp(min=1)) for m in ((own < .1), (own > .6), b['lamp'].view(C, n), ~b['lamp'].view(C, n) & ~b['place'].view(C, n))]) if split else s
C, n = int(ARGS[0]), int(ARGS[1]); g = torch.Generator(device=DEV).manual_seed(1); lo = torch.tensor([0., 0, 0, 0, 0, 0, .2, 0, 0, .05, .05, 0], device=DEV); hi = torch.tensor([2., 2, 2, 2, 2, 2, .9, 1.5, 1.5, 1, 1, .5], device=DEV)
for kind in ('0', '0+1+2', '0+1+2+3'):
    c = lo + (hi - lo) * torch.rand(C, 12, generator=g, device=DEV); s = play(kind, c, n, 11)
    for r_ in range(4):
        top = c[s.topk(max(4, C // 10)).indices]; c2 = (top[torch.randint(0, len(top), (C,), generator=g, device=DEV)] + (hi - lo) * .15 / (r_ + 1) * torch.randn(C, 12, generator=g, device=DEV)).clamp(min=lo, max=hi); c2[:len(top)] = top; c = c2; s = play(kind, c, n, 12 + r_)
    best = c[s.topk(6).indices]; fresh, sp = play(kind, best, 3000, 99, True); j = int(fresh.argmax()); print(f'{kind:12s} best on fresh lives %.3f' % float(fresh[j]), '| own eating never moves it %.3f, mostly %.3f | lamp lives %.3f, plain %.3f' % tuple(float(x[j]) for x in sp), '| numbers', ' '.join('%.2f' % float(x) for x in best[j]), flush=True)
