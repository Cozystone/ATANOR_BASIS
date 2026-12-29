# seat na, 12-30: the raw rival as the child would have it: the look comes as ONE sense of eight numbers (nobody tells which numbers are shape and which colour), a patch may stand twice on the look; what had just been felt is a sense too.   python rawwhole.py N
import sys, os; MY = sys.argv[1:]; sys.argv = ['x', '1']; exec(open('../na_check/rawrival.py', encoding='utf-8').read().split("if __name__ ==")[0]); N = int(MY[0]); cosb = lambda a, b: (a * b).sum(-1) / (a.norm(dim=-1) * b.norm(dim=-1) + 1e-2)
def live4(cl, order, board=True, past=True, seed=21, eta=.7, sharp=3., fade=.98, N=N, g_=.5, noise=0., lean=None, first=None):
    g = torch.Generator().manual_seed(seed); w = cl(N, g, True); w.floor = .2; i = torch.arange(N); bef = torch.zeros(N, 8); felt = torch.zeros(N, 17); SE = [0, 1, 2, 3, 4] + ([5] if past else []); SETS = [s for k in range(1, order + 1) for s in itertools.combinations_with_replacement(SE, k) if not any(s.count(c) > 1 for c in SE[1:]) and s.count(0) < 3]; dim = [8, 3, 2, 8, 8, 17]; W = [torch.zeros(N, int(torch.tensor([dim[c] for c in s]).prod())) for s in SETS]; G = len(SETS) + board; E = torch.zeros(N, G); S = [torch.zeros(N, 8, 8) for _ in range(2)]; B = torch.zeros(G)
    for t in range(64):
        w.sense(); nz = lambda x: x + noise * torch.randn(x.shape, generator=g); L = nz(w.look); snd = nz(w.sound) if torch.is_tensor(w.sound) else torch.zeros(N, 8); lamp = w.lamp.float() if torch.is_tensor(w.lamp) else torch.zeros(N); ex = lambda x: x[:, None].expand(N, 3, -1); X = [u(L), torch.eye(3).expand(N, 3, 3), ex(torch.stack([lamp, 1 - lamp], 1)), ex(u(snd)), ex(u(bef)) if t else torch.zeros(N, 3, 8), ex(u(felt)) if t else torch.zeros(N, 3, 17)]; ph = []
        for s in SETS:
            f = X[s[0]]
            for c in s[1:]: f = (f[..., None] * X[c][..., None, :]).flatten(2)
            ph.append(f)
        q = [(f * w_[:, None]).sum(2) for f, w_ in zip(ph, W)]
        if board: agr = sum(cosb(torch.einsum('ndk,nmk->nmd', s_, X[0]), X[c]) for s_, c in zip(S, (3, 4))); q.append(agr - 1)
        q = torch.stack(q, 1); tr = ((lean if lean is not None else 0.) - sharp * E).softmax(1); a = ((q * tr[..., None]).sum(1) + 1e-3 * torch.rand(N, 3, generator=g)).argmax(1); good = (a == w.best).float(); r_ = good * 2 - 1
        for j in range(G):
            e = r_ - q[i, j, a]; E[:, j] = fade * E[:, j] + e ** 2 / 4
            if j < len(SETS): W[j] += eta * e[:, None] * ph[j][i, a]
        if board:
            ka = X[0][i, a]
            for m, c in enumerate((3, 4)): S[m] = S[m] + (g_ * good)[:, None, None] * (X[c][i, a] - torch.einsum('ndk,nk->nd', S[m], ka))[..., None] * ka[:, None]
        if t >= 8: B += tr.mean(0) / 56
        bef = snd; felt = torch.cat([torch.cat([L, torch.zeros(N, 1, 8)], 1)[i, a], torch.eye(4)[a], torch.eye(4)[a], r_[:, None]], 1); w.step(a)
    r = torch.stack(w.right).float(); fr = torch.stack(w.fresh) if hasattr(w, 'fresh') and len(w.fresh) else None; return r.mean(1), (float(r[40:][fr[40:]].mean()) if fr is not None else None), B, sum(x.shape[1] for x in W) + 128 * board
R3 = type('q3', (RL.Lot3,), dict(three=(RL.S, RL.P, RL.N_))); names = dict(zip(map(RL.NAME, RL.PAIRS + RL.ONES + RL.BEFORE), RL.PAIRS + RL.ONES + RL.BEFORE)); pick = [(n_, type('q', (RL.Lot,), dict(only=names[n_]))) for n_ in names]
if __name__ == '__main__':
    for order, board, past, kw in ((2, True, False, {}), (3, True, False, {}), (3, True, True, {}), (3, True, True, dict(noise=.2))):
        o = {nm: live4(cl, order, board, past, **kw) for nm, cl in pick + [('SPN', R3), ('words', RL.Words)]}; print(f'look whole, patches up to {order}, board {board}, felt as a sense {past} {kw} | numbers {o["SP"][3]} | nine pairs: looks 8-16 %.2f, 16-32 %.2f, last half %.2f |' % tuple(sum(float(o[RL.NAME(p)][0][x].mean()) for p in RL.PAIRS) / 9 for x in (slice(8, 16), slice(16, 32), slice(32, 64))), ' '.join(f'{k} {float(v[0][32:].mean()):.2f}' for k, v in o.items()), '| never heard words %.2f' % o['words'][1], flush=True)
