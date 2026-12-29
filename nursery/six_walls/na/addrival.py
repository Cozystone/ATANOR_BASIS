# seat na, 12-30: how should several patches be put together?  mix: listened to in proportion to trust (as the child does now).  sum: trusted patches are ADDED and the summed voice has a surprise of its own (own foretellings only decide whom to trust; attention as in Mackintosh, sum as in Rescorla and Wagner).  odds: every patch says how likely food is, and the log odds of the trusted are added
import sys, os; MY = sys.argv[1:]; sys.argv = ['x', '1']; exec(open('../na_check/rawrival.py', encoding='utf-8').read().split("if __name__ ==")[0]); N = int(MY[0])
def live2(cl, order, how, seed=21, eta=.7, sharp=3., fade=.98, N=N, eta2=.5, one=0.):
    g = torch.Generator().manual_seed(seed); w = cl(N, g, True); w.floor = .2; i = torch.arange(N); bef = torch.zeros(N, 8); SETS = [s for k in range(1, order + 1) for s in itertools.combinations(range(6), k)]; G = len(SETS); dim = [4, 4, 3, 2, 8, 8]; sz = [int(torch.tensor([dim[c] for c in s]).prod()) for s in SETS]; W = [torch.zeros(N, z) for z in sz]; V = [torch.zeros(N, z) for z in sz]; E = torch.zeros(N, G); b0 = torch.zeros(N); pen = one * torch.tensor([len(s) for s in SETS]).float()
    for t in range(64):
        w.sense(); L = w.look; snd = w.sound if torch.is_tensor(w.sound) else torch.zeros(N, 8); lamp = w.lamp.float() if torch.is_tensor(w.lamp) else torch.zeros(N); ex = lambda x: x[:, None].expand(N, 3, -1); X = [u(L[..., :4]), u(L[..., 4:8]), torch.eye(3).expand(N, 3, 3), ex(torch.stack([lamp, 1 - lamp], 1)), ex(u(snd)), ex(u(bef)) if t else torch.zeros(N, 3, 8)]; ph = []
        for s in SETS:
            f = X[s[0]]
            for c in s[1:]: f = (f[..., None] * X[c][..., None, :]).flatten(2)
            ph.append(f)
        q = torch.stack([(f * w_[:, None]).sum(2) for f, w_ in zip(ph, W)], 1); tr = (-sharp * E - pen).softmax(1)
        if how == 'mix': v = (q * tr[..., None]).sum(1)
        elif how == 'sum': v = b0[:, None] + sum((f * v_[:, None]).sum(2) for f, v_ in zip(ph, V))
        else: v = (torch.atanh(q.clamp(-.95, .95)) * tr[..., None]).sum(1)
        a = (v + 1e-3 * torch.rand(N, 3, generator=g)).argmax(1); r_ = (a == w.best).float() * 2 - 1; es = r_ - v[i, a] if how == 'sum' else None
        for j, f in enumerate(ph):
            fa = f[i, a]; e = r_ - q[i, j, a]; W[j] += eta * e[:, None] * fa; E[:, j] = fade * E[:, j] + e ** 2 / 4
            if how == 'sum': V[j] += (eta2 * tr[:, j] * es)[:, None] * fa * min(G, 4)
        if how == 'sum': b0 = b0 + .1 * es
        bef = snd; w.step(a)
    r = torch.stack(w.right).float(); fr = torch.stack(w.fresh) if hasattr(w, 'fresh') and len(w.fresh) else None; top = tr.mean(0).argsort(descending=True)[:4].tolist(); return float(r[32:].mean()), (float(r[40:][fr[40:]].mean()) if fr is not None else None), ' '.join(''.join('SCPLNB'[c] for c in SETS[k]) + ' %.2f' % float(tr.mean(0)[k]) for k in top)
R3 = type('q3', (RL.Lot3,), dict(three=(RL.S, RL.P, RL.N_))); pick = [(n_, type('q', (RL.Lot,), dict(only=dict(zip(map(RL.NAME, RL.PAIRS), RL.PAIRS))[n_]))) for n_ in ('SC', 'SP', 'PN')]
for order in (2, 3):
    for how, kw in (('mix', {}), ('mix', dict(sharp=1.)), ('mix', dict(one=1.)), ('odds', dict(one=1.)), ('sum', {}), ('sum', dict(one=1.)), ('sum', dict(sharp=1., one=1.))):
        out = {nm: live2(cl, order, how, **kw) for nm, cl in pick + [('SPN', R3), ('words', RL.Words)]}; print(f'up to {order} | {how:4s} {str(kw):30s} |', ' '.join(f'{k} {o[0]:.2f}' for k, o in out.items()), '| never heard words %.2f' % out['words'][1], '| words: trusted', out['words'][2], flush=True)
