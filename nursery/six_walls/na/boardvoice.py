# seat na, 12-30: the two-word board of the seat of speech as ONE MORE VOICE beside the patches (raw rival): under a look it writes what was heard when it fed (sound before, sound now), read backwards it foretells food; trusted like every other voice by the food foretold.   general: the same board writes everything that was there when it fed (place, lamp, sound now, sound before)
import sys, os; MY = sys.argv[1:]; sys.argv = ['x', '1']; exec(open('../na_check/rawrival.py', encoding='utf-8').read().split("if __name__ ==")[0]); N = int(MY[0]); cosb = lambda a, b: (a * b).sum(-1) / (a.norm(dim=-1) * b.norm(dim=-1) + 1e-2)
def live3(cl, order, board, seed=21, eta=.7, sharp=3., fade=.98, N=N, g_=.5, one=0., cal='learn', faded=.98):
    g = torch.Generator().manual_seed(seed); w = cl(N, g, True); w.floor = .2; i = torch.arange(N); bef = torch.zeros(N, 8); SETS = [s for k in range(1, order + 1) for s in itertools.combinations(range(6), k)] if order else []; G = len(SETS) + (board is not None); dim = [4, 4, 3, 2, 8, 8]; W = [torch.zeros(N, int(torch.tensor([dim[c] for c in s]).prod())) for s in SETS]; E = torch.zeros(N, G); parts = {'words': [4, 5], 'all': [2, 3, 4, 5]}.get(board, []); S = [torch.zeros(N, dim[c], 8) for c in parts]; ab = torch.tensor([0., 0.] if cal == 'learn' else [-1., 1.]).expand(N, 2).clone()
    for t in range(64):
        w.sense(); L = w.look; snd = w.sound if torch.is_tensor(w.sound) else torch.zeros(N, 8); lamp = w.lamp.float() if torch.is_tensor(w.lamp) else torch.zeros(N); ex = lambda x: x[:, None].expand(N, 3, -1); X = [u(L[..., :4]), u(L[..., 4:8]), torch.eye(3).expand(N, 3, 3), ex(torch.stack([lamp, 1 - lamp], 1)), ex(u(snd)), ex(u(bef)) if t else torch.zeros(N, 3, 8)]; ph = []
        for s in SETS:
            f = X[s[0]]
            for c in s[1:]: f = (f[..., None] * X[c][..., None, :]).flatten(2)
            ph.append(f)
        q = [(f * w_[:, None]).sum(2) for f, w_ in zip(ph, W)]
        if board: k = u(L); agr = sum(cosb(torch.einsum('ndk,nmk->nmd', s_, k), X[c]) for s_, c in zip(S, parts)); q.append(ab[:, :1] + ab[:, 1:] * agr)
        q = torch.stack(q, 1); tr = (-sharp * E - one * torch.tensor([len(s) for s in SETS] + [2] * (board is not None)).float()).softmax(1); a = ((q * tr[..., None]).sum(1) + (1e-3 if G > 1 else 1e-3) * torch.rand(N, 3, generator=g)).argmax(1); good = (a == w.best).float(); r_ = good * 2 - 1
        for j in range(G):
            e = r_ - q[i, j, a]; E[:, j] = fade * E[:, j] + e ** 2 / 4
            if j < len(SETS): W[j] += eta * e[:, None] * ph[j][i, a]
        if board:
            e = r_ - q[i, -1, a]; ka = k[i, a]; aa = agr[i, a]
            if cal == 'learn': ab += .3 * e[:, None] * torch.stack([torch.ones(N), aa], 1) / (1 + aa ** 2)[:, None]
            for m, c in enumerate(parts): S[m] = S[m] * faded ** 0 + (g_ * good)[:, None, None] * (X[c][i, a] - torch.einsum('ndk,nk->nd', S[m], ka))[..., None] * ka[:, None]
        bef = snd; w.step(a)
    r = torch.stack(w.right).float(); fr = torch.stack(w.fresh) if hasattr(w, 'fresh') and len(w.fresh) else None; return float(r[32:].mean()), (float(r[40:][fr[40:]].mean()) if fr is not None else None), float(tr[:, -1].mean()) if board else 0.
R3 = type('q3', (RL.Lot3,), dict(three=(RL.S, RL.P, RL.N_))); names = dict(zip(map(RL.NAME, RL.PAIRS + RL.ONES + RL.BEFORE), RL.PAIRS + RL.ONES + RL.BEFORE)); pick = [(n_, type('q', (RL.Lot,), dict(only=names[n_]))) for n_ in ('SC', 'SP', 'SL', 'SN', 'PN', 'S', 'SB')]
for order, board, kw in ((0, 'words', {}), (0, 'words', dict(cal='given')), (0, 'all', {}), (0, 'all', dict(cal='given')), (2, None, {}), (2, 'words', {}), (2, 'words', dict(cal='given')), (2, 'all', {}), (3, 'words', {}), (3, 'words', dict(cal='given')), (3, 'words', dict(one=1.)), (3, 'all', {})):
    out = {nm: live3(cl, order, board, **kw) for nm, cl in pick + [('SPN', R3), ('words', RL.Words)]}; print(f'patches up to {order} | board {str(board):5s} {str(kw):18s} |', ' '.join(f'{k} {o[0]:.2f}' for k, o in out.items()), '| never heard words %.2f' % out['words'][1], '| trust in the board: words %.2f SP %.2f S %.2f' % (out['words'][2], out['SP'][2], out['S'][2]), flush=True)
