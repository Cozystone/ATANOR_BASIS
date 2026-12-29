# seat na, 12-30, second wall: is choosing needed at all?  Mindless learners over ALL pairs of clues at once: one shared surprise (Rescorla-Wagner over joined clues) against one surprise a pair with and without trust.
import sys, os; sys.path[:0] = ['fast9', '.', 'gates', 'body']; sys.argv = ['x', '-']; import torch, roomLot as RL, infant2 as I; from infant2 import DEV
torch.set_num_threads(6); PR = [(a, b) for a in range(6) for b in range(a + 1, 6)]; f = lambda x: ' '.join('%.2f' % float(v) for v in x.view(8, -1).mean(1))
def run(how, eta, n=2000, seed=11, room=RL.LotB, hid=True, beta=0., tri=False, first=1.):
    w = room(n, torch.Generator(device=DEV).manual_seed(seed), hid); w.floor = .2; i = torch.arange(n); G = PR + ([(a, b, c) for a in range(6) for b in range(a + 1, 6) for c in range(b + 1, 6)] if tri else []); W = torch.zeros(n, len(G) + 6, 27); L = torch.zeros(n, len(G) + 6); ga = torch.arange(len(G) + 6)
    for t in range(64):
        w.sense(); c = w.cue; cell = torch.stack([sum(c[:, :, x] * 3 ** k for k, x in enumerate(g_)) for g_ in G] + [c[:, :, x] for x in range(6)], 1); v = W[i[:, None, None], ga[None, :, None], cell]      # n, tables, 3
        s = v.sum(1) if how == 'one surprise' else ((-beta * L).softmax(1)[:, :, None] * v).sum(1); a = (s + 1e-3 * torch.rand(n, 3)).argmax(1); good = (a == w.best).float() - 1 / 3; va = v[i, :, a]; ca = cell[i, :, a]
        if how == 'one surprise': e = (good - s[i, a])[:, None] / len(ga) * eta; W[i[:, None], ga[None], ca] += e.expand(-1, len(ga))
        else: L = .98 * L + (good[:, None] - va) ** 2; W[i[:, None], ga[None], ca] += eta * (good[:, None] - va)
        w.step(a)
    return torch.stack(w.right).float().mean(1)
for rm, nm in ((RL.LotB, 'never lived pairs with the sound before'),):
    for how, eta, beta, tri in (('one surprise', .5, 0, False), ('one surprise', 1., 0, False), ('one surprise', 1.5, 0, False), ('one surprise', 1., 0, True), ('each its own', .5, 0., False), ('each its own', .5, 3., False), ('each its own', .5, 10., False), ('each its own', .5, 30., False)): r = run(how, eta, room=rm, beta=beta, tri=tri); print(nm, '|', how, 'step', eta, 'trust', beta, 'with threes' if tri else '', '|', f(r), '| last half %.3f' % r[32:].mean(), flush=True)
