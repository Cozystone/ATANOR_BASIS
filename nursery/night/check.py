"""is it still the old child?  one life of three rooms, the same looks for the old code and for night.py.   python night/check.py"""
import sys; sys.path[:0] = ['night', 'fast9', '.', 'gates']; sys.argv = ['x', '-']
import torch, plain_5 as J, infant2 as I, night
F = ['out/snap/one5_yIL892ADGHKNPRJm_%d_u300.pt' % s for s in (4283, 4286)]; OP = 1901858568; DEV = J.DEV; n = 40
def life(p, arms, sleeps, T=96):
    M = len(p['where']); B = M // arms; N = B * n; g = torch.Generator(device=DEV).manual_seed(5); st = J.fresh(M, n, opts=OP); L = []; felt = torch.zeros(N, 17, device=DEV); V = lambda x: x.view(B, n, *x.shape[1:]).float().repeat(arms, *[1] * x.dim())
    for r, k in enumerate('A9R'):
        w = I.WORLDS[k](N, g, True); w.floor = .2; w.drain = .05
        if sleeps and r: st = J.night(st)
        for t in range(T):
            w.sense(); look, al = w.look, w.alive.float(); lg, v, fo, st = J.beat(p, V(look), V(w.store), V(w.lamp), V(w.sound), V(felt), st, OP); L.append(torch.cat([lg, v[..., None], fo], 2).view(arms, B, n, -1)); a = L[-1][0, ..., :I.A].reshape(N, I.A).argmax(1); rw, e, ok, pr, _ = w.step(a); felt = J.felt_of(look, e, a, w.savour, al)
    return torch.stack(L)      # T, arms, B, n, numbers : the acts are always those of the first arm, so every arm lives the same looks
with torch.no_grad():
    old = life(J.load(F), 1, False); night.use(J, ['asis', 'empty', 'night:mean=1,quiet=.3,trust=.3']); p = J.load(F * 3); a = life(p, 3, False); b = life(p, 3, True)
    print('no night at all: largest difference from the old code', [float((a[:, j] - old[:, 0]).abs().max()) for j in range(3)])
    print('with nights: first day', [float((b[:96, j] - old[:96, 0]).abs().max()) for j in range(3)], '| after the first night, mean difference', [round(float((b[96:, j] - old[96:, 0]).abs().mean()), 3) for j in range(3)])
