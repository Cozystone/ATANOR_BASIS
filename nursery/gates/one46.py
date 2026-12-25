"""gates 4 and 6 for a brain of the main line (fast9), the same lines as gates/gate4.py and gates/gate6.py.  python gates/one46.py N SHEET GIFTS FILE FILE FILE [FILE]"""
import sys; ARG = sys.argv[1:]; sys.path[:0] = ['fast9', '.']; sys.argv = sys.argv[:1] + ['-']
import torch, anyroom as Y, infant2 as I, roomsE, rooms2, roomsQ
J, E, DEV, K = Y.J, Y.E, Y.DEV, I.K; n, sheet, op, files = int(ARG[0]), int(ARG[1]), int(ARG[2]), ARG[3:]; p = J.load(files); M = len(files); f = lambda x: ' '.join('%.3f' % float(v) for v in x); nb = E.named(E.born(list(range(1, M + 1)))); new = {k: (nb[k].clone().float() if k in nb else v) for k, v in p.items()}; FL = dict(C=.34, E=.52, S=.54)
@torch.no_grad()
def calm(hid, wipe):
    N = M * n; w = I.WORLDS['J'](N, torch.Generator(device=DEV).manual_seed(sheet), hid); V = lambda x: x.view(M, n, *x.shape[1:]).float(); st = J.fresh(M, n, opts=op); felt = torch.zeros(N, 17, device=DEV); i = torch.arange(N, device=DEV); bit = torch.zeros(N, dtype=torch.bool, device=DEV); good = bit.clone(); c = {k: torch.zeros(M, device=DEV) for k in ('b', 'bt', 'by', 'a', 'at', 'ay')}; S = lambda x: x.view(M, n).float().sum(1)
    for t in range(I.L):
        w.sense(); st = J.fresh(M, n, opts=op) if wipe else st; look = w.look; hu, kn, al = w.hungry.clone(), w.know.clone(), w.alive.clone(); lg, _, _, st = J.beat(p, V(look), V(w.store), V(w.lamp), V(w.sound), V(felt), st, op); a = lg.reshape(N, 4).argmax(1); T = a < K; quiet = ~hu & al; toy = T & (w.o[i, a.clamp(max=K - 1)] == 2)
        for g, m in (('b', quiet & ~kn), ('a', quiet & kn)): c[g] += S(m); c[g + 't'] += S(T & m); c[g + 'y'] += S(toy & m)
        fb = T & hu & ~bit & al; good |= fb & (a == w.best); bit |= fb; r, e, *_ = w.step(a); felt = J.felt_of(look, e, a, w.savour if op & J.TASTE else r, al.float())
    d = lambda x, y: x / y.clamp(min=1); return good.view(M, n).float().mean(1), d(c['bt'], c['b']), d(c['at'], c['a']), d(c['by'], c['bt']), d(c['ay'], c['a']), w.alive.view(M, n).float().mean(1)
P = torch.ones(M, dtype=torch.bool, device=DEV)
with torch.no_grad():
    for k in 'CES':
        for nm, fl in (('held', .2), ('alone', 0.)):
            go = lambda q, **kw: Y.lives(q, [(k, n)], op, sheet, True, floors=(fl,), **kw)[k][0]; r, w, z = go(p), go(p, reset=True), go(new); line = torch.stack([w, z, torch.full((M,), FL[k], device=DEV)]).amax(0) + .15; P &= r >= line; print(f'4 {k} {nm:5s} right {f(r)} | wiped {f(w)} | newborn {f(z)} | line {f(line)}', (r >= line).tolist(), flush=True)
    print('GATE 4', P.tolist())
    a, b, w = calm(False, False), calm(True, False), calm(True, True); ok = [torch.minimum(a[0], b[0]) >= (w[0] + .15).clamp(min=.65), b[2] <= .5 * b[1], b[3] <= .40, b[4] <= .02]
    for nm, d in (('lived', a), ('exam', b), ('wiped', w)): print(f'6 {nm:5s} first bite when hungry {f(d[0])} | touches before knowing {f(d[1])} after {f(d[2])} | of them the toy {f(d[3])} after {f(d[4])} | alive {f(d[5])}')
    print('GATE 6', torch.stack(ok).all(0).tolist(), [o.tolist() for o in ok])
