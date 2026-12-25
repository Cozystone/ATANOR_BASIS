"""Gate 4 by its first criterion (E31, 12-25): grown infants in kinds of room they never lived in, no learning.  right share of ALL asked looks, those after starving counted as wrong; belly held and alone; against the same infant wiped at every look, the floor on record, and newborn brains.   python gates/gate4.py N SHEET"""
import sys, os, json; n, sheet = int(sys.argv[1]), int(sys.argv[2]); sys.path[:0] = ['.', 'fast4']; sys.argv = sys.argv[:1] + ['-']
import torch; torch.set_num_threads(16)
import engine as E, plain_5 as J, infant2 as I, flock as F, roomsE, rooms2
FL = dict(C=.34, E=.52, S=.54); L, A = J.L, I.A; DEV = I.DEV
def sit(p, room, seed, op, wipe=False, fed=True):
    M = len(p['where']); N = M * n; g = torch.Generator(device=I.DEV).manual_seed(seed); I.Base.floor = .2 if fed else 0.; w = I.WORLDS[room](N, g, True); V = lambda x: x.view(M, n, *x.shape[1:]).float(); st = J.fresh(M, n, opts=op); felt = torch.zeros(N, 17, device=DEV); hit = torch.zeros(M, device=DEV); ask = torch.zeros(M, device=DEV); i = torch.arange(N, device=DEV)
    for _ in range(L):
        w.sense(); st = J.fresh(M, n, opts=op) if wipe else st; look, al, asked = w.look, w.alive.float(), w.probe.clone(); lg, _, _, st = J.beat(p, V(look), V(w.store), V(w.lamp), V(w.sound), V(felt), st, op); a = lg.reshape(N, A).argmax(1); r, e, ok, pr, _ = w.step(a); hit += V(ok & pr).sum(1); ask += V(asked).sum(1); felt = J.felt_of(look, e, a, r, al)
        led = st[3].view(N, A, A); led[i[al > 0], a[al > 0]] = torch.eye(A, device=DEV)[e[al > 0]]
    I.Base.floor = 0.; return hit / ask
with torch.no_grad():
    out = {}
    for g, op, a in (('a', 18614529, 3321), ('b', 18352393, 3325), ('c', 18353409, 3329), ('d', 18615561, 3333)):
        bs = range(a, a + 4); p = J.load([f'out/snap/g3u_ADGHKNPR_{b}_u8000.pt' for b in bs]); q = {k: v.clone() for k, v in p.items()}
        nb = E.named(E.born(list(bs))); new = {k: (nb[k].clone().float() if k in nb else v) for k, v in q.items()}; good = [True] * 4; print('kept from the grown one, not newborn:', [k for k in q if k not in nb] or 'nothing')
        for k in 'CES':
            for fed in (True, False):
                r, w, z = sit(p, k, sheet, op, fed=fed), sit(p, k, sheet, op, wipe=True, fed=fed), sit(new, k, sheet, op, fed=fed); line = torch.stack([w, z, torch.full((4,), FL[k], device=DEV)]).amax(0) + .15; ok = (r >= line).tolist(); good = [x and y for x, y in zip(good, ok)]
                f = lambda x: ' '.join('%.3f' % float(v) for v in x); print(f'{g} {k} {"held " if fed else "alone"} | right {f(r)} | wiped {f(w)} | newborn {f(z)} | line {f(line)} |', 'all pass' if all(ok) else ok, flush=True)
        print(f'{g}: births {list(bs)} pass everything: {good} | first three:', 'PASS' if all(good[:3]) else 'NOT', flush=True)
