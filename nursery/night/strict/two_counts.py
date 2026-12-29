"""Two counts side by side (12-30 04:02; mended 04:27, maker found that the rooms were opened as in rearing, not in the hidden form of the exam).  na found that a child with a full belly rests, and that our exam has always counted such a rest as wrong.  So: 'right' as the exam counts it, and 'knows': if it had to touch one of the three things at that look, would it be the best one?  Only looks at which some thing is best and which the exam asks about; and how often it rests there, with an empty belly (under .5) and with a full one (over .9).
   FOOD=1 python night/strict/two_counts.py SHEET LIVES KINDS FILE[:copies] ..       FILE: a brain, or a list of brains (d4.pt of an uncut life)"""
import sys, os; ARG = sys.argv[1:]; sys.path[:0] = ['fast9', '.', 'gates', 'body', 'night/live']; sys.argv = ['x', '-']; FOOD = os.environ.get('FOOD') == '1'
if FOOD: sys.path.append('../na_check'); import gift
import torch, numpy as np, anyroom as Y
E, I, J, DEV, A = Y.E, Y.I, Y.J, Y.DEV, Y.A; OP = gift.OP if FOOD else 1901858568; CH = 'yIL892ADGHKNPRJm'; torch.set_grad_enabled(False)
def flat(z):      # a list of brains, each a set of named links
    th = torch.zeros(len(z), max(b for a, b, _ in E.OFF.values()), device=DEV)
    for m, d in enumerate(z):
        for k, (a, b, _) in E.OFF.items(): th[m, a:b] = d[k].flatten().to(DEV)
    return th
def count(p, plan, seed, floors=(.2,), T=64, half=False):      # as anyroom.lives does the exam (greedy), room by room, with both counts
    M = len(p['where']); out = {}
    for k, c in plan:
        n = c; N = M * n; g = torch.Generator(device=DEV).manual_seed(seed + ord(k)); w = I.WORLDS[k](N, g, True); w.floor = floors[0]; w.harm = 1.; w.room = k; w.wide = n; V = lambda x: x.view(M, n, *x.shape[1:]).float(); st = J.fresh(M, n, opts=OP); felt = torch.zeros(N, 17, device=DEV); S = torch.zeros(7, N, device=DEV); f = lambda a: a.float() if torch.is_tensor(a) else torch.zeros(N, device=DEV)
        for t in range(T):
            w.sense(); w.lived = w.alive; look, lamp, store, al = w.look.float(), f(w.lamp), w.store.float(), w.alive.float(); snd = w.sound.float() if torch.is_tensor(w.sound) else torch.zeros(N, 8, device=DEV); lg, v, _, st = J.beat(p, V(look), V(store), V(lamp), V(snd), V(felt), st, OP); lg = lg.reshape(N, A); a = lg.argmax(1); best = w.best.clone() if torch.is_tensor(getattr(w, 'best', None)) else torch.full((N,), 3, device=DEV); W = w.wire if torch.is_tensor(getattr(w, 'wire', None)) else torch.arange(A, device=DEV).expand(N, A); pick = W.gather(1, lg.masked_fill(W == 3, -1e9).argmax(1, keepdim=True))[:, 0]; r, e, ok, pr, _ = w.step(a); pr = pr.float(); on = pr * (best < 3).float() * (float(t >= T // 2) if half else 1.); full, low = (store > .9).float(), (store < .5).float(); rest = (e == 3).float()
            S += torch.stack([ok.float() * pr * (float(t >= T // 2) if half else 1.), pr * (float(t >= T // 2) if half else 1.), (pick == best).float() * on, on, rest * on, rest * on * low, on * low]); felt = J.felt_of(look, e, a, (w.savour if hasattr(w, 'savour') else r).float(), al)
        q = S.view(7, M, n).sum(2); out[k] = torch.stack([q[0] / q[1].clamp(min=1), q[2] / q[3].clamp(min=1), q[4] / q[3].clamp(min=1), q[5] / q[6].clamp(min=1)])      # right, knows, rests, rests when hungry
    return out
if __name__ == '__main__':
    torch.cuda.set_per_process_memory_fraction(2.5 / (torch.cuda.get_device_properties(0).total_memory / 2 ** 30)); SHEET, N, KN = int(ARG[0]), int(ARG[1]), ARG[2]
    for f_ in ARG[3:]:
        f, *c = f_.split(':'); z = torch.load(f, map_location='cpu', weights_only=False); th = flat(z) if isinstance(z, list) else E.load([f])
        if c: th = th[[int(x) for x in c[0].split(',')]]
        if FOOD: th[:, E.OFF['bank.trust'][0]] = float(np.log(.3))
        for m in range(len(th)):
            r = count(E.named(th[m:m + 1]), [(k, N) for k in KN], SHEET); print(os.path.basename(os.path.dirname(f)) + '/' + os.path.basename(f)[-16:-3], 'copy', m, '|', ' '.join(f'{k} {float(x[0, 0]):.2f}/{float(x[1, 0]):.2f}(r{float(x[2, 0]):.2f},{float(x[3, 0]):.2f})' for k, x in r.items()), '| mean right %.3f knows %.3f' % tuple(float(torch.stack([x[i, 0] for x in r.values()]).mean()) for i in (0, 1)), flush=True)
