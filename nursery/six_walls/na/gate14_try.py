"""gate 14 by the first criterion: rooms written by another hand and sealed; I have not read them.  python gates/gate14.py N SHEET GIFTS FILE FILE FILE [FILE]      prints numbers only"""
import sys, hashlib; SEAL = 'D:/ATANOR-experiments/2026-09-19/developmental-research/atanor_os/sealed/'; ARG = sys.argv[1:]; sys.path[:0] = ['fast9', '.']; sys.argv = sys.argv[:1] + ['-']
import torch, anyroom as Y, infant2 as I; [__import__(x) for x in ('roomLot',)]; ROOMS = [I.WORLDS[k] for k in 'kprwzy']; print('PRACTICE rooms in the place of the sealed ones: only whether the program runs')
HABIT = (.37, .35, .47, .40, .25, .47); n, sheet, op, files = int(ARG[0]), int(ARG[1]), int(ARG[2]), ARG[3:]; p = Y.J.load(files); M = len(files); f = lambda x: '%.2f' % x
for k, R in enumerate(ROOMS): I.WORLDS[f'sealed{k}'] = R
nb = Y.E.named(Y.E.born(list(range(1, M + 1)))); new = {k: (nb[k].clone().float() if k in nb else v) for k, v in p.items()}
@torch.no_grad()
def live(q, k, fl, reset=False):
    c = torch.zeros(4, M, device=Y.DEV); a = torch.zeros(4, M, device=Y.DEV); go = {}
    def wrap(R):
        class Q(R):
            def step(s, x): asked = s.probe.clone(); al = s.alive.clone(); r = super().step(x); j = (s.t - 1) // 16; c[j] += (r[2] & asked & al).view(M, n).sum(1); a[j] += asked.view(M, n).sum(1); return r      # looks after starving count as wrong
        return Q
    I.WORLDS['now'] = wrap(ROOMS[k]); al = Y.lives(q, [('now', n)], op, sheet + k, True, reset=reset, floors=(fl,))['now'][1]; return (c / a.clamp(min=1)), al
OK = torch.zeros(M); UP = torch.zeros(M)
for k in range(6):
    (r, al), (rh, _), (w, wa), (z, za) = live(p, k, 0.), live(p, k, .2), live(p, k, 0., True), live(new, k, 0.); line = torch.stack([w[3], z[3], torch.full((M,), HABIT[k], device=Y.DEV)]).amax(0) + .15; ok = (r[3] >= line) & (al >= .5); OK += ok.cpu(); UP += (rh[3] - rh[0]).cpu() / 6
    for m in range(M): print(f'room {k + 1} {files[m].split("/")[-1][-16:]} | alone, right by quarter of the life', *map(f, r[:, m].tolist()), f'| alive {f(al[m])} | wiped {f(w[3, m])} alive {f(wa[m])} | newborn {f(z[3, m])} alive {f(za[m])} | line {f(line[m])} | belly held', *map(f, rh[:, m].tolist()), bool(ok[m]))
print('rooms lived in, of six:', OK.int().tolist(), '| grown within a life (belly held):', ' '.join(map(f, UP.tolist())), '| GATE 14', 'PASS' if all(o >= 4 and u >= .10 for o, u in zip(OK[:3].tolist(), UP[:3].tolist())) else 'NOT')
