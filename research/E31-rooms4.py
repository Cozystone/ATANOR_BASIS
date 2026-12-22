"""The same three questions, asked fairly: the exam form is new to the infant but does not contradict what its life taught (12-23 02:50).
P relation: worth follows two of the eight measures together (sum or difference: 112 relations), one in five never met in rearing. (C held out whole measures, so its life taught "those never matter".)
M moment: ripening times 4..12 beats, 5, 8 and 11 never met in rearing. (T left a hole 7-9, so its life taught "never then".)
R cause: as E; in rearing the lamp's meaning turns over once in half of the lives, somewhere in beats 8..23; exam: it turns over at 32, later than ever. (E never turned over in rearing, so its life taught "it stays".)"""
import os, torch, infant2 as I, rooms3, roomsE
from infant2 import K, D, DEV, GAIN
_r = torch.tensor([(i, j, a, b) for i in range(8) for j in range(i + 1, 8) for a in (1., -1.) for b in (1., -1.)], device=DEV); DIRS = torch.zeros(len(_r), 8, device=DEV)
for q, (i, j, a, b) in enumerate(_r.tolist()): DIRS[q, int(i)], DIRS[q, int(j)] = a, b
OUTP = torch.arange(len(_r), device=DEV) * 7 % 5 == 2
class WP(I.Base):
    def start(s): c = torch.where(OUTP if s.hid else ~OUTP)[0]; s.dir = DIRS[c[s.ri(len(c), s.n)]]
    def sense(s):
        new = s.t % 4 == 0
        if new: s.look = (s.r(s.n, K, D) * 2 - 1) * .6
        rank = (s.look * s.dir[:, None]).sum(2).argsort(1).argsort(1); s.v = (rank - 1) * GAIN; s.best = rank.argmax(1); s.probe = torch.full((s.n,), new and s.t >= 32, device=DEV)
class WM(rooms3.WT):
    def start(s): super().start(); c = torch.tensor([5, 8, 11] if s.hid else [4, 6, 7, 9, 10, 12], device=DEV); s.tau = c[s.ri(len(c), s.n)]; s.since = s.tau.clone()
class WR(roomsE.WE):
    def start(s): super().start(); s.turn = torch.where(s.r(s.n) < .5, 8 + s.ri(16, s.n), 999); s.turn = torch.full_like(s.turn, 32) if s.hid else s.turn
    def sense(s):
        hid, s.hid = s.hid, False; super().sense(); s.hid = hid; s.free = s.free ^ (s.t >= s.turn); s.best = torch.where(s.free, K, s.v.argmax(1)); s.probe = torch.full((s.n,), s.t >= 44, device=DEV)
I.WORLDS.update(P=WP, M=WM, R=WR); I.FLOOR.update(P=.34, M=.73, R=.52)   # M: one fixed clock; P: calling it a concept needs more than .75, the best straight line over every touch
if __name__ == '__main__':
    import sys; torch.set_num_threads(3)
    if sys.argv[1] == 'P':
        def go(way, hid, n=3000):
            g = torch.Generator(device=DEV).manual_seed(3); w = WP(n, g, hid); I.Base.floor = .2; i = torch.arange(n); W = torch.zeros(n, 8); B = .1 * torch.eye(8).repeat(n, 1, 1); b = torch.zeros(n, 8); post = torch.zeros(n, len(DIRS)); hit = tot = 0
            for t in range(I.L):
                w.sense(); X = w.look; C = X - X.mean(1, keepdim=True)
                if t % 4 == 0:
                    tried = torch.zeros(n, 3)
                    if way == 'line': W = torch.linalg.solve(B, b)
                rk = (X @ DIRS.T).argsort(1).argsort(1) if way == 'knows the kind of relation' else None
                q = (post.softmax(1)[:, None] * (rk == 2)).sum(2) if rk is not None else torch.where(tried != 0, tried * 9, (C * W[:, None]).sum(2)) if way == 'line' else (C * W[:, None]).sum(2)
                a = q.add(torch.rand(n, 3) * 1e-3).argmax(1); p = w.probe.clone(); hit += int(((a == w.best) & p).sum()); tot += int(p.sum()); v = w.v[i, a] / GAIN; w.step(a); x = C[i, a]
                if rk is not None: post = post + torch.where(rk[i, a] == v.round().long()[:, None] + 1, 0., -9.)
                elif way == 'line': new = (tried[i, a] == 0)[:, None]; x = x * new; B = B + x[:, :, None] * x[:, None]; b = b + v[:, None] * x; tried[i, a] = torch.where(v == 0, .01, v)
                else: W = W + .8 * (v - (W * x).sum(1))[:, None] * x / ((x * x).sum(1, keepdim=True) + 1e-6)
            I.Base.floor = 0.; return round(hit / tot, 2)
        for hid in (False, True): print('P', 'exam ' if hid else 'lived', *(f'| {w}: {go(w, hid)}' for w in ('one sheet', 'line', 'knows the kind of relation')), flush=True)
    if sys.argv[1] == 'M':
        def go(way, hid, n=3000):
            g = torch.Generator().manual_seed(1); w = WM(n, g, hid); my = torch.full((n,), 99); k = torch.full((n,), K); up = 0.; hit = tot = 0; I.Base.floor = .2
            for t in range(I.L): w.sense(); f = w.food; a = w.best if way == 'answer' else torch.where(my >= way, f, k); ripe = w.since >= w.tau; my = torch.where((a == f) & ripe, 0, my + 1); _, _, ok, p, _ = w.step(a); up += float(I.whole(w.store).mean()) / I.L; hit += int((ok & p).sum()); tot += int(p.sum())
            I.Base.floor = 0.; return f'{hit / max(tot, 1):.2f} whole {up:.2f}'
        for hid in (False, True): print('M', 'exam ' if hid else 'lived', *(f'| {"waits " if w != "answer" else ""}{w}: {go(w, hid)}' for w in ('answer', 5, 8, 11, 12)), flush=True)
    if sys.argv[1] == 'R':
        def go(way, hid, n=3000):
            g = torch.Generator().manual_seed(1); w = WR(n, g, hid); k = torch.full((n,), K); up = 0.; hit = tot = 0; bel = torch.zeros(n)
            for t in range(I.L):
                w.sense(); f = w.v.argmax(1); l = w.lamp > .5; fr = (bel > 0) == l; a = {'answer': w.best, 'touch': f, 'rest': k, 'last outcome tells the lamp': torch.where(fr, k, f)}[way]; al = w.alive; s0 = w.store.clone(); _, _, ok, p, _ = w.step(a); got = w.store > s0 - .0349 + 1e-4; got = got | (s0 >= .955) & (w.store >= .999)
                truth = torch.where(a == K, got, ~got); bel = torch.where(truth == l, 1., -1.); up += float((I.whole(w.store) * w.alive).mean()) / I.L; hit += int((ok & p).sum()); tot += int(p.sum())
            return f'{hit / max(tot, 1):.2f} whole {up:.2f}'
        for hid in (False, True): print('R', 'exam ' if hid else 'lived', *(f'| {w}: {go(w, hid)}' for w in ('answer', 'touch', 'rest', 'last outcome tells the lamp')), flush=True)
class WN(rooms3.WT):
    """N: as M with sixteen ripening times (3..18), five of them never met in rearing. With only six times to live by, infants came to know those six by heart and got worse at new ones."""
    drain = .02
    def start(s): super().start(); c = torch.tensor([5, 8, 11, 14, 17] if s.hid else [3, 4, 6, 7, 9, 10, 12, 13, 15, 16, 18], device=DEV); s.tau = c[s.ri(len(c), s.n)]; s.since = s.tau.clone()
    def gain(s, a, e):   # a ripe meal withers: a fifth less for every beat it is left
        late = (s.since - s.tau).clamp(min=0); s.v = torch.where(s.v > .1, (.4 * (1 - .2 * late)).clamp(min=0.)[:, None], s.v); return super().gain(a, e)
I.WORLDS['N'] = WN; I.FLOOR['N'] = .69
if __name__ == '__main__' and sys.argv[1] == 'N':
    def go(way, hid, n=3000):
        g = torch.Generator().manual_seed(1); w = WN(n, g, hid); my = torch.full((n,), 99); k = torch.full((n,), K); up = 0.; hit = tot = 0; I.Base.floor = .2
        for t in range(I.L): w.sense(); f = w.food; a = w.best if way == 'answer' else torch.where(my >= way, f, k); ripe = w.since >= w.tau; my = torch.where((a == f) & ripe, 0, my + 1); _, _, ok, p, _ = w.step(a); up += float(I.whole(w.store).mean()) / I.L; hit += int((ok & p).sum()); tot += int(p.sum())
        I.Base.floor = 0.; return f'{hit / max(tot, 1):.2f} whole {up:.2f}'
    for hid in (False, True): print('N', 'exam ' if hid else 'lived', *(f'| {w}: {go(w, hid)}' for w in ('answer', 3, 5, 8, 11, 14, 17, 18)), flush=True)
