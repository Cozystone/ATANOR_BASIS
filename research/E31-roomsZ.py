"""Z: when, in seconds. Room N with no beat in it: looks come 1/4 to 2 seconds apart, the world runs on between them, nothing tells how much time has gone by.
One of three things feeds; after a meal it needs its own time (3..18 s, differs from life to life; 5, 8, 11, 14, 17 s only in the exam) to ripen; ripe food withers by a fifth a second; an early or wrong touch hurts a little for as long as it lasts.
right, for each ripening after the first 24 s that was looked at both in the last second before and the first second after: half for not touching before, half for touching after. (At one look a second: room N's exam.)"""
import torch, infant2 as I
from infant2 import K, DEV
class WZ(I.Base):
    drain, dt, eps = .02, 1., 1e-3
    def start(s):
        s.base = s.looks(K); c = torch.tensor([5, 8, 11, 14, 17] if s.hid else [3, 4, 6, 7, 9, 10, 12, 13, 15, 16, 18], device=DEV).float(); s.tau = c[s.ri(len(c), s.n)]; s.since = s.tau.clone(); s.clock = torch.zeros(s.n, device=DEV); s.o = s.order(); z = lambda: torch.zeros(s.n, dtype=torch.bool, device=DEV); s.b, s.bt, s.f, s.ft = z(), z(), z(), z(); s.probe = z(); s.best = torch.zeros(s.n, dtype=torch.long, device=DEV)
    def sense(s): s.look = s.base[s.i[:, None], s.o]; s.food = (s.o == 0).long().argmax(1); s.ripe = s.since >= s.tau - s.eps; s.best = torch.where(s.ripe, s.food, K)
    def step(s, a):
        dt = s.dt; T = a == s.food; late = (s.since - s.tau).clamp(min=0); B = ~s.ripe & (s.since >= s.tau - 1 - s.eps); A = s.ripe & (s.since < s.tau + 1 - s.eps); s.b |= B; s.bt |= B & T; s.f |= A; s.ft |= A & T
        ate = T & s.ripe; dv = torch.where(ate, (.4 * (1 - .2 * late)).clamp(min=0), torch.where(a < K, -.06 * dt * s.harm, 0.)); nxt = s.since + dt; done = ate | (s.ripe & (nxt >= s.tau + 1 - s.eps) & A)
        pr = done & s.b & s.f & (s.clock >= 24); ok = (~s.bt).float() * .5 + s.ft.float() * .5
        for q in ('b', 'bt', 'f', 'ft'): setattr(s, q, getattr(s, q) & ~ate)
        w0 = I.whole(s.store); s.store = (s.store + dv - s.drain * dt).clamp(s.floor, 1) * s.alive; died = s.alive & (s.store <= 0); al = s.alive; s.alive = al & ~died; s.since = torch.where(ate, dt, nxt); c = s.clock; s.clock = c + dt; new = (s.clock + s.eps).floor() > (c + s.eps).floor(); s.o = torch.where(new[:, None], s.order(), s.o); s.t += 1
        return (I.whole(s.store) - w0) * al, a, ok, pr & al, died
I.WORLDS['Z'] = WZ; I.FLOOR['Z'] = .69
if __name__ == '__main__':
    n = 2000
    for pace, L in ((None, 80), (1., 64), (.5, 128), (.25, 256)):
        out = []
        for way in ('knows', 'rests', 'touches', 5., 8., 9.5, 11., 14.):
            g = torch.Generator(device=DEV).manual_seed(1); I.Base.floor = .2; w = WZ(n, g, True); my = torch.full((n,), 99., device=DEV); up = hit = tot = 0.
            for t in range(L):
                w.dt = torch.exp(torch.rand(n, generator=g, device=DEV) * 2.0794 - 1.3863) if pace is None else torch.full((n,), pace, device=DEV); w.sense(); k = torch.full((n,), K, device=DEV); a = w.best if way == 'knows' else k if way == 'rests' else w.food if way == 'touches' else torch.where(my >= way - 1e-3, w.food, k); ate = (a == w.food) & w.ripe; _, _, ok, pr, _ = w.step(a); my = torch.where(ate, w.dt, my + w.dt); up += float((I.whole(w.store)).mean()) / L; hit += float((ok * pr).sum()); tot += float(pr.sum())
            I.Base.floor = 0.; out.append(f'{way} {hit / max(1, tot):.2f} ({up:.2f})')
        print(f'{"uneven" if pace is None else pace} asked {tot / n:.1f} a life |', ' | '.join(out), flush=True)
