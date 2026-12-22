"""Y: have I been here before? In seconds. In the first 12 s it meets six things, two at a time, and finds out by touching which are good (three good, three bad). Then they are gone, and it lives among other things
(new pairs every 4 s, never to come again). Much later (18..46 s) they come back for 13.5 s in all nine pairs of a good and a bad one (six of them never seen together), 1.5 s each; what is around in between feeds poorly, so this is when it can fill up.
right = the first look at the first returning pair: takes the good one. (Only the first pair back counts: later ones could be learnt anew.) Knowing nothing = .50, resting = 0. Exam: gone for a time never met in rearing. Nothing tells it that these are old."""
import torch, infant2 as I
from infant2 import K, D, DEV
class WY(I.Base):
    drain, dt, eps, gone, big, small = .02, 1., 1e-3, None, .2, .025
    def start(s):
        s.six = s.looks(6); c = torch.tensor([25, 33, 41] if s.hid else [18, 20, 22, 28, 30, 36, 38, 44, 46], device=DEV).float(); s.back = c[s.ri(len(c), s.n)] if s.gone is None else torch.full((s.n,), float(s.gone), device=DEV)
        s.clock = torch.zeros(s.n, device=DEV); s.was = torch.full((s.n,), -1, device=DEV); s.match = s.r(s.n, 9).argsort(1); s.look = torch.zeros(s.n, K, D, device=DEV); s.v = torch.zeros(s.n, K, device=DEV); s.probe = torch.zeros(s.n, dtype=torch.bool, device=DEV); s.best = torch.zeros(s.n, dtype=torch.long, device=DEV)
    def sense(s):
        t = s.clock + s.eps; first = t < 12; ret = (t >= s.back) & (t < s.back + 13.5); j = torch.where(first, (t / 2).floor() % 3, torch.where(ret, ((t - s.back) / 1.5).floor(), 0.)).long().clamp(max=8); m = s.match[s.i, j]
        scene = torch.where(first, (t / 2).floor(), torch.where(ret, 100 + j.float(), 1000 + (t / 4).floor())).long(); new = scene != s.was; s.was = scene; good = s.six[s.i, torch.where(ret, m // 3, j.clamp(max=2))]; bad = s.six[s.i, 3 + torch.where(ret, m % 3, j.clamp(max=2))]; fresh = s.looks(2); old = first | ret
        three = torch.stack([torch.where(old[:, None], good, fresh[:, 0]), torch.where(old[:, None], bad, fresh[:, 1]), torch.zeros_like(good)], 1); v = torch.tensor([1., -1., 0.], device=DEV) * torch.where(ret, s.big, torch.where(first, .08, s.small))[:, None]; o = s.order()
        s.look = torch.where(new[:, None, None], three[s.i[:, None], o], s.look); s.v = torch.where(new[:, None], v.gather(1, o), s.v); s.best = s.v.argmax(1); s.probe = new & ret & (j < 1); s.ret = ret; s.spent = torch.where(new, False, s.spent) if hasattr(s, 'spent') else torch.zeros_like(new)
    def step(s, a):
        e = a; g = torch.where(a < K, s.v[s.i, a.clamp(max=K - 1)], 0.); hit = s.ret & (a < K) & ~s.spent; dv = torch.where(s.ret, g * hit, g * s.dt); s.spent = s.spent | hit; dv = torch.where(dv < 0, dv * s.harm, dv); w0 = I.whole(s.store)
        s.store = (s.store + dv - s.drain * s.dt).clamp(s.floor, 1) * s.alive; died = s.alive & (s.store <= 0); al = s.alive; s.alive = al & ~died; s.clock = s.clock + s.dt; s.t += 1; return (I.whole(s.store) - w0) * al, a, a == s.best, s.probe & al, died
I.WORLDS['Y'] = WY; I.FLOOR['Y'] = .5
if __name__ == '__main__':
    n = 2000
    for big, small in ((.2, .025),):
        WY.big, WY.small = big, small
        for hid in (False, True):
            out = []
            for way in ('remembers', 'learns only the present', 'rests when back', 'learns anew when back'):
                g = torch.Generator(device=DEV).manual_seed(1); w = WY(n, g, hid); up = hit = tot = 0.; tried = torch.full((n,), -1, device=DEV)
                for t in range(80):
                    w.dt = torch.exp(torch.rand(n, generator=g, device=DEV) * 2.0794 - 1.3863); w.sense(); blank = w.look.abs().sum(2) == 0; guess = (torch.rand(n, K, generator=g, device=DEV) - blank * 9.).argmax(1); fresh = w.was != tried; tried = w.was
                    now = torch.where(fresh, guess, w.best); rest = torch.full((n,), K, device=DEV); late = torch.where(w.clock >= w.back + 4.5, w.best, guess); a = {'remembers': torch.where(w.ret, w.best, now), 'learns only the present': torch.where(w.ret, guess, now), 'rests when back': torch.where(w.ret, rest, now), 'learns anew when back': torch.where(w.ret, late, now)}[way]; _, _, ok, p, _ = w.step(a); up += float((I.whole(w.store) * w.alive).mean()) / 80; hit += float((ok & p).sum()); tot += float(p.sum())
                out.append(f'{way} {hit / max(1, tot):.2f} whole {up:.2f} alive {float(w.alive.float().mean()):.2f}')
            print(big, small, 'exam ' if hid else 'lived', f'asked {tot / n:.1f} |', ' | '.join(out), flush=True)
