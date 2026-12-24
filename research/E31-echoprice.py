"""What would it be worth if what is recalled also reached the core (12-24 22:45), before anything is reared?   python echoprice.py WIRE [N]
The untrained memory organ of cells.py, a scripted hand, room G (inference: things in a hidden order, only neighbours are met until beat 44, then pairs never met side by side).
Lesson written about the thing just touched:
   feeling         what was felt (all a core can write that is told nothing of what was recalled)
   other + feeling what the memory said a beat ago about the thing NEXT to it, plus what was felt (possible only if recall reaches the core)
   half way        the thing's own word, moved ETA of the way there
Choice: the thing with the highest word."""
import os, sys, torch
_a = sys.argv; sys.argv = _a[:1] + ['-']; import cells as C, infant2 as I; sys.argv = _a
from infant2 import DEV, K, D, A, W, L, GAIN
from torch.nn import functional as f_
E3, EYE = C.E3, C.EYE
@torch.no_grad()
def go(wire, room, lesson, hid=True, n=512, eta=1., seed=5, gain=1., cap=9., judge='feeling'):
    g = torch.Generator(device=DEV).manual_seed(seed); I.Base.floor = .2; w = I.WORLDS[room](n, g, hid); I.Base.floor = 0.; i = torch.arange(n, device=DEV); o = C.organ(wire); ex = lambda x: x[None].expand(n, *x.shape).to(DEV)
    I.Base.floor = .2; mem = C.Cells(ex(o['PK1']), ex(o['SPA1']), C.ONE, 64, 2); felt = torch.zeros(n, C.FE, device=DEV); said = torch.zeros(n, K, device=DEV); hit_ = tot = near = nt = 0
    for t in range(L):
        w.sense(); rest = torch.stack([w.store, w.lamp], 1); hit = felt[:, D:D + K]; f = felt[:, -1:] / (10 * GAIN); r = felt[:, -1:]
        if t:
            own = (said * hit).sum(1, keepdim=True); other = (said * (1 - hit) * real).sum(1, keepdim=True) / ((1 - hit) * real).sum(1, keepdim=True).clamp(min=1)
            goal = (gain * other).clamp(-cap, cap) + sign; what = sign if lesson == 'feeling' else own + eta * (goal - own); mem.write(hit * real, torch.cat([what, r], 1), (lambda e: e[..., -1] ** 2) if judge == 'feeling' else (lambda e: e[..., 0] ** 2) if judge == 'lesson' else (lambda e: (e ** 2).sum(-1)), t)
        u = torch.cat([w.look, E3.expand(n, K, K), torch.cat([rest, w.sound, felt], 1)[:, None].expand(-1, K, -1)], 2) * C.SC1; said = mem.ask(u, t)[..., 0]; real = (w.look.square().sum(2) > 1e-6).float()
        a = (said + .01 * torch.rand(n, K, generator=g, device=DEV) - 99 * (1 - real)).argmax(1); v = w.v[i, a]; s0 = w.store.clone(); rw, e, ok, pr, _ = w.step(a); hit_ += (ok & pr).sum(); tot += pr.sum()
        if 30 <= t < 44: near += ok.sum(); nt += n
        sign = torch.sign(v)[:, None]; felt = torch.cat([f_.pad(w.look, (0, 0, 0, 1))[i, e], EYE[e], EYE[a], rw[:, None] * 10], 1)
    I.Base.floor = 0.; return float(hit_ / tot), float(near) / nt
if __name__ == '__main__':
    wire, n = int(sys.argv[1]), int(sys.argv[2]) if len(sys.argv) > 2 else 512
    for ls, k, j in (('feeling', 1., 'feeling'), ('other', 1., 'feeling'), ('other', 2., 'feeling'), ('feeling', 1., 'lesson'), ('other', 1., 'lesson'), ('other', 2., 'lesson')): x = go(wire, 'G', ls, n=n, gain=k, judge=j); print(f'wire {wire} room G lesson {ls:8s} heard {k:.0f} times as loud, sheets judged by {j:8s} | never-met far pairs {x[0]:.2f} | neighbours, beats 30-43 {x[1]:.2f}', flush=True)
