"""(12-30 04:22, seat 기억) ga's law of the night (walls/w3/keep_home.py), with one thing changed: the sixty steps of the night are walked by the turned rule instead of by Adam.  Same moments, same lots, same momentum; only the measure in which a step is short or long is childhood's (axes_one5.pt, measured once in the brain at birth).
RATE is told as the Adam rate that would learn as fast to the first order.  Everything else is ga's: LAW=night RULE=turn|adam LR=1e-4 STEPS=60 SEED=201 OUT=.. SAVE=.. python keep_turn.py WORLDS TWINS DAYS LOOKS"""
import os, sys, torch
AX = torch.load('WORK/memory_seat/' + os.environ.get('AXES', 'axes_one5.pt'), map_location='cpu'); NM = torch.load('WORK/memory_seat/shapes.pt', map_location='cpu')['names']; NL = max(b for _, a, b, _ in NM)
class Walk:
    def __init__(s, P, lr, damp=.01, b1=.9, b2=.999): s.P, s.lr, s.b1, s.b2, s.n = P, lr, b1, b2, 0; F = AX['FT']; s.W = (F > 0) / (F + damp * F[F > 0].mean()); s.used = (AX['F'] > 0).float(); s.m = s.v = None
    def zero_grad(s): [setattr(v, 'grad', None) for v in s.P.values()]
    def turn(s, g, back=False):
        o = g.clone()
        for k, a, b, z in NM:
            if k in AX['U']: l, r = AX['U'][k]; w = g[:, a:b].reshape(-1, *z); o[:, a:b] = (l @ w @ r.T if back else l.T @ w @ r).reshape(-1, b - a)
        return o
    @torch.no_grad()
    def step(s):
        M = len(next(iter(s.P.values()))); d = torch.zeros(M, NL)
        for k, a, b, z in NM:
            if k in s.P and s.P[k].grad is not None: d[:, a:b] = s.P[k].grad.reshape(M, -1)
        d = d * s.used; s.m, s.v = (torch.zeros_like(d), torch.zeros_like(d)) if s.m is None else (s.m, s.v); s.n += 1; s.m.lerp_(d, 1 - s.b1); s.v.lerp_(d * d, 1 - s.b2); m, v = s.m / (1 - s.b1 ** s.n), s.v / (1 - s.b2 ** s.n); t = s.turn(m)
        quick = (m * m / (v.sqrt() + 1e-8)).sum(1, keepdim=True) / (s.W * t * t).sum(1, keepdim=True).clamp(min=1e-30); way = s.lr * quick * s.turn(s.W * t, True) * s.used
        for k, a, b, z in NM:
            if k in s.P and s.P[k].grad is not None: s.P[k].sub_(way[:, a:b].reshape(s.P[k].shape))
p = 'D:/ATANOR-experiments/world-first/core/next/papers/walls/w3/keep_home.py'; src = open(p, encoding='utf-8').read(); a = "opt = torch.optim.Adam([v for v in P.values() if v.requires_grad], LR)"; assert src.count(a) == 1; __file__ = p
b = "        Lk, St, Pr = (torch.stack(x) for x in zip(*day)); who = nx if LAW == 'other' else i; e = []"; assert src.count(b) == 1
if os.environ.get('FRESH'): src = src.replace(b, b + "; opt.n, opt.m, opt.v = 0, None, None")      # FRESH=1: every night begins with means of its own
exec(src.replace(a, 'opt = Walk(P, LR)') if os.environ.get('RULE', 'turn') == 'turn' else src)
