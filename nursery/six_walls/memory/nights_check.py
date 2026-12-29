"""(12-30 04:48, seat 기억) Does nights.night walk exactly the night that was read (keep_turn.py: ga's keep_home.py with the turned step)?  The same two short days, once with ga's own lesson, once with nights.py in its place.  Processor only.   python nights_check.py"""
import os, sys, io, contextlib, re, torch
ME = 'WORK/memory_seat/'; sys.path.insert(0, 'WORK/nursery/night/live')
os.environ.update(LAW='night', SEED='301', LR='1e-4', STEPS='12', THREADS='4', RULE='turn')
src = open(ME + 'keep_turn.py', encoding='utf-8').read(); head, tail = src.split("p = 'D:/ATANOR", 1); p = 'D:/ATANOR-experiments/world-first/core/next/papers/walls/w3/keep_home3.py'; ga = open(p, encoding='utf-8').read(); a = "opt = torch.optim.Adam([v for v in P.values() if v.requires_grad], LR)"; assert ga.count(a) == 1
def run(mine):
    os.environ['OUT'] = ME + f'kt/check_{int(mine)}.S'; os.environ['SAVE'] = ME + f'kt/check_{int(mine)}.pt'; sys.argv = ['x', '3', '2', '3', '200']; G = {'__name__': 'x', '__file__': p}; exec(head, G); t = ga.replace(a, 'opt = Walk(P, LR)')
    if mine:
        b = "def lesson(mom, st, steps):"; assert t.count(b) == 1; t = t.replace(b, '''import nights
OFFS = {k: (a_, b_, z_) for k, a_, b_, z_ in NM}
def named_(x): return {k: (x[:, OFFS[k][0]:OFFS[k][1]].reshape(len(x), *OFFS[k][2]) if k in OFFS and P[k].requires_grad else v.detach()) for k, v in P.items()}
WALK = nights.Walk(opt)
def lesson(mom, st, steps):
    Lk, St, Pr = (torch.stack(x) for x in zip(*mom)); X = torch.zeros(len(mom), M, 51); X[..., :24] = Lk.flatten(2); X[..., 32] = St; th = torch.zeros(M, NL)
    for k, (a_, b_, z_) in OFFS.items():
        if k in P: th[:, a_:b_] = P[k].detach().reshape(M, -1)
    e0, e1 = nights.night(J, OP, named_, th, opt, nights.of_the_day(X, Pr, BATCH, nt), steps, LR, walk=WALK); q = named_(th)
    with torch.no_grad(): [v.copy_(q[k]) for k, v in P.items()]
    return [float(e0.mean()), float(e1.mean())]
def lesson_ga(mom, st, steps):''')
    out = io.StringIO()
    with contextlib.redirect_stdout(out): out.reconfigure = lambda **k: None; exec(t, G)
    return [re.sub(r'\| \d+s$', '', x) for x in out.getvalue().splitlines()]
A = run(False); B = run(True); print('\n'.join(A)); print('--- with nights.py'); print('\n'.join(B)); x, y = torch.load(ME + 'kt/check_0.pt'), torch.load(ME + 'kt/check_1.pt'); P0 = max(float((u[k] - v[k]).abs().max()) for u, v in zip(x, y) for k in u); way = max(float((u[k] - x[0][k]).abs().max()) for u in x[1:] for k in u); print('the same words:', A == B, '| links apart at most %.2e (between two of these brains %.2e)' % (P0, way))
