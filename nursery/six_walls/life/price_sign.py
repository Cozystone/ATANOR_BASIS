"""price_sign.py N T [d]      how loud is the lesson at the one look that matters?   The frozen births live in the many houses (half of the hands restless) ; at every first act after the first slide on a new glass: the surprise (what came after it, less what was expected), in units of its own spread, when the act is the one this house asks for, less when it is another one ; for several ways of looking ahead.  Processor only."""
import os, sys, types, runpy; A_ = sys.argv[1:]; S_ = 'WORK/'; HERE = S_ + 'life_home/'; src = open(HERE + 'try_many.py', encoding='utf-8').read()
d = A_[2] if len(A_) > 2 else '.1'; src = src.replace("Q = 'e.03/g.5/d.1/c1'", f"Q = 'e.03/g.5/d{d}/c1'").replace("N='6', T='128'", f"N='{A_[0]}', T='{A_[1]}'").replace("DWELL='192'", "DWELL='384'").replace("REBORN='2'", "REBORN='6'").replace("'cpu_try', '4', '7'", "'cpu_try', '0', '7'").replace("torch.set_num_threads(3)", "torch.set_num_threads(int(os.environ.get('TH', 6)))")
inner = src.index("exec(compile(src, 'many_homes.py', 'exec')"); G_ = {'__name__': '__main__', '__file__': HERE + 'many_homes.py'}; src = src[:inner] + "src = src[:src.rindex('print(time.strftime')]; exec(compile(src, 'many_homes.py', 'exec'), G_)"; exec(compile(src, 'try', 'exec'), {'G_': G_, '__name__': 'x'}); globals().update({k: v for k, v in G_.items() if not k.startswith('__')})
import torch, math; ev = []
def live2():
    global due_in; G_['goes'](0); R_, V, EV, CA = [], [], [], []
    for t in range(T):
        if t and t % 64 == 0: G_['goes'](t)
        cov, sh = w.under.any(1), w.shuts.clone(); kn = w.kn.clone(); law = w.num[:, 0].long(); L = me.look([(ix, w)]); a = L.a; slid = cov & (a < K) & (w.met < 0); new = G_['known2'] & cov & (w_seen != sh); w_seen[new] = sh[new]; G_['known2'] = (G_['known2'] | slid) & cov & (w.shuts == sh) & w.under.any(1); c = torch.where(slid, 0, torch.where(a == K, 1, 2)); EV.append(torch.where(new, c, -1)); CA.append(law); R_.append(L.r.clone()); V.append(L.v.clone())
    return [torch.stack(x) for x in (R_, V, EV, CA)]
G_['known2'] = torch.zeros(n, dtype=torch.bool); w_seen = torch.full((n,), -1); [live2() for _ in range(1)]; r, v, e, law = live2(); r2, v2, e2, law2 = live2(); r, v, e, law = [torch.cat([a_, b_]) for a_, b_ in ((r, r2), (v, v2), (e, e2), (law, law2))]; TT = len(r)
print(f'emptying {d} a look | {n} lives, {TT} looks | first acts at a new glass {int((e >= 0).sum())}, {float((e >= 0).float().mean()) :.4f} a look | reward a look mean {float(r.mean()):+.3f}, spread {float(r.std()):.3f}', flush=True)
for gam, lam in ((.95, .95), (.95, 1.), (.98, .95), (.9, .9)):
    adv = torch.zeros_like(r); z = torch.zeros(n); nv = v[-1]
    for t in range(TT - 1, -1, -1): dl = r[t] + gam * nv - v[t]; z = dl + gam * lam * z; adv[t] = z; nv = v[t]
    adv[-20:] = 0; b = ix // N; say = []
    for m in range(M):
        A = adv[:, b == m]; A = (A - A.mean()) / A.std(); E_ = e[:, b == m]; L_ = law[:, b == m]; RL = w.rl[b == m][None].expand_as(E_); q = []
        for who in (True, False):
            for lw, cl in ((1, 0), (3, 1), (4, 2)):
                a1, a0 = A[(E_ == cl) & (L_ == lw) & (RL == who)], A[(E_ >= 0) & (E_ != cl) & (L_ == lw) & (RL == who)]; q.append('%+.2f(%.2f;%d,%d)' % (float(a1.mean() - a0.mean()), float((a1.var() / max(1, len(a1)) + a0.var() / max(1, len(a0))) ** .5), len(a1), len(a0)))
        say.append(' '.join(q[:3]) + ' || ' + ' '.join(q[3:]))
    print(f'  look-ahead {gam} {lam}: right less wrong first act, in spreads (wobble; how many right, wrong), houses again / rest / another ; restless || own hands'); [print(f'     {BIRTHS[m]:6s} {say[m]}', flush=True) for m in range(M)]
