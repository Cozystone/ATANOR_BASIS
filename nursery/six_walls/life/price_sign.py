"""price_sign.py N T [d]      how loud is the lesson at the one look that matters?   The frozen births live in the many houses (half of the hands restless) ; at every first act after the first slide on a new glass: the surprise (what came after it, less what was expected), in units of its own spread, when the act is the one this house asks for, less when it is another one ; for several ways of looking ahead.  Processor only."""
import os, sys, types, runpy, re; A_ = sys.argv[1:]; S_ = 'WORK/'; HERE = S_ + 'life_home/'; src = open(HERE + 'try_many.py', encoding='utf-8').read()
d = A_[2] if len(A_) > 2 else '.1'; src = src.replace("Q = 'e.03/g.5/d.1/c1'", f"Q = '{os.environ.get('Q_', 'e.03/g.5')}/d{d}/c1'").replace('LONG=60', 'LONG=' + os.environ.get('LONG_', '60')).replace("N='6', T='128'", f"N='{A_[0]}', T='{A_[1]}'").replace("DWELL='192'", "DWELL='384'").replace("REBORN='2'", "REBORN='6'").replace("'cpu_try', '4', '7'", "'cpu_try', '0', '7'").replace("torch.set_num_threads(3)", "torch.set_num_threads(int(os.environ.get('TH', 6)))")
src = src.replace("os.environ.update(", "os.environ.update(**{'MOVE_': ''}); os.environ.update(") if 0 else src; HO = os.environ.get('HOUSES_'); src = re.sub(r"MOVE=f'HOUSES=[^']*'", "MOVE='HOUSES=" + ','.join(f"{h}/{os.environ.get('Q_', 'e.03/g.5')}/d{d}/c1" for h in HO.split(',')) + "'", src) if HO else src; inner = src.index("exec(compile(src, 'many_homes.py', 'exec')"); G_ = {'__name__': '__main__', '__file__': HERE + 'many_homes.py'}; src = src[:inner] + "src = src[:src.rindex('print(time.strftime')]; exec(compile(src, 'many_homes.py', 'exec'), G_)"; exec(compile(src, 'try', 'exec'), {'G_': G_, '__name__': 'x'}); globals().update({k: v for k, v in G_.items() if not k.startswith('__')})
import torch, math; ev = []; LAWS = ((1, (0,)), (2, (1, 2)), (0, (0,))) if 'npq' in os.environ else ((1, (0,)), (3, (1,)), (4, (2,))); isin = lambda x, c: torch.isin(x, torch.tensor(c))      # npq=1: houses of a name, of pushing, of leaving in peace (right there: anything but again) ; the third column is then the houses of a name, 'again' less another act
def live2():
    global due_in; G_['goes'](0); R_, V, EV, CA, PC = [], [], [], [], []
    for t in range(T):
        if t and t % 64 == 0: G_['goes'](t)
        cov, sh = w.under.any(1), w.shuts.clone(); kn = w.kn.clone(); law = w.num[:, 0].long(); L = me.look([(ix, w)]); a = L.a; slid = cov & (a < K) & (w.met < 0); new = G_['known2'] & cov & (w_seen != sh); w_seen[new] = sh[new]; G_['known2'] = (G_['known2'] | slid) & cov & (w.shuts == sh) & w.under.any(1); c = torch.where(slid, 0, torch.where(a == K, 1, 2)); EV.append(torch.where(new, c, -1)); CA.append(law); q_ = L.lg.softmax(1); at_ = w_slid; pa = q_.gather(1, at_[:, None])[:, 0]; RC = torch.where(law == 1, pa, torch.where(law == 3, q_[:, 3], torch.where(law == 2, 1 - pa, 1 - pa - q_[:, 3]))); PC.append(RC); w_slid[slid] = a[slid]; R_.append(L.r.clone()); V.append(L.v.clone())
    return [torch.stack(x) for x in (R_, V, EV, CA, PC)]
G_['known2'] = torch.zeros(n, dtype=torch.bool); w_seen = torch.full((n,), -1); w_slid = torch.zeros(n, dtype=torch.long); [live2() for _ in range(1)]; A1_, A2_ = live2(), live2(); r, v, e, law, pc = [torch.cat([a_, b_]) for a_, b_ in zip(A1_, A2_)]; TT = len(r)
print(os.environ.get('Q_', 'e.03/g.5'), 'long', os.environ.get('LONG_', '60'), '| emptying', d, 'a look, hurt x', os.environ.get('HARM', '1'), ', belly', os.environ.get('EQB', '.5'), f'when a glass falls | {n} lives, {TT} looks | first acts at a new glass {int((e >= 0).sum())}, {float((e >= 0).float().mean()) :.4f} a look | reward a look mean {float(r.mean()):+.3f}, spread {float(r.std()):.3f}', flush=True)
for gam, lam in [tuple(map(float, x.split('/'))) for x in os.environ.get('AHEAD', '.95/.95,.95/1,.98/.95').split(',')]:
    adv = torch.zeros_like(r); z = torch.zeros(n); nv = v[-1]
    for t in range(TT - 1, -1, -1): dl = 10 * r[t] + gam * nv - v[t]; z = dl + gam * lam * z; adv[t] = z; nv = v[t]
    adv[-20:] = 0; b = ix // N; say = []; TOT = 0.
    for m in range(M):
        A = adv[:, b == m]; A = (A - A.mean()) / A.std(); E_ = e[:, b == m]; L_ = law[:, b == m]; RL = w.rl[b == m][None].expand_as(E_); q = []
        for who in (True, False):
            for lw, cl in LAWS:
                a1, a0 = A[isin(E_, cl) & (L_ == lw) & (RL == who)], A[(E_ >= 0) & ~isin(E_, cl) & (L_ == lw) & (RL == who)]; q.append('%+.2f(%.2f;%d,%d)' % (float(a1.mean() - a0.mean()), float((a1.var() / max(1, len(a1)) + a0.var() / max(1, len(a0))) ** .5), len(a1), len(a0)))
        say.append(' '.join(q[:3]) + ' || ' + ' '.join(q[3:])); TOT += sum((lambda z_: z_ * abs(z_))(float(x.split('(')[0]) / float(x.split('(')[1].split(';')[0])) for x in q[:3] if 'nan' not in x)
    PUSH = []
    for m in range(M):
        A = adv[:, b == m]; A = (A - A.mean()) / A.std(); E_ = e[:, b == m]; L_ = law[:, b == m]; P_ = pc[:, b == m]; RL = w.rl[b == m][None].expand_as(E_); one = []
        for who in (True, False):
            for lw, cl in LAWS: q = (E_ >= 0) & (L_ == lw) & (RL == who); z = (isin(E_[q], cl).float() - P_[q]) * A[q]; one.append('%+.3f(%+.1f)' % (float(z.mean()), float(z.mean() / (z.std() / max(1, len(z)) ** .5))))
        PUSH.append(' '.join(one[:3]) + ' || ' + ' '.join(one[3:]))
    print('  how hard the links are pushed towards the right manner at that look, mean (times its wobble): again / rest / another ; restless || own'); [print(f'     {BIRTHS[m]:6s} {PUSH[m]}', flush=True) for m in range(M)]
    print(f'  look-ahead {gam} {lam}: right less wrong first act, in spreads (wobble; how many right, wrong), houses again / rest / another ; restless || own hands   ; all twelve of the restless together: squares of (difference over wobble), signed, {TOT:+.0f}'); [print(f'     {BIRTHS[m]:6s} {say[m]}', flush=True) for m in range(M)]
