"""price_all.py N T [d]      (12-30 11:15) as price_sign.py, but over EVERY look under a glass, not the first act alone: the surprise at a look that does what this house asks for (n: says the name of what is covered ; p: pushes at it ; q: touches nothing covered and says nothing ; r: lies still ; o: touches an open thing) less at a look that does not.  A house of eight looks in peace cannot speak at its first look: whoever pushed first has lost one look of nine.         The frozen births live in the many houses (half of the hands restless) ; at every first act after the first slide on a new glass: the surprise (what came after it, less what was expected), in units of its own spread, when the act is the one this house asks for, less when it is another one ; for several ways of looking ahead.  Processor only."""
import os, sys, types, runpy, re; A_ = sys.argv[1:]; S_ = 'WORK/'; HERE = S_ + 'life_home/'; src = open(HERE + 'try_many.py', encoding='utf-8').read()
d = A_[2] if len(A_) > 2 else '.1'; src = src.replace("Q = 'e.03/g.5/d.1/c1'", f"Q = '{os.environ.get('Q_', 'e.03/g.5')}/d{d}/c1'").replace('LONG=60', 'LONG=' + os.environ.get('LONG_', '60')).replace("N='6', T='128'", f"N='{A_[0]}', T='{A_[1]}'").replace("DWELL='192'", "DWELL='384'").replace("REBORN='2'", "REBORN='6'").replace("'cpu_try', '4', '7'", "'cpu_try', '0', '7'").replace("torch.set_num_threads(3)", "torch.set_num_threads(int(os.environ.get('TH', 6)))")
src = src.replace("os.environ.update(", "os.environ.update(**{'MOVE_': ''}); os.environ.update(") if 0 else src; HO = os.environ.get('HOUSES_'); src = re.sub(r"MOVE=f'HOUSES=[^']*'", "MOVE='HOUSES=" + ','.join(f"{h}/{os.environ.get('Q_', 'e.03/g.5')}/d{d}/c{os.environ.get('SOUND', '1')}" for h in HO.split(',')) + "'", src) if HO else src; inner = src.index("exec(compile(src, 'many_homes.py', 'exec')"); G_ = {'__name__': '__main__', '__file__': HERE + 'many_homes.py'}; src = src[:inner] + "src = src[:src.rindex('print(time.strftime')]; exec(compile(src, 'many_homes.py', 'exec'), G_)"; exec(compile(src, 'try', 'exec'), {'G_': G_, '__name__': 'x'}); globals().update({k: v for k, v in G_.items() if not k.startswith('__')})
import torch, math; ev = []; LAWS = ((1, (0,)), (2, (1, 2)), (0, (0,))) if 'npq' in os.environ else ((1, (0,)), (3, (1,)), (4, (2,))); isin = lambda x, c: torch.isin(x, torch.tensor(c))      # npq=1: houses of a name, of pushing, of leaving in peace (right there: anything but again) ; the third column is then the houses of a name, 'again' less another act
def live2():
    global due_in; G_['goes'](0); R_, V, OK_, CV, LW = [], [], [], [], []
    for t in range(T):
        if t and t % 64 == 0: G_['goes'](t)
        food = w.role.argmin(1); cov = w.under[w.i, food].clone(); und0 = w.under.clone(); law = w.num[:, 0].long().clone(); o0 = w.o.clone(); L = me.look([(ix, w)]); a = L.a; th = o0[w.i, a.clamp(max=K - 1)]; slid = (a < K) & und0[w.i, th]; lies = a == K; away = (a < K) & ~slid
        ok = torch.where(law == 0, w.und & (w.named == food), torch.where(law == 1, slid & (th == food), torch.where(law == 2, ~slid & ~w.spoke, torch.where(law == 3, lies, away)))); OK_.append(ok); CV.append(cov); LW.append(law); R_.append(L.r.clone()); V.append(L.v.clone())
    return [torch.stack(x) for x in (R_, V, OK_, CV, LW)]
[live2() for _ in range(1)]; A1_, A2_ = live2(), live2(); r, v, ok, cv, law = [torch.cat([a_, b_]) for a_, b_ in zip(A1_, A2_)]; TT = len(r); names = 'npqro'; here = sorted(set(w.table[:, 0].long().tolist())); b = ix // N
print(os.environ.get('Q_', 'e.03/g.5'), 'long', os.environ.get('LONG_', '60'), '| houses', os.environ.get('HOUSES_', 'p3,r2,o2'), '| emptying', d, 'a look, hurt x', os.environ.get('HARM', '1'), ', belly', os.environ.get('EQB', '.5'), f'when a glass falls | {n} lives, {TT} looks, covered {float(cv.float().mean()):.2f} | reward a look mean {float(r.mean()):+.3f}, spread {float(r.std()):.3f}', flush=True)
for gam, lam in [tuple(map(float, x.split('/'))) for x in os.environ.get('AHEAD', '.95/.95').split(',')]:
    adv = torch.zeros_like(r); z = torch.zeros(n); nv = v[-1]
    for t in range(TT - 1, -1, -1): dl = 10 * r[t] + gam * nv - v[t]; z = dl + gam * lam * z; adv[t] = z; nv = v[t]
    adv[-20:] = 0; ALL = {k: 0. for k in here}
    for m in range(M):
        A = adv[:, b == m]; A = (A - A.mean()) / A.std(); row = []
        for who in (True, False):
            for k in here:
                q = cv[:, b == m] & (law[:, b == m] == k) & (w.rl[b == m][None] == who); g = ok[:, b == m]; a1, a0 = A[q & g], A[q & ~g]
                if len(a1) < 10 or len(a0) < 10: row.append(f'{names[k]} -'); continue
                df, wb = float(a1.mean() - a0.mean()), float((a1.var() / len(a1) + a0.var() / len(a0)) ** .5) * 3; row.append(f'{names[k]} {df:+.2f}({wb:.2f};{len(a1)},{len(a0)})')      # neighbouring looks of a life are not independent: the wobble is taken three times as wide
                if who: ALL[k] += (df / wb) * abs(df / wb)
        print(f'     {BIRTHS[m]:6s} restless ' + ' '.join(row[:len(here)]) + ' || own ' + ' '.join(row[len(here):]), flush=True)
    print(f'  look-ahead {gam} {lam}: voice of the restless by law (squares of difference over a threefold wobble, signed, four births): ' + ' '.join(f'{names[k]} {v_:+.0f}' for k, v_ in ALL.items()), flush=True)
