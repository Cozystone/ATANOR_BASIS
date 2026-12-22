"""New exam against the saved old one (E28: grow41/exam_{tag}_58100000_{arm}.npz, 512 lives).   python examcheck.py X0,X1,X2,X3,X4 grown[,hand] [lineages at once]"""
import boot, sys, time, gc
import numpy as np, torch
import grow41 as G, fast as Fa
tags, arms = sys.argv[1].split(','), sys.argv[2].split(','); per = int(sys.argv[3]) if len(sys.argv) > 3 else 5; seed = 58100000; todo = [(t, a) for t in tags for a in arms]
for q in range(0, len(todo), per):
    part = todo[q:q + per]; c0 = {t: G.model(t) for t, _ in part}; t0 = time.time(); res = Fa.exam_many([(c0[t], Fa.theta(t, a)) for t, a in part], seed); dt = time.time() - t0; gc.collect()
    print(f'{len(part)} exams of 512 lives in {dt:.1f} s', flush=True)
    for (t, a), (s, fix, meals) in zip(part, res):
        o = np.load(G.OUT / f'exam_{t}_{seed}_{a}.npz'); f = lambda s, fix, meals: np.stack([s[:, :, 1].mean(1), s[:, -1, 2], fix, meals], 1).astype(float); u, v = f(o['seq'], o['fix'], o['meals']), f(s, fix, meals); d = v - u; same = [(o['seq'] == s).all((1, 2)).mean(), ((o['fix'] == fix) & (o['meals'] == meals)).mean()]
        print(t, a, ' '.join(f'{k} {100*x:.2f}->{100*y:.2f} ({100*e:+.2f} +- {100*z:.2f})' for k, x, y, e, z in zip(('refed', 'end', 'still', 'meals'), u.mean(0), v.mean(0), d.mean(0), d.std(0) / len(d) ** .5)), f'| lives with the very same record: rounds {same[0]:.3f} still room {same[1]:.3f}', flush=True)
