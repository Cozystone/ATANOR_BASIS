# how a running rearing stands: per birth the last exam, right share fed / alive when nobody holds the belly.   python tmp/g3lead/alive.py RUN [all]
import json, sys, numpy as np
J = json.load(open(f'trial/{sys.argv[1]}.json')); R = [r for r in 'ADGHKNPR' if r in J[0]['rooms']]; by = {}
for j in J:
    h = j['H'][-1]; by.setdefault(int(j['gifts']), []).append([[h[r][i] for r in R] for i in (0, 2, 3)] + [[h['G'][4]] * len(R)])
    print(int(j['seed']), f"gifts {int(j['gifts']):3d} u{h['u']}", ' '.join(f"{r} {h[r][0]:.2f}{h[r][2]:+.2f}/{h[r][3]:.2f}" for r in R), f"misled {h['G'][4]:.2f}")
print('\nmean of each wiring: right, gap, alive unheld'); 
for g, v in by.items(): v = np.array(v).mean(0); print(f'gifts {g:3d} ({len(by[g])})', ' '.join(f'{r} {a:.2f}{b:+.2f}/{c:.2f}' for r, a, b, c in zip(R, *v[:3])), f'misled {v[3][0]:.2f}')
if 'all' in sys.argv:
    print('\nalive unheld by exam, mean of each wiring')
    for r in R:
        for g in by: print(r, f'gifts {g:3d}', ' '.join(f"{np.mean([j['H'][q][r][3] for j in J if int(j['gifts']) == g]):.2f}" for q in range(len(J[0]['H']))))
