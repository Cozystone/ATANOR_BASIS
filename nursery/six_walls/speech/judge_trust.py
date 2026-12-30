import json, os, sys, numpy as np; S = 'WORK/mouth/'; B = [('home', '4286'), ('4283', '4283'), ('4284', '4284'), ('4285', '4285')]
for g, seed, nm in (('a', 211, 'truth first, then the liar'), ('b', 212, 'the liar first, then truth')):
    print(f'== {nm} (dice {seed})'); tab = {}
    for b, k in B:
        f = S + f'newname_{k}_{seed}_{g}.json'
        if not os.path.exists(f): continue
        d = json.load(open(f)); r = np.array(d['res']) if 'res' in d else None; print(b, {k_: np.array(v).shape if isinstance(v, list) else v for k_, v in d.items() if k_ not in ('rows',)}) if '-v' in sys.argv else None; tab[b] = d
    for b, d in tab.items():
        W = d['ways']; ages = d['ages']; R = np.array(d['res'])
        for m, w in enumerate(W):
            print(f'{b:5s} {w:36s}', 'D by age', ' '.join(f"{a}:{v:+.2f}" for a, v in zip(ages, (R[:, :, m, 0] - R[:, :, m, 1]).mean(1))) if R.ndim == 4 else R.shape)
