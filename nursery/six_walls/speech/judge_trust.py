import json, os, numpy as np; S = 'WORK/mouth/'; B = [('home', '4286'), ('4283', '4283'), ('4284', '4284'), ('4285', '4285')]; SH = {'image noheed worth bything quick': 'learnt trust', 'image noheed quick': 'always given', 'deaf quick': 'deaf', 'two quick': 'note: always', 'two rate quick': 'note: share right', 'two laststep quick': 'note: last one', 'two deaf quick': 'note: deaf'}
for g, seed, nm in (('a', 211, 'TRUTH FIRST, then the liar'), ('b', 212, 'THE LIAR FIRST, then truth')):
    T = {}
    for b, k in B:
        f = S + f'newname_{k}_{seed}_{g}.json'
        if os.path.exists(f): T[b] = json.load(open(f))
    if not T: continue
    d0 = next(iter(T.values())); ages = d0['ages']; print(f'== {nm} (dice {seed}); D = goes when called - goes when not, a new name heard once or twice; at looks {ages}')
    for w, s in SH.items():
        for b, d in T.items():
            m = d['ways'].index(w)
            if s.startswith('note') and b != 'home': continue
            go = np.array(d['go']); D = (go[:, :, 0, m] - go[:, :, 1, m]).mean(1); wo = np.array(d['worth'])[:, m]; r = [x['belly'][m] / d['Q'] / d['N'] for x in d['rows']]; dm = d['ways'].index('deaf quick' if not s.startswith('note') else 'two deaf quick'); rd = [x['belly'][dm] / d['Q'] / d['N'] for x in d['rows']]
            print(f"{s:18s} {b if not s.startswith('note') else 'no mind':7s} | " + ' '.join(f'{x:+.2f}' for x in D) + ' | worth of a new one ' + ' '.join(f'{x:+.2f}' for x in wo) + f' | wholeness {np.mean(r[1:3]):.3f} {np.mean(r[4:]):.3f}, over deaf {np.mean(r[1:3]) - np.mean(rd[1:3]):+.3f} {np.mean(r[4:]) - np.mean(rd[4:]):+.3f}')
