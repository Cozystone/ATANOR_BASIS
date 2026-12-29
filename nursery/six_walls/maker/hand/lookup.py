"""A rival for the hand with no learning in it: the same own touches, only looked up.  Reach as you did when you last touched something seen nearest to there, pressed on by a fifth."""
import sys, numpy as np, torch, arms as A, hand as Hd
a = A.Arms(512, 999); films = np.load(Hd.EYE + 'l2_pic.npy', mmap_mode='r'); P, B, who = Hd.looks_at(a, films, 512); pick = np.array([a.r.choice(np.where(w >= 0)[0]) for w in who]); i = np.arange(512); want = who[i, pick]
for d in sys.argv[1:]:
    Z = np.load(Hd.HERE + f'touch_{d}.npz')
    for n in (100, 300, 1000, 3000):
        if n > len(Z['x']): continue
        x, told, arm = Z['x'][:n], Z['told'][:n], Z['arm'][:n]; q = Hd.where(B[i, pick]).numpy(); near = ((q[:, None] - x[None]) ** 2).sum(2).argmin(1); hit, _ = a.stretch(P, arm[near], np.clip(A.REST + 1.2 * (told[near] - A.REST), A.LO - .5, A.HI + .5)); print(f'body {d}: only looking up among its first {n} touches: {(hit == want).mean():.3f}', flush=True)
