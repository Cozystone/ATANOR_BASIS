# urn.py (ga, 12-30) : a mindless child in the same test: an urn.  It plays 40 times a day with a kind drawn by how often it has played before (three kinds, one ball each at birth); in the morning it goes to a kind drawn the same way.   python urn.py | python self4.py
import random, sys; R = random.Random(3)
for b in range(24):
    U = [[1, 1, 1] for _ in range(8)]
    for d in range(7):
        G = []
        for u in U:
            g = [0, 0, 0]
            for _ in range(40 if d else 0): k = R.choices(range(3), u)[0]; u[k] += 1; g[k] += 1
            G.append(g)
        for s in ((0, 1, 2) if d == 6 else (0,)):
            for c in range(8):
                w = U[c] if s == 0 else [1, 1, 1] if s == 1 else U[(c + 1) % 8]
                for h in (0, 1): n = [0, 0, 0]; [n.__setitem__(k, n[k] + 1) for k in R.choices(range(3), w, k=24)]; print('S 0', b, c, d, s, h, *n, 24, 24, 24, *(G[c] if s == 0 and h == 0 else (0, 0, 0)))
