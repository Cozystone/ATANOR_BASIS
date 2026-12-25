"""critic: how much is it worth to heed the lamp, step by step?  Hands known, worth follows the thing (place is the same sum).  One room of S looks, lands where the lamp counts (and lands where nothing counts, for the price).  Perfect reckoning inside each belief:
 blind      believes the good thing jumps now and then by itself (chance p a second to each other thing), never looks at lamp or bell: the best a sign-blind being can do
 aware      forgets the land at the doors, but knows a lamp or a bell may count (none / lamp / bell equally likely at every door)
 told       knows that the lamp counts
   python sign_push.py N"""
import sys, numpy as np
N = int(sys.argv[1]); H = [(0, g, 0) for g in range(3)] + [(k, g, s) for k in (1, 2) for g in range(3) for s in (1, 2)]; H = np.array(H)
def run(flip, S, land, being, seed=1):
    r = np.random.default_rng(seed); la, be = r.integers(2, size=N), r.integers(2, size=N); g, s = r.integers(3, size=N), 1 + r.integers(2, size=N); W = np.zeros(N); i = np.arange(N)
    P = np.ones((N, 3)) / 3 if being == 'blind' else np.tile(np.where(H[:, 0] == 0, 1 / 9, 1 / 18) if being == 'aware' else np.where(H[:, 0] == 1, 1 / 6, 0.), (N, 1))
    for t in range(S):
        if t: la = la ^ (r.random(N) < flip); be = be ^ (r.random(N) < flip)
        c = la if land == 1 else be if land == 2 else 0 * la; good = (g + c * s) % 3
        if being == 'blind': Q = P
        else: st = np.where(H[None, :, 0] == 1, la[:, None], np.where(H[None, :, 0] == 2, be[:, None], 0)); th = (H[None, :, 1] + st * H[None, :, 2]) % 3; Q = np.stack([(P * (th == k)).sum(1) for k in range(3)], 1)
        a = (Q + 1e-6 * r.random((N, 3))).argmax(1); ok = a == good; W += ~ok
        if being == 'blind': P = np.where((np.arange(3)[None] == a[:, None]) == ok[:, None], P, 0.); P /= P.sum(1, keepdims=True); m = flip; P = P * (1 - m) + (1 - P) * m / 2
        else: P = P * ((th == a[:, None]) == ok[:, None]); P /= P.sum(1, keepdims=True)
    return W.mean() * 8 / S, W.std() / N ** .5 * 8 / S
for S in (8,):
    for flip in (.15, .3, .5):
        z = {(l, b): run(flip, S, l, b)[0] for l in (0, 1) for b in ('blind', 'aware', 'told')}; print(f'rooms of {S} looks, lamp flips {flip:.2f} a second | lamp lands: blind {z[1, "blind"]:.2f}, aware but forgetful {z[1, "aware"]:.2f}, told {z[1, "told"]:.2f}  -> heeding inside a room pays {z[1, "blind"] - z[1, "aware"]:+.2f}, knowing the land pays {z[1, "aware"] - z[1, "told"]:+.2f} more | lands without a sign: blind {z[0, "blind"]:.2f}, aware {z[0, "aware"]:.2f} | over none, lamp, bell alike: blind {(z[0, "blind"] + 2 * z[1, "blind"]) / 3:.2f}, aware {(z[0, "aware"] + 2 * z[1, "aware"]) / 3:.2f}   (+-{run(flip, S, 1, "aware")[1]:.2f})')
