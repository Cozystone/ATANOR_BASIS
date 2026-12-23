"""Second arm world: what does touching pay before one can tell food from the rest? Rulers live with hunger and hurt on, as an infant does (childhood over).  python price3.py DRAIN/GAIN/HURT WHO"""
import numpy as np, sys; from world import World
drain, gain, hurt = map(float, sys.argv[1].split('/')); who = sys.argv[2]; n = 256; w = World(n, 5, strong=(1, 1), drain=drain, gain=gain, hurt=hurt, move=True, threads=2); r = np.random.default_rng(1); i = np.arange(n); got = np.zeros((n, 2)); lift = np.zeros(n, int); known = np.zeros(n, bool); bad = np.zeros((n, 3), bool); pick = np.full(n, -1); up = 0; spot = r.integers(0, 3, n); place = np.sort(w.at, 1)
for b in range(64):
    if who == 'still': a = np.full(n, 4)
    elif who == 'twitch': a = r.integers(0, 5, n)
    else:
        q = np.where(known & (who == 'sees'), w.food, np.where(pick < 0, (r.random((n, 3)) - bad * 9 * (who == 'sees')).argmax(1), pick)); pick = q; e = (place[i, spot] if who == 'clever' else w.at[i, q]) - w.goal[:, 0]; a = np.where(lift > 0, 3, np.where(np.abs(e) > .16, (e > 0).astype(int), 2)); lift = np.maximum(0, lift - 1)
    _, hit = w.step(a); h = hit >= 0; ok = h & (hit == w.food); got[ok, 1] += 1; got[h & ~ok, 0] += 1; lift[h] = 2; known |= ok; bad[i[h & ~ok], hit[h & ~ok]] = True; spot = np.where(ok | (h & (who != 'clever')), (spot + r.integers(1, 3, n)) % 3, spot); pick[h] = -1; up += w.alive.mean() / 64
print(f'{sys.argv[1]:12s} {who:7s} food {got[:, 1].mean():.1f} other {got[:, 0].mean():.1f} | share of life lived {up:.2f} | alive at the end {w.alive.mean():.2f}')
