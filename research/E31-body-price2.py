"""The second arm world (a touched thing changes place with another): is an eye needed? Rulers only. sees: finds food by touch once, then goes to wherever food lies. clever: the best without an eye: after food another place by lot (.5), after harm the same place again (.5: the harmful thing changed places with food half the time). blind: knows the three places by feel and what it just gained, never where food went; after food it tries another place by lot, after harm likewise."""
import numpy as np, time, sys; from world import World
who = sys.argv[1]; n = 512; w = World(n, 5, strong=(1, 1), drain=0, hurt=0, move=True, threads=6); r = np.random.default_rng(1); i = np.arange(n); got = np.zeros((n, 2)); lift = np.zeros(n, int); bad = np.zeros((n, 3), bool); known = np.zeros(n, bool); spot = r.integers(0, 3, n); last = np.full(n, -1); pick = np.full(n, -1); place = np.sort(w.at, 1); clash = 0
for b in range(64):
    if who == 'twitch': a = r.integers(0, 5, n)
    else:
        if who == 'sees': q = np.where(known, w.food, np.where(pick < 0, (r.random((n, 3)) - bad * 9).argmax(1), pick)); pick = q; e = w.at[i, q] - w.goal[:, 0]
        else: e = place[i, spot] - w.goal[:, 0]
        a = np.where(lift > 0, 3, np.where(np.abs(e) > .16, (e > 0).astype(int), 2)); lift = np.maximum(0, lift - 1)
    _, hit = w.step(a); h = hit >= 0; ok = h & (hit == w.food); got[ok, 1] += 1; got[h & ~ok, 0] += 1; lift[h] = 2; known |= ok; bad[i[h & ~ok], hit[h & ~ok]] = True; pick[h] = -1; spot = np.where(ok | (h & (who == 'blind')), (spot + r.integers(1, 3, n)) % 3, spot); P = np.sort(w.at, 1); clash = max(clash, float((np.diff(P, axis=1) < .4).mean()))
print(f'{who}: food {got[:, 1].mean():.1f} other {got[:, 0].mean():.1f} right {got[:, 1].sum() / got.sum():.2f} | places too near {clash:.2f} | broken {np.isnan(w.z).any()}')
