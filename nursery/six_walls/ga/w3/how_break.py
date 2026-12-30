"""how_break.py (ga, 12-30 09:45): breaking the ruler of the lead's rooms that ask HOW (nursery/night/live/how_rooms.py): 'any habit, any fixed order of trying does the way of this room first at exactly 1/3 of the new covers, the first and the tenth'.   His room in numbers, without pictures ; hands that carry NOTHING from one cover to the next.
   python how_break.py"""
import numpy as np
def live(hand, N=6000, T=64, seed=0, need=(3, 2, 2), eta=None):
    rs = np.random.RandomState(seed); way = np.arange(N) % 3; good, bad, drain = .16 + .1 * rs.rand(N), .01 + .02 * rs.rand(N), .03 + .02 * rs.rand(N); s = np.full(N, .5); shut = np.ones(N, bool); cnt = np.zeros(N, int); nth = np.zeros(N, int); first = np.full(N, -1); q = np.zeros(N, int); F = np.full((N, 80), -1); B = np.full((N, 80), np.nan); won = np.zeros(N, int)
    for t in range(T):
        r = rs.rand(N)
        if hand == 'again': k = np.zeros(N, int)
        elif hand == 'order': k = np.where(q % 7 < 3, 0, np.where(q % 7 < 5, 1, 2))            # again x3, leave x2, other x2, from the beginning at every new cover
        elif hand == 'lot': k = np.where(r < .5, 0, np.where(r < .8, 1, 2))
        elif hand == 'belly': p = 1 / (1 + np.exp(-(s - .8) * 12)); k = np.where(r < p, 1, np.where(r < p + (1 - p) * .85, 0, 2))      # the fuller the readier to rest ; no memory at all
        elif hand == 'win': k = np.where(q % 7 < 3, 0, np.where(q % 7 < 5, 1, 2)); o3 = np.array([0, 3, 5]); k = np.where(won > 0, won - 1, k)            # one place of memory: what opened the last one
        k = np.where(shut, k, 0); fr = shut & (first < 0); first = np.where(fr, k, first); F[np.where(fr)[0], nth[fr]] = k[fr]; B[np.where(fr)[0], nth[fr]] = s[fr]
        hit = k == way; cnt = np.where(shut & hit, cnt + 1, 0); opens = shut & (cnt >= np.array(need)[way]); eats = (k == 0) & (~shut | opens & (way == 0)); won = np.where(opens, k + 1, won)
        s = np.clip(s + np.where(eats, good, np.where(k == 2, -bad, 0)) - drain, .02, 1); shut = shut & ~opens | eats; nth += eats; first = np.where(eats, -1, first); cnt = np.where(eats, 0, cnt); q = np.where(eats, 0, q + 1)
    return way, F, B, nth
print('share of new covers at which the FIRST thing done is the way of the room (should be .333 for all but the last)'); print(f"{'hand':8s} | counted over covers | over rooms, each once | among those that reach cover 1 2 5 10 15 | the last one carried on, cover 5 10 15 | covers by way | belly at a new cover by way")
for h in ('again', 'order', 'lot', 'belly', 'win'):
    w, F, B, n = live(h); m = np.where(F >= 0, F == w[:, None], np.nan).astype(float); by = np.nanmean(m, 1); L = m.copy()
    for k in range(1, 80): L[:, k] = np.where(np.isnan(L[:, k]), L[:, k - 1], L[:, k])
    print(f"{h:8s} | {np.nanmean(m):.3f} | {by.mean():.3f} | {' '.join('%.3f' % np.nanmean(m[:, k]) if (F[:, k] >= 0).any() else '  -  ' for k in (0, 1, 4, 9, 14))} | {' '.join('%.3f' % L[:, k].mean() for k in (4, 9, 14))} | {' '.join('%.1f' % n[w == q].mean() for q in range(3))} | {' '.join('%.2f' % np.nanmean(B[w == q]) for q in range(3))}")
