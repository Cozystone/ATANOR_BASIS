"""best_mind.py LIVES    (seat 기억, 12-30 10:28)   numpy, no brain, open stairs only.   HOW MUCH IS THERE TO BE LEARNT in a staircase, beyond counting?
The rooms are share_error.py's (the law of three_clues.Stairs: five numbers drawn anew in every life).  A mind that knows the LAW and only looks for the numbers strikes out, at every touch, what would have turned out otherwise, and takes what most of the rest call good.
   knows the kind     which three clues, and how they hang together: only the five numbers are looked for (108 at most)
   knows the family   that it is a staircase of some three clues, not which: 19 ways of three times the numbers.  (The thirteen closed ones are here only as thoughts of that mind ; no closed room is dealt, lived or counted.)      This is what one could have who has lived in some stairs and comes into another for the first time.
Beside them, from threes.py: her ten voices counting, her ten and eleven that hear three, the right three told."""
import sys, numpy as np; MINE = int(sys.argv[1]) if len(sys.argv) > 1 else 300; sys.argv = ['x', '1']; exec(open('WORK/nursery/night/calm/share_error.py', encoding='utf-8').read().split("if __name__")[0]); N = MINE
import itertools
def laws(threes):      # every rule of these kinds: a b c (which clue), a0 b0 c0 sb sc
    out = []
    for a, b, c in threes: out += [(a, b, c, a0, b0, c0, sb, sc) for a0 in range(3) for b0 in range(2 if b == 3 else 3) for c0 in range(2 if c == 3 else 3) for sb in (1, 2) for sc in (1, 2)]
    return np.array(out)
def says(cu, R):      # cu: n 3 6 ; R: rules -> n rules: the place each rule calls good
    n = len(cu); Q = len(R); a, b, c, a0, b0, c0, sb, sc = R.T; A = cu[:, :, a].transpose(0, 2, 1)      # n rules 3 (first clue of each place)
    at = lambda g: (A == g[..., None]).argmax(2); of = lambda x, j: cu[np.arange(n)[:, None], j, np.broadcast_to(x, (n, Q))]; g0 = np.broadcast_to(a0, (n, Q)); g = (g0 + (of(c, at(g0)) == c0) * sc) % 3; g = (g + (of(b, at(g)) == b0) * sb) % 3; return at(g)
def go(X, OK, R, g, temp=0.):
    n = len(X); alive = np.ones((n, len(R)), bool); hit = np.zeros((n, T)); left = np.zeros((n, T)); r = np.arange(n)
    for t in range(T):
        w = says(X[:, t], R); V = np.stack([(alive * (w == j)).sum(1) for j in range(3)], 1).astype(float); pick = (V + 1e-6 * g.random(V.shape)).argmax(1); hit[:, t] = OK[r, t, pick]; alive &= (w == pick[:, None]) == OK[r, t, pick][:, None]; left[:, t] = alive.sum(1)
    return hit, left
W3 = [z for z in itertools.combinations(range(6), 3) if z[0] < 3]; ALL = laws(W3)
print('lives', N, '| rules in the family', len(ALL), 'of', len(W3), 'kinds'); a_, b_ = [], []
for k, three in NAMES.items():
    X, OK = rooms(three, N, np.random.default_rng(5)); me = laws([tuple(IX[x] for x in three)]); h1, l1 = go(X, OK, me, np.random.default_rng(1)); h2, l2 = go(X, OK, ALL, np.random.default_rng(1)); a_.append(h1[:, 32:].mean()); b_.append(h2[:, 32:].mean()); q = lambda h: ' '.join('%.2f' % h[:, i:j].mean() for i, j in ((0, 8), (8, 16), (16, 32), (32, 64)))
    print(f'{k} {three} | knows the kind: looks 1-8 9-16 17-32 33-64: {q(h1)} | knows the family: {q(h2)} | rules still open after 16, 32, 64 looks {l2[:, 15].mean():.0f} {l2[:, 31].mean():.0f} {l2[:, 63].mean():.0f}', flush=True)
print('mean of six, looks 33-64: knows the kind %.3f, knows the family %.3f' % (np.mean(a_), np.mean(b_)))
