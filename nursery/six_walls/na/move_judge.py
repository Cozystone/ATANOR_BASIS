"""The verdict of the moving test, by move_line.txt (seat na, 12-30 10:00, written before anybody has lived in many houses ; the line's two names: na, ga).
   python -X utf8 move_judge.py NAME          reads closed_NAME{birth}_{0,1,2}.pt (near, mid, far) ; in every file the brains stand in this order: birth, one house, four houses, many houses[, childhood only]
   python -X utf8 move_judge.py try           the judge judged: hands without a brain in the place of the arms, what must come out is known beforehand
   10:24 (before anybody has lived): line 3 counts a SHARE: (cost where the law is dealt anew less cost where it is kept) / (cost where it is dealt anew less 5, the cost of a hand that knows the law).  Until then it was 1.5 looks and 1.5 over the birth: the one hand that does remember (ga's 'last') wins only 1.7 looks in the closed houses, being quick already, while two births have +1.5 +2.0 out of 46 ; so a quick mind that remembers could not have passed.   One sharpening of the words of the line: 'wholeness not lower than at birth' is asked birth by birth, .01 is let go as noise."""
import sys, os, numpy as np, walk_read as W
ARMS = ['birth', 'one', 'four', 'many', 'child']; BIRTHS = ['4283', '4284', '4285', '4286']; GROUPS = ['near', 'mid', 'far']; KNOWS = 5.
def table(get):      # get(birth, group) -> a Walk (walk_read.py) with the arms as its brains
    FH, WH, OP, US, IN, SH = {}, {}, {}, {}, {}, {}
    for b in BIRTHS:
        for g in range(3):
            w = get(b, g)
            for a in range(len(w.BR)):
                e, v, op = w.first(a); FH[b, a, g] = (e.mean(), v.sum() ** .5 / len(e)); OP[b, a, g] = op.mean(); WH[b, a, g] = np.mean([o['whole'][:, a * w.n: a * w.n + w.N].mean() for o in w.d['out']]); IN[b, a, g] = W.down(w, a, 0), W.down(w, a, 1); u, vu, _ = w.use(a); US[b, a, g] = (u.mean(), vu.sum() ** .5 / len(u), int((u > 0).sum()), len(u)); SH[b, a, g] = u.mean() / max(1., np.nanmean(w.cost(a, 1, 6, 24)[0], 1).mean() - KNOWS)
    return FH, WH, OP, US, IN, SH
def judge(get, say=print):
    FH, WH, OP, US, IN, SH = table(get); n = max(a for _, a, _ in FH) + 1; A = lambda T, b, a: np.mean([np.ravel(T[b, a, g])[0] for g in range(3)]); yes = lambda x: 'YES' if x else 'no'
    say('birth, arm | FIRST HOUR: mean of the groups ; near mid far (+-) | she opens | whole | INSIDE: first two -> 17 to 24, down (kept ; dealt), mean of the groups | USE OF THE HOUSE near (+-), laws above 0 ; mid ; far')
    for b in BIRTHS:
        for a in range(n): say(f"{b} {ARMS[a]:6s} | {A(FH, b, a):5.1f} ; " + ' '.join(f'{FH[b, a, g][0]:.1f}' for g in range(3)) + f' (+-{max(FH[b, a, g][1] for g in range(3)):.1f}) | {A(OP, b, a):.2f} | {A(WH, b, a):.3f} | ' + (lambda q: f'{q[0][0]:.1f} -> {q[0][1]:.1f}, {q[0][2]:+.1f} ; {q[1][2]:+.1f}')(np.mean([IN[b, a, g] for g in range(3)], 0)) + f' | {US[b, a, 0][0]:+.1f} (+-{US[b, a, 0][1]:.1f}), {US[b, a, 0][2]} of {US[b, a, 0][3]}, share {SH[b, a, 0]:+.2f} ; {US[b, a, 1][0]:+.1f} ; {US[b, a, 2][0]:+.1f}')
    one = {b: (A(FH, b, 3) <= A(FH, b, 0) - 10, A(FH, b, 3) <= A(FH, b, 1) - 10, A(WH, b, 3) >= A(WH, b, 0) - .01) for b in BIRTHS}; far = [np.mean([FH[b, 3, g][0] for b in BIRTHS]) <= np.mean([FH[b, 0, g][0] for b in BIRTHS]) for g in range(3)]; L1 = sum(all(x) for x in one.values()) >= 3 and all(far)
    m = [np.mean([A(FH, b, a) for b in BIRTHS]) for a in range(4)]; order, k = m[1] > m[2] > m[3], sum(A(FH, b, 3) < A(FH, b, 2) for b in BIRTHS); L2 = bool(order and k >= 3)
    three = {b: (SH[b, 3, 0] >= .10, US[b, 3, 0][0] >= 3 * US[b, 3, 0][1], US[b, 3, 0][2] >= 3, SH[b, 3, 0] - SH[b, 0, 0] >= .05) for b in BIRTHS}; L3 = sum(all(x) for x in three.values()) >= 3
    say(f"\nLINE 1 easier         {yes(L1)}   births with 10 under birth, 10 under one house, wholeness kept: " + ' '.join(f"{b}:{''.join('+' if x else '-' for x in one[b])}" for b in BIRTHS) + f" ; no group longer than at birth: {''.join('+' if x else '-' for x in far)}")
    say(f"LINE 2 the more, the easier   {yes(L2)}   one {m[1]:.1f} > four {m[2]:.1f} > many {m[3]:.1f} (birth {m[0]:.1f}) ; many under four in {k} births of 4")
    say(f"LINE 3 uses what it lived     {yes(L3)}   births with a share of .10, three times its noise, three houses, .05 over its own birth: " + ' '.join(f"{b}:{''.join('+' if x else '-' for x in three[b])}" for b in BIRTHS))
    say('may be said: ' + ("받을수록 더 잘 받는다 (이 집에서 겪은 것을 쓴다까지. '여는 법을 안다'는 아님)" if L1 and L2 and L3 else '여러 집이 좋은 버릇을 길렀다' if L1 and L2 else '좋은 버릇이 생겼다' if L1 else '아니오') + ('' if L1 or not L3 else ' ; 셋째 줄만 섰다: 이 집에서 겪은 것은 쓰지만 처음이 쉬워지지는 않았다')); return L1, L2, L3
class Fake(W.Walk):      # arms made of numbers: (cost where the law is kept, by glass ; dealt), lives x glasses
    def __init__(s, arms, laws, g):
        s.BR, s.N = [f'a{i}' for i in range(len(arms))], arms[0][0].shape[0]; s.n, s.act, s.acts = 2 * s.N, np.arange(laws), list(range(laws)); G = W.G; c = np.concatenate([x for k, d, _ in arms for x in (k, d)]); T = len(c); full = np.full((T, G), W.LONG); full[:, :c.shape[1]] = c; q = np.arange(T) % s.n; which = np.where((q < s.N)[:, None], (q % laws)[:, None], g.integers(0, laws, (T, G)))
        s.d = dict(brains=s.BR, lives=s.N, act=s.act, out=[dict(stood=full, own=(full < W.LONG).astype(int), which=which, shuts=np.full(T, 30), whole=np.repeat([w for _, _, w in arms], s.n)[None].repeat(4, 0), say=np.zeros(T))])
if __name__ == '__main__' and sys.argv[1] == 'try':
    g = np.random.default_rng(1); N = 192; flat = lambda m, w: (lambda x: (x[:N], x[N:], w))(np.clip(g.normal(m, 18, (2 * N, 24)), 1, 60)); used = lambda m, gain, w: (np.clip(g.normal(m, 8, (N, 24)), 1, 60), np.clip(g.normal(m + gain, 8, (N, 24)), 1, 60), w)
    cases = {'nothing has changed (all arms as at birth): no no no': lambda: [flat(50, .6)] * 5, 'the habit of insisting grows with the houses: YES YES no': lambda: [flat(50, .6), flat(40, .65), flat(32, .7), flat(22, .76), flat(50, .6)], 'every arm insists alike: no no no': lambda: [flat(50, .6), flat(22, .76), flat(22, .76), flat(22, .76), flat(50, .6)], 'sleeps after meals and starves: no': lambda: [flat(50, .6), flat(40, .6), flat(30, .5), flat(10, .47), flat(50, .6)], 'the many-house arm uses the house: YES YES YES': lambda: [flat(50, .6), flat(40, .65), flat(30, .7), used(12, 4, .8), flat(50, .6)]}
    for nm, f in cases.items(): print('== ' + nm); out = []; F = {(b, k): Fake(f(), 4, g) for b in BIRTHS for k in range(3)}; judge(lambda b, k: F[b, k], out.append); print('\n'.join(out[-4:]))
elif __name__ == '__main__': judge(lambda b, k: W.Walk(os.path.join(os.path.dirname(os.path.abspath(__file__)), f'closed_{sys.argv[1]}{b}_{k}.pt')))
