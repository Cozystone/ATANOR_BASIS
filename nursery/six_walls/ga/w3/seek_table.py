"""seek_table.py (ga, 12-30 09:32, the lead's question: is there already, in the body as it is, a leaning toward what it does not know yet?)   Read off maker/hand/join_body_g5_41.npz (true pictures and arms ; three new things at every table of 64 looks).  Nothing run anew.
   At looks with no call, when the last touch of the thing it takes for food FED it: K that thing, B things touched at this table that gave nothing or hurt, U things never touched at this table.  Per thing of each kind in view: the chance that it is reached for ; rests.   By how full.
   If it leans to the unknown: U above B, and more so when full."""
import sys, numpy as np; sys.stdout.reconfigure(encoding='utf-8'); d = dict(np.load('WORK/maker/hand/join_body_g5_41.npz')); way, ways, n = d['way'], [str(x) for x in d['ways']], int(d['n']); T, N = d['ask'].shape
act, hit, got, st = d['act'], d['hit'], d['got'], d['store']; before = np.concatenate([np.full((1, N), .5), st[:-1]]); near = np.where(np.arange(3)[None, None] < d['nb'][:, :, None], d['near'], -2); quiet = ~d['now']
BR = [k for k in ways if 'whole' in k or k in ('no ear, any', 'trust set by us, never right')]; G = {'the brain (six ways, four births)': BR, 'the hand by lot': [k for k in ways if 'NO BRAIN' in k], 'the one line': [k for k in ways if 'ONE LINE' in k]}
for g, ks in G.items():
    C = np.zeros((3, 4, 9))      # what is known: 0 fed at the last touch of K, others both untouched ; 1 one touched one not ; 2 nothing has fed yet at this table ; fulness
    for i in np.where(np.isin(way, [ways.index(k) for k in ks]))[0]:
        val = {}
        for t in range(T):
            if t % 64 == 0: val = {}; K = -1
            v = near[t, i]; ok = [q for q in range(3) if q in v]
            if quiet[t, i] and len(ok) == 3 and t % 64 > 0:
                U = [q for q in ok if q not in val]; B = [q for q in ok if q in val and val[q] <= 0]; k_ = [q for q in ok if q in val and val[q] > 0]; f = np.digitize(before[t, i], [.35, .7, .9]); x = v[act[t, i]] if act[t, i] < 3 else -1; m = 2 if not k_ else (0 if len(U) == 2 else 1 if len(U) == 1 and len(B) == 1 else -1)
                if m >= 0 and len(U): C[m, f] += [1, x in k_, x in U, x in B, x == -1, len(U), len(B), len(k_), 0]
            h = hit[t, i]
            if h >= 0: val[h] = float(got[t, i])
    print(g)
    for m, nm in enumerate(('knows one that feeds, the other two never touched here', 'knows one that feeds and one that does not, the third never touched', 'nothing has fed it here yet, something never touched')):
        for f, nf in enumerate(('0-.35', '.35-.7', '.7-.9', '.9-1')):
            c = C[m, f]
            if c[0] >= 30: print(f"   {nm:70s} full {nf:7s} {int(c[0]):5d} looks | to the one that feeds {c[1] / c[0]:.2f} | to an unknown {c[2] / c[0]:.3f} (each {c[2] / max(c[5], 1):.3f}) | to a known bad {c[3] / c[0]:.3f} (each {c[3] / max(c[6], 1):.3f}) | rests {c[4] / c[0]:.2f}")
