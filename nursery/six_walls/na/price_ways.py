"""Can line three be passed without knowing how a glass opens? (12-30 10:00, seat na)  Hands with her senses in the open houses n1 p3 q8 and in the closed near group (not named).   habit: every life has a habit of its own, kept for ever | sleepy: insists or keeps away by lot at every glass | fed: knows only whether insisting has fed it here lately: then it insists, else it keeps away first (what fed, not how)"""
import sys, numpy as np; sys.argv = ['x', '400']; import price_blind as P; GL, LONG, BUSY = P.GL, P.LONG, P.BUSY; N = P.N
def one(laws, how, g):
    own = g.integers(3); out = np.zeros(GL); fed = .5
    for j in range(GL):
        first = {'habit': ['in', 'in', 'out'][own], 'sleepy': ['in', 'out'][g.integers(2)], 'fed': 'in' if fed >= .5 else 'out'}[how]; L = laws[j]; stage = did = run = peace = busy = t = 0; w = 8 if how != 'habit' else [8, 8, 12][own]; kind, left = first, 5 if first == 'in' else w; feel = False; by = None; used = first
        while t < LONG:
            say = push = kind == 'in' or feel; say = kind == 'in' and not feel; t += 1; busy = max(busy - 1, 0); a, c = L[stage]; last = L[1][0] < 0 or stage == 1; come = say and any(x[0] == 0 for x in L) and busy == 0
            if come: busy = BUSY
            if come and a == 0:
                did += 1
                if did >= c:
                    if last: by = 'in'; break
                    stage, did, run, peace = 1, 0, 0, 0; a, c = L[1]; last = True
            if push: run += 1; peace = 0
            else: run = 0; peace += 1
            if a == 1 and push and run >= c or a == 2 and peace >= c:
                if last: by = 'in' if a == 1 else 'out'; t += 0 if a == 1 else max(0, left - 1); break
                stage, did, run, peace = 1, 0, 0, 0
            if feel: feel = False; kind, left = 'in', 5; continue
            left -= 1
            if left <= 0:
                if kind == 'out': feel, left = True, 0
                elif how == 'habit' and own == 0: left = 5      # this one always insists
                else: kind, left = 'out', w; w = 12 if w == 8 else 8
        out[j] = min(t, LONG)
        if how == 'fed': fed = .5 * fed + .5 * float(by == 'in') if used == 'in' or by == 'in' else fed
    return out
def many(H, how, mixed, seed=3): g = np.random.default_rng(seed); return np.stack([one([P.law(H[g.integers(len(H))] if mixed else H[i % len(H)]) for _ in range(GL)], how, g) for i in range(N)])
near = [x.split('/')[0] for x in open('homes_closed.txt', encoding='utf-8').read().split()[0].split(',')]
for nm, H in (('n1 p3 q8', ['n1', 'p3', 'q8']), ('n1 q8 (nothing is fed by a push alone)', ['n1', 'q8']), ('the closed near group', near)):
    print(nm, '|', ' | '.join(f'{h}: first hour {many(H, h, False).mean():.1f}, use of the house {many(H, h, True)[:, 6:].mean() - many(H, h, False)[:, 6:].mean():+.1f}' for h in ('habit', 'sleepy', 'fed')), '| memory (how it opened): %.1f, %+.1f' % (P.many(H, 'memory', False).mean(), P.many(H, 'memory', True)[:, 6:].mean() - P.many(H, 'memory', False)[:, 6:].mean()))
