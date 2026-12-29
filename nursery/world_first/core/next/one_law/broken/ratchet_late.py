"""The author's short proof (C), one place, one state, asked for an answer that comes LATE ticks after the right stroke.
The stroke that is lived is the one of the tick in which the sound is heard.  With LATE >= 1 it is a fresh draw from the same habit, whatever the answered stroke was : E[lived | answered] = d, so the drift is 0 for every T.
Also : a room where a wrong hard stroke is answered at once by the falling-back note (strict), and one where one wrong limb has a sound of its own (rattle)."""
import numpy as np
r = np.random.default_rng(3); sg = .35; th = .6; g = .1; n = 400000
def visit(d, T, late, room, n):
    """n visits at once ; limb 0 right, limb 1 the wrong one with the sound ; returns the lived strokes"""
    lived = np.zeros((n, 6)); open_ = np.ones(n, bool); due = np.full(n, -1)
    for t in range(T + late):
        a = d + sg * r.normal(size=(n, 6)); h = np.abs(a); k = h.argmax(1); hard = h.max(1) > th
        now = open_ & (due == t); lived[now] = a[now]; open_ &= ~now                                   # the late answer is heard now
        free = open_ & (due < 0)
        if t < T:
            ok = free & hard & (k == 0)
            if late: due[ok] = t + late
            else: lived[ok] = a[ok]; open_ &= ~ok
            free = open_ & (due < 0)
            if room == 'strict': bad = free & hard & (k != 0); lived[bad] = a[bad]; open_ &= ~bad
            if room == 'rattle': bad = free & hard & (k == 1); lived[bad] = a[bad]; open_ &= ~bad
            free = open_ & (due < 0)
            if t == T - 1: lived[free] = a[free]; open_ &= ~free                                     # falls back with its first note
    return lived
print('drift of the habit per visit, times 1000, for the RIGHT limb (habit d, all others 0) and for a WRONG limb (habit d, all others 0) ; T = 3')
print('%5s | %22s | %22s | %22s | %22s' % ('d', 'answer at once', 'answer 1 tick late', 'strict (error sounds)', 'one wrong limb sounds'))
for d in (.1, .2, .4, .6, 1.):
    out = []
    for late, room in ((0, ''), (1, ''), (0, 'strict'), (0, 'rattle')):
        v = []
        for limb in (0, 1):
            h = np.zeros(6); h[limb] = d; x = visit(h, 3, late, room, n)[:, limb]; v.append((1000 * g * (x.mean() - d), 1000 * g * x.std() / n ** .5))
        out.append('%+6.2f / %+6.2f (%.2f)' % (v[0][0], v[1][0], v[0][1]))
    print('%5.2f | %s' % (d, ' | '.join('%22s' % o for o in out)))
def tillheld(T, late, room, runs=200, top=3000):
    V = []; wrong = 0
    for _ in range(runs):
        d = np.zeros(6); w = []; v = 0
        while v < top:
            v += 1; q = np.sqrt((d * d).sum()); m = d * min(1, 1.5 / max(q, 1e-9)); hit = False; due = -1; t = 0
            while True:
                a = m + sg * r.normal(size=6); h = np.abs(a); k = h.argmax(); hard = h[k] > th
                if due == t: break
                if due < 0:
                    if hard and k == 0:
                        hit = True
                        if late == 0: break
                        due = t + late
                    elif room == 'strict' and hard: break
                    elif room == 'rattle' and hard and k == 1: break
                    elif t >= T - 1: break
                t += 1
            d += g * (a - d); w.append(hit)
            if len(w) >= 40 and np.mean(w[-40:]) >= .95: break
        V.append(v)
    V = np.array(V); return np.median(V), (V >= top).mean()
print('visits until the place is passed 95 times of 100 (middle of 200 runs ; share never within 3000 visits)')
for name, late, room in (('answer at once', 0, ''), ('1 tick late', 1, ''), ('strict', 0, 'strict'), ('one wrong limb sounds', 0, 'rattle')): print('  %-24s %6.0f   never %.2f' % ((name,) + tillheld(3, late, room)))
