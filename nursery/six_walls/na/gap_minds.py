"""The lead's room with time between the covers (night/live/how_gap.py), lived by hands without a brain.  numpy only, the numbers of his room word for word.  (seat na, 12-30 10:18)
   posture   holds nothing in mind: at every look it does once more what it has just done, unless that has not opened the cover after the looks the way would need: then the next in a fixed order.  After the meal it goes on with the act that opened, through the whole empty time
   keeps     remembers what opened the last cover, and rests in the empty time
   anew      begins every cover with the same order
   FILLED=1  the mend: in the empty time the food lies open and gives a small bite at every touch, then lies elsewhere: everybody has the same thing to do there"""
import sys, numpy as np
def live(mind, filled, n=1500, T=64, G=12, seed=1, pace=.4, bite=1 / 3):
    g = np.random.default_rng(seed); first, food, whole = [[] for _ in range(20)], 0., 0.
    for _ in range(n):
        way = g.integers(3); need = (3, 2, 2)[way]; good, bad, drain = .16 + .1 * g.random(), .01 + .02 * g.random(), (.03 + .02 * g.random()) * pace; b = .5; shut, wait, cnt, nth, start = True, 0, 0, 0, True; last, best, order, at, left = 0, -1, [0, 1, 2], 0, 0
        for t in range(T):
            if shut:
                if start:      # a new cover
                    first_ = {'posture': last, 'keeps': best if best >= 0 else 0, 'anew': 0}[mind]; plan = [first_] + [x for x in order if x != first_]; at = left = 0; first[min(nth, 19)].append(first_ == way); start = False
                a = plan[at]
            elif wait > 0: a = (0 if filled else last) if mind == 'posture' else 0 if filled else 1
            else: a = 0
            opens = False; dv = 0.
            if shut:
                cnt = cnt + 1 if a == way else 0; opens = cnt >= need; left += 1
                if not opens and left >= (3, 2, 2)[a]: at, left = (at + 1) % 3, 0
            eats = a == 0 and ((not shut and wait == 0) or (opens and way == 0)); dv = good if eats else -bad if a == 2 else (good * bite if filled and wait > 0 and a == 0 else 0.)
            food += dv; b = min(1, max(.2, b + dv - drain)); whole += b
            if opens: shut = False; best = way; last = a
            elif shut or wait > 0: last = a
            if eats and way != 0: last = way if not filled else 0      # it has just eaten ; the hand goes on with what opened
            if eats: wait = g.integers(G + 1); nth += 1; shut = False
            elif wait > 0: wait -= 1
            if (eats or not shut and wait == 0 and nth and a is not None) and wait == 0 and (eats or best >= 0 and not opens): shut, start, cnt = True, True, 0
    r = lambda lo, hi: np.mean(sum(first[lo:hi], [])); return r(0, 1), r(4, 12), food / n / T, whole / n / T
for nm, k in (('the empty time as it is (hunger .4)', dict(filled=False)), ('filled: small open bites, a third of a meal, hunger 1.0', dict(filled=True, pace=1.)), ('filled: a fifth of a meal, hunger .8', dict(filled=True, pace=.8, bite=.2)), ('filled: a tenth of a meal, hunger .6', dict(filled=True, pace=.6, bite=.1))):
    print(nm); [print(f"   {m:8s} first right at cover 1 {q[0]:.2f}, covers 5-12 {q[1]:.2f} | food a look {q[2]:.3f} | belly {q[3]:.2f}") for m in ('posture', 'keeps', 'anew') for q in [live(m, **k)]]
