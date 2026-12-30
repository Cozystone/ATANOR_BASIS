"""Minds that do not know what opened a cover, laid under the lead's six cells (guided.py) and under my two (guided_paid.py: what worked against what failed).  numpy only.  (seat na, 12-30 10:14)
   R rest, O another, F the thing that feeds.  A mind is told each look: the act, lamp on before it, lamp goes out with it, fed ; and then says what it leans to at a new cover (lamp on): weight for R less weight for O, -1 to 1"""
import numpy as np
SIX = {c: (s, o) for c, s, o in (('A', 'RROOF', 1), ('B', 'RROOF', 3), ('C', 'OORRF', 1), ('D', 'OORRF', 3), ('E', 'RROOF', None), ('F', 'OORRF', None))}
def six(rounds):      # looks: (act, lamp on, goes out, fed)
    return {c: [(a, o is not None and t <= o, o == t, a == 'F') for _ in range(rounds) for t, a in enumerate(s)] for c, (s, o) in SIX.items()}
def two(rounds, failed):
    H = {}
    for c, (w, l) in dict(G='RO', H='OR').items(): r = [(w, True, False, False), (w, True, True, False), ('F', False, False, True), (l, True, False, False), (l, True, False, False), ('F', True, False, False)]; H[c] = r * (rounds - 1) + r[:6 if failed else 3]
    return H
def lean(h, rule, fade=.8, lampseen=True):
    s, w = {'R': 0., 'O': 0.}, 1.; T = len(h); last = [x for x in h if x[0] != 'F'][-1][0]; sign = lambda q: {'R': 1., 'O': -1.}.get(q, 0.)
    if rule == 'does the last thing once more': return sign(last)
    if rule == '.. only where the lamp is a known sight': return sign(last) if any(x[1] for x in h) else 0.
    if rule == 'does under the lamp what it did under the lamp': n = [sign(x[0]) for x in h if x[1] and x[0] != 'F']; return float(np.mean(n)) if n else 0.
    if rule == '.. the nearer the heavier':
        q = [(sign(x[0]), fade ** (T - 1 - i)) for i, x in enumerate(h) if x[1] and x[0] != 'F']; return sum(a * b for a, b in q) / sum(b for a, b in q) if q else 0.
    if rule == 'stays with the last thing if just fed (win, stay)': return sign(last) if h[-1][3] else 0.
    if rule in ('turns away from what has just failed', 'win, stay ; lose, turn away (seat life, 10:19)'):      # the last pair of the same act, and whether anything came of it
        won = h[-1][3] or any(x[2] for x in h[-3:]); return (sign(last) if won else -sign(last)) if rule[0] == 'w' else 0. if won else -sign(last)
    if rule == 'keeps what it did just before the last meal':
        i = max(j for j, x in enumerate(h) if x[3]); return sign([x for x in h[:i] if x[0] != 'F'][-1][0])
    if rule == 'keeps what put the lamp out': q = [x[0] for x in h if x[2]]; return sign(q[-1]) if q else 0.
RULES = ['does the last thing once more', '.. only where the lamp is a known sight', 'does under the lamp what it did under the lamp', '.. the nearer the heavier', 'stays with the last thing if just fed (win, stay)', 'turns away from what has just failed', 'win, stay ; lose, turn away (seat life, 10:19)', 'keeps what it did just before the last meal', 'keeps what put the lamp out']
print(f"{'':52s} | KNOWS  LAMP  LAST | what worked, not what failed: mean ; just after the meal, just after the failure    (after 4 covers / rounds)")
for r in RULES:
    v = {c: lean(h, r) for c, h in six(4).items()}; g = lambda x, y: .5 * (np.mean([v[c] for c in x]) - np.mean([v[c] for c in y])); m, f = ((lambda q: .5 * (lean(q['G'], r) - lean(q['H'], r)))(two(4, z)) for z in (False, True)); print(f"{r:52s} | {g('D', 'B') - g('F', 'E'):+.2f}  {g('AD', 'BC'):+.2f}  {g('CD', 'AB'):+.2f} | {.5 * (m + f):+.2f} ; {m:+.2f}, {f:+.2f}")
