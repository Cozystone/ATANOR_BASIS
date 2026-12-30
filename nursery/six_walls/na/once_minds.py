"""The minds of guided_minds.py under the second ruler (guided_once.py: one right act opens), next to the first.  numpy only  (seat na, 12-30 11:07)"""
import numpy as np, io, contextlib
s = open('guided_minds.py', encoding='utf-8').read(); s = s[:s.index('print(f"{')]; exec(s)
def once(rounds, failed):
    H = {}
    for c, (w, l) in dict(G='RO', H='OR').items(): r = [(w, True, True, False), ('F', False, False, True), (l, True, False, False), ('F', True, False, False)]; H[c] = r * (rounds - 1) + r[:4 if failed else 2]
    return H
print(f"{'':52s} | FIRST ruler (acts done twice): meal, failure : the smaller | SECOND ruler (once): meal, failure : the smaller   (4 rounds)")
for r in RULES:
    o = []
    for f in (two, once): a = [.5 * (lean(q['G'], r) - lean(q['H'], r)) for q in (f(4, z) for z in (False, True))]; o.append(f'{a[0]:+.2f} {a[1]:+.2f} : {min(a):+.2f}')
    print(f'{r:52s} | {o[0]} | {o[1]}')
