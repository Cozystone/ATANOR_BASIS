"""seat-life tries to break ga's twins (wall 3): the same S lines, counted another way.   python break_self.py FILE
   his fear: eight twins are asked in the same rooms, so 'like the twin whose memory it was given' could be the same rooms, not the same liking.  Here a mind is only ever compared with another one asked in OTHER rooms (half 0 against half 1)."""
import sys, collections, math, random; sys.stdout.reconfigure(encoding='utf-8')
R = [tuple(map(int, l.split()[1:])) for l in open(sys.argv[1]) if l.startswith((sys.argv[2:3] or ['S'])[0] + ' ')]; J = R[0][0]; N = (len(R[0]) - 6) // 3; X = {}; G = {}
for r in R:
    b, c, d, s, h = r[1:6]; a, u, g = r[6:6 + N], r[6 + N:6 + 2 * N], r[6 + 2 * N:]; X[(b, c, d, s, h)] = [x / y if y else 0 for x, y in zip(a, u)]
    if s == 0 and h == 0: G[(b, c, d)] = [x / max(1, sum(g)) for x in g]
B = sorted({k[0] for k in X}); C = sorted({k[1] for k in X}); L = max(k[2] for k in X); n = len(C)
def cen(get):
    o = {}
    for b in B:
        v = {c: get(b, c) for c in C}; m = [sum(v[c][k] for c in C) / n for k in range(N)]
        for c in C: o[(b, c)] = [v[c][k] - m[k] for k in range(N)]
    return o
def cor(P, Q, only=None):
    ks = [k for k in P if only is None or k[0] == only]; a = sum(x * y for k in ks for x, y in zip(P[k], Q[k])); u = sum(x * x for k in ks for x in P[k]); v = sum(y * y for k in ks for y in Q[k]); return a / math.sqrt(u * v) if u * v else 0
P = {(d, s, h): cen(lambda b, c: X[(b, c, d, s, h)]) for d in range(L + 1) for s in range(3) if (B[0], C[0], d, s, 0) in X for h in (0, 1)}; nxt = lambda V: {(b, c): V[(b, C[(C.index(c) + 1) % n])] for b, c in V}; two = lambda f: (f(0, 1) + f(1, 0)) / 2; av = lambda v: sum(v) / len(v)
def ci(f):
    v = [f(b) for b in B]; m = av(v); s = (sum((x - m) ** 2 for x in v) / max(1, len(v) - 1)) ** .5 / len(v) ** .5; return f'{m:.2f} +- {s:.2f} ({sum(x > 0 for x in v)} of {len(v)} births)'
print(f'J {J} kinds {N} births {len(B)} copies {n} days {L}')
rel = [two(lambda h, g: cor(P[(d, 0, h)], P[(d, 0, g)])) for d in range(L + 1)]; print('  one twin against itself the same morning, other rooms:', ' '.join('%.2f' % x for x in rel))
print('  A  kept to the next morning, always other rooms:', ' '.join('%.2f' % two(lambda h, g: cor(P[(d, 0, h)], P[(d + 1, 0, g)])) for d in range(1, L)), '| by births', ci(lambda b: av([two(lambda h, g: cor(P[(d, 0, h)], P[(d + 1, 0, g)], b)) for d in range(1, L)])))
r = random.Random(5); print('     the same with twins mixed up from one morning to the next:', ' '.join('%.2f' % two(lambda h, g: cor(P[(d, 0, h)], nxt(P[(d + 1, 0, g)]))) for d in range(1, L)), '(eight twins compared with their mean give -.14)')
print('  D  with the next twin\'s toys, against that twin   SAME rooms %.2f | OTHER rooms %.2f, by births %s' % (two(lambda h, g: cor(P[(L, 2, h)], nxt(P[(L, 0, h)]))), two(lambda h, g: cor(P[(L, 2, h)], nxt(P[(L, 0, g)]))), ci(lambda b: two(lambda h, g: cor(P[(L, 2, h)], nxt(P[(L, 0, g)]), b)))))
print('     the ceiling, that twin against itself in other rooms %.2f ; against itself with its own toys, SAME rooms %.2f, OTHER rooms %.2f' % (rel[L], two(lambda h, g: cor(P[(L, 2, h)], P[(L, 0, h)])), two(lambda h, g: cor(P[(L, 2, h)], P[(L, 0, g)]))))
print('  C  toys wiped, against itself, other rooms %.2f' % two(lambda h, g: cor(P[(L, 1, h)], P[(L, 0, g)])))
S = {d: cen(lambda b, c: G[(b, c, d)]) for d in range(1, L + 1)}; print('  B  what it played with the day before, against that morning', ' '.join('%.2f' % av([cor(S[d], P[(d, 0, h)]) for h in (0, 1)]) for d in S), '| the twin next to it', ' '.join('%.2f' % av([cor(nxt(S[d]), P[(d, 0, h)]) for h in (0, 1)]) for d in S))
