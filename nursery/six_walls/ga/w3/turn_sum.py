"""turn_sum.py (ga, 12-30) : evening by evening, memory emptied: of its touches, how much goes to the thing that hurts now, and to the thing that hurt before the turn (lot .33 each).   python turn_sum.py LOGFILE < S lines
   The evening is read BEFORE that night's lesson: evening d shows what the links hold of days 1 .. d-1."""
import sys; sys.stdout.reconfigure(encoding='utf-8'); L = open(sys.argv[1], encoding='utf-8').read().splitlines(); b0 = [int(x) for x in next(l for l in L if l.startswith('bad in')).split(':')[1].split()]; b1 = next(([int(x) for x in l.split(':')[1].split()] for l in L if l.startswith('from this day')), b0); R = [tuple(map(int, l.split()[1:])) for l in sys.stdin if l.startswith('S ')]
for s, nm in ((1, 'memory emptied'), (0, 'as it is')):
    print(' ', nm)
    for d in sorted({r[3] for r in R if r[4] == s and r[3] > 0}):
        A = [(r[1], [x / 1e5 for x in r[6:9]]) for r in R if r[3] == d and r[4] == s]; sh = lambda b: [a[b[w]] / max(1e-9, sum(a)) for w, a in A]; m = lambda v: sum(v) / len(v); W = {}; [W.setdefault(w, []).append(1 - a[b1[w]] / max(1e-9, sum(a))) for w, a in A]
        print(f'    evening {d}: touches {m([sum(a) for _, a in A]):.2f} | of them on what hurts now {m(sh(b1)):.3f}, on what hurt before the turn {m(sh(b0)):.3f} (lot .33) | worlds with .90 and more on what feeds now {sum(m(v) >= .9 for v in W.values())} of {len(W)}')
