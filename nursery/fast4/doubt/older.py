"""the extra readings on the oldest eight-room infants there are (gate 3b, u2000, gifts 3: hand map and afterimage), to see whether age mends what the practice infants (u600) show"""
import importlib, sys as _s
argv = _s.argv; _s.argv = [argv[0], argv[1], argv[2]]
from read import *
G, H, RR, P4 = (importlib.import_module(m) for m in ('cheat_G2', 'cheat_H', 'cheat_R', 'cheat_P4')); N, SEED = int(argv[1]), int(argv[2])
def old(b, off=0): p = Pl.load([os.path.join(E.NUR, 'out', 'snap', f'g3b_ADGHKNPR_{b}_u2000.pt')]); return (lambda n: Infant(n, p, 3, off)), p
for b in (3101, 3104, 3109, 3112):
    m, p = old(b); say(f'{b} u2000 standard readings', {**room_K(m, N, SEED), **room_R(m, N, SEED), **room_P(m, N, SEED), **room_D(m, N, SEED)}); say('   N', room_N(m, N, SEED)); say('   right after bad luck at a flip', RR.unlucky(m, N, SEED)); say('   both measures', P4.both(m, 2000, SEED)); say('   D without the hand map', room_D(old(b, 1)[0], 2000, SEED))
    c = G.cells(Pl, p, 3, N, SEED); print(f'   order: even {float(c[0].mean()):.3f} | lowest of nine {float(c[[1, 3, 4]].min()):.3f} | 3-5 and 2-5 with 5>6 four times as often {float(c[1, 1:].mean()):.3f}, eight times {float(c[2, 1:].mean()):.3f}', flush=True)
    r, t, q = H.by_word(m, N, SEED); print('   words, lowest of the three scenes:', ' '.join(f'({int(x)},{int(y)}) {v:.2f}' for (x, y), v in zip(q.tolist(), r.amin(0).tolist())), f'| words above .50: {int((r.amin(0) > .5).sum())} of 12', flush=True)
