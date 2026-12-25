"""checker: chance errors measured the plain way, by reading the same infant many times on different sheets and looking at the spread; then scaled to the published numbers of lives.  No formula.
   python v_se.py REPEATS N BIRTH"""
import sys as _s
argv = _s.argv; _s.argv = [argv[0], argv[1], argv[2]]
from read import *
REP, N, WHO = int(argv[1]), int(argv[2]), [int(x) for x in argv[3].split(',')]
def alone(c, k, n, seed): e = live([c], rooms([{k: n}]), seed, HID | GREEDY, floor=0.)[6][0]; b = live([c], rooms([{k: n}]), seed, HID | GREEDY | ANSWER, floor=0.)[6][0]; return float(e[:, 0].sum() / b[:, 1].sum())
LIVES = {'1 A': 8000, '1 G': 16000, '2 A': 8000, '4 Ks': 8000, '4 K2': 8000, '4 R4': 8000, '4 D3': 8000, '4 F': 8000, '4 Pn': 8000, '4 H2': 16000, '4 N1': 16000, '4 L6': 8000, '4 L8': 8000}
for b in WHO:
    c = infant(b); Z = {k: [] for k in LIVES}; p = Pl.load([os.path.join(E.NUR, 'out', 'snap', f'tp_ADGHKNPR_{b}_u600.pt')])
    for r in range(REP):
        s = 700000 + 997 * r; k = room_K(c, N, s); d = room_D(c, N, s + 1); Z['4 Ks'].append(k['Ks'][0]); Z['4 K2'].append(k['K2'][0]); Z['4 R4'].append(room_R(c, N, s + 2)['R4'][0]); Z['4 D3'].append(d['D3'][0]); Z['4 F'].append(d['F'][0]); Z['4 Pn'].append(room_P(c, N, s + 3)['Pn'][0]); Z['4 H2'].append(room_H(c, N, s + 4)['H2'][0]); Z['4 N1'].append(S.room_N([c], N, s + 5)[0]); Z['1 A'].append(right(c, 'A', N, s + 6)[0]); Z['1 G'].append(right(c, 'G', N, s + 7)[0]); Z['2 A'].append(alone(c, 'A', N, s + 8))
        Z['4 L6'].append(float(LD.led(p, GIFTS[b], N, s + 9, 6, [(1, 3), (1, 4), (2, 4)]).mean())); Z['4 L8'].append(float(LD.led(p, GIFTS[b], N, s + 10, 8, [(2, 4), (3, 5), (2, 5)]).mean()))
    print(b, f'{REP} readings of {N} lives each; spread scaled to the published lives (itself uncertain by {100 / math.sqrt(2 * (REP - 1)):.0f} %):', ' | '.join(f'{k} {float(torch.tensor(v).mean()):.3f} se {float(torch.tensor(v).std()) * math.sqrt(N / LIVES[k]):.4f}' for k, v in Z.items()), flush=True)
