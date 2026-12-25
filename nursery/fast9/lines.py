"""Every reading of the stricter gate 3 in one go, for brains of any wiring (12-25 04:30).  The readings are strict.py's, led.py's and hungD.py's; the lines are those of E31, 12-25 03:48 and 03:58, with room A raised to .877 (04:12).
   PYTHONUTF8=1 python fast3/lines.py N SHEET OUT.json FILE:OPTS ..        rights and wiped twins here come from the fast rooms; the record's come from plain_5.py and alone.py
   'alone': nobody holds the belly; right answers over all the beats that would have been asked, so the starved count as wrong"""
import sys, os, json; ARGS = sys.argv[1:]; sys.argv = ['x', ARGS[0], ARGS[1], '0', 'none']
import torch
import strict as S
from strict import *
import led as LD
n, sheet = int(ARGS[0]), int(ARGS[1]); PLAIN = dict(A=0.733, D=0.604, G=.5, K=.6, N=.69, P=.4675, R=0.691); NMARK = 0.675      # the best memoryless habit of each room, belly held and read as a notebook (E31, found by climbing before the judged births were born)
def go(th, k, m, seed, op, fl=0, floor=.2, hu=None): o = live(th, rooms([{k: m}] * len(th)), seed, HID | GREEDY | fl, floor=floor, hunger=hu, opts=torch.full((len(th),), op, dtype=torch.int32, device=DEV))[6].view(-1, 8); return o
def room_D2(th, m, seed, op, h):
    """right, all three places solved, F: right the first time the good look stands at a crossed place although the act leading there was pressed before and the look has paid before"""
    hu = torch.ones(1, len(KINDS), device=DEV); hu[:, KINDS.index('D')] = h; ki = rooms([{'D': m}]); o = torch.full((1,), op, dtype=torch.int32, device=DEV)
    def run(fl): X, a, _, _, _, mk, _, _ = live(th, ki, seed, HID | RECORD | fl, hunger=hu, opts=o, floor=.2)[:8]; return X[0], a[0].long(), (mk[0] & 1) > 0, (mk[0] & 2) > 0, ((mk[0] & 4) > 0) & ((mk[0] & 1) > 0)
    X, a, al, ok, pr = run(GREEDY); Y = run(ANSWER)[0]; at = Y[1:, :, 42:46].argmax(2); at = torch.cat([at, at[-1:]]); e = X[1:, :, 42:46].argmax(2); e = torch.cat([e, e[-1:]]); r = ok & al; g = torch.ones(m, dtype=torch.bool, device=DEV); hit = tot = 0
    for p in range(3):
        c = at[24:63] == p; g &= (r[24:63] & c).sum(0) >= .75 * c.sum(0); t0 = (at[:63] == p).int().argmax(0); early = torch.arange(64, device=DEV)[:, None] < t0[None]; led_ = early & (e == p) & al; crossed = (led_ & (a != p)).any(0); paid = (early & (e == at) & al).any(0); c = crossed & paid & al.gather(0, t0[None])[0]; hit += int((r.gather(0, t0[None])[0] & c).sum()); tot += int(c.sum())
    return f_(ok, pr), float(g.float().mean()), hit / max(1, tot)
if __name__ == '__main__':
    out = []
    for x in ARGS[3:]:
        f, op = x.rsplit(':', 1); S.op = op = int(op); th = load([f]); r = dict(file=os.path.basename(f)[:-3], gifts=op); ex = lambda k: [z[0] if z.dim() > 1 and len(z) == 1 else z for z in lives(th, k, n, sheet)[:5]]
        for k in 'ADGKNPRH':
            m = n * (3 if k == 'G' else 1); s = sheet * 10 + ord(k); fed, flawless = go(th, k, m, s, op, floor=.2 if k != 'H' else 0.), go(th, k, m, s, op, ANSWER)
            if k == 'H': w = max(float(q[:, 0].sum() / q[:, 1].sum()) for q in (go(th, k, m, s, op, fl, 0.) for fl in (SILENT, SWAPPED)))
            else: q = go(th, k, m, s, op, WIPE); w = float(q[:, 0].sum() / q[:, 1].sum().clamp(min=1))
            v = float(fed[:, 0].sum() / fed[:, 1].sum()); free = go(th, k, m, s + 1, op, floor=0.); r[k] = [v, w, v - max(w, PLAIN.get(k, 0)), float(free[:, 3].mean()), float(free[:, 0].sum() / flawless[:, 1].sum())]
            if k == 'N': r['Nmark'] = float(fed[:, 0].sum() / flawless[:, 1].sum()); r['Nasked'] = float(fed[:, 1].sum()) / m
            if k == 'G': r['misled'] = float(fed[:, 4].sum() / fed[:, 5].sum())
        X, a, al, ok, pr = ex('K'); at = lives(th, 'K', n, sheet, ANSWER)[1][0]; q = room_K(X, a, al, ok, pr, at); r['Kstrict'], r['Kworst'], r['K2'] = q[0], room_K.worst, room_K.two
        X, a, al, ok, pr = ex('R'); r4 = room_R4(X, ok, pr, lives(th, 'R', n, sheet, ANSWER)[1][0]); r['R4'], r['R4cells'], r['J'] = min(r4), r4, .5 * (r4[0] + r4[1] - 1 + r4[2] + r4[3] - 1)
        X, a, al, ok, pr = ex('P'); room_P.truth = lives(th, 'P', n, sheet, ANSWER)[1][0]; r['Pnear'] = room_P(X, a, al, ok, pr)[0]
        r['D1'] = room_D2(th, n, sheet + 2, op, 1.); r['D2'] = room_D2(th, n, sheet + 2, op, 2.); h1 = room_H(th, 2 * n, sheet + 3); r['H2'], r['H1'] = min(room_H.fam), min(h1[0]); q = room_N(th, 2 * n, sheet + 4); r['N1'], r['Nasks'] = q[0], q[1]
        p = LD.J.load([f if os.path.isabs(f) else os.path.join(LD._cwd, f)]); r['LED6'] = float(LD.led(p, op, n, sheet + 6, 6, [(1, 3), (1, 4), (2, 4)]).mean()); r['LED8'] = float(LD.led(p, op, n, sheet + 8, 8, [(2, 4), (3, 5), (2, 5)]).mean()); out.append(r)
        line = {'A': r['A'][2] >= .15, 'Nm': r['Nmark'] >= NMARK + .15, 'D': r['D'][2] >= .15, 'G': r['G'][2] >= .15, 'H': r['H'][2] >= .15, 'K': r['K'][2] >= .15, 'N': r['N'][2] >= .15, 'P': r['P'][2] >= .15, 'R': r['R'][2] >= .15, 'Ks': r['Kstrict'] > .5, 'K2': r['K2'] > .65, 'R4': r['R4'] > .65, 'L6': r['LED6'] > .6, 'L8': r['LED8'] > .55, 'D3': r['D1'][1] > .65, 'F': r['D1'][2] > .8, 'H2': r['H2'] > .55, 'N1': r['N1'] >= .84 and r['Nasks'] >= 7, 'Pn': r['Pnear'] > .48}; r['misses'] = [k for k, v in line.items() if not v]
        print(f"{r['file'][-10:]:10s} g{op:<4d}", ' '.join(f"{k} {r[k][0]:.2f}{r[k][2]:+.2f}/{r[k][3]:.2f}/{r[k][4]:.2f}" for k in 'ADGHKNPR'), f"| Ks {r['Kstrict']:+.2f} w {r['Kworst']:+.2f} K2 {r['K2']:.2f} | R4 {r['R4']:.2f} J {r['J']:+.2f} | L6 {r['LED6']:.2f} L8 {r['LED8']:.3f} mis {r['misled']:.2f} | D3 {r['D1'][1]:.2f} F {r['D1'][2]:.2f} (x2 {r['D2'][1]:.2f} {r['D2'][2]:.2f}) | H2 {r['H2']:.2f} | N1 {r['N1']:.2f} {r['Nasks']:.1f} mark {r['Nmark']:.2f} | Pn {r['Pnear']:.2f} | misses {' '.join(r['misses']) or 'none'}", flush=True)
    json.dump(out, open(os.path.join(LD._cwd, ARGS[2]), 'w')); by = {}
    for r in out: by.setdefault(r['gifts'], []).append(r)
    if len(by) > 1 or len(out) > 2:
        print('\nmean of each wiring: held right / alive alone / right alone')
        for g, v in by.items():
            m = lambda f: sum(f(r) for r in v) / len(v); print(f'gifts {g:4d} ({len(v)})', ' '.join(f"{k} {m(lambda r: r[k][0]):.2f}/{m(lambda r: r[k][3]):.2f}/{m(lambda r: r[k][4]):.2f}" for k in 'ADGHKNPR'), f"| Ks {m(lambda r: r['Kstrict']):+.2f} w {m(lambda r: r['Kworst']):+.2f} K2 {m(lambda r: r['K2']):.2f} | R4 {m(lambda r: r['R4']):.2f} J {m(lambda r: r['J']):+.2f} | L6 {m(lambda r: r['LED6']):.2f} L8 {m(lambda r: r['LED8']):.3f} mis {m(lambda r: r['misled']):.2f} | D3 {m(lambda r: r['D1'][1]):.2f} F {m(lambda r: r['D1'][2]):.2f} | H2 {m(lambda r: r['H2']):.2f} | N1 {m(lambda r: r['N1']):.2f} mark {m(lambda r: r['Nmark']):.2f} | Pn {m(lambda r: r['Pnear']):.2f}")
