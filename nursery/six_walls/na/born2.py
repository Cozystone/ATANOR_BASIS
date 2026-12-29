# seat na, 12-30, second wall: newborn sheets beside the grown sixteen, nothing learnt, the gift FOOD on.  Every copy its own recipe  n:few:gain:hard:dice  (how many newborn; how many ears each opens, by lot from the digits; how loud the wires of the look; how hard ears open or shut; dice).  n = 0: the brain as it is
# GBX=(16 + most) python born2.py N SHEET ROOMS RECIPE,RECIPE.. BRAIN[,BRAIN..]     ROOMS: pairs like SP or three like SPN (T looks: env LOOKS), 'child' 'unseen'
import sys, os, time, math; ARG = sys.argv[1:]; sys.path[:0] = ['fast9', '.', 'gates', 'body', '../na_check']; sys.argv = ['x', '-']; GBX = int(os.environ['GBX']); os.environ.setdefault('CPU', '1')
import gift, plain_5 as P0, infant2 as I, types, torch, roomLot as RL; torch.set_num_threads(int(os.environ.get('TH', 6)))
def wide(m):      # the same file with more sheets
    t = open(gift.G / 'plain_5.py', encoding='utf-8').read(); a = 'BANK, GB, CB, PB, LAMB = 268435456, 16, 12, 192, .98'; assert t.count(a) == 1; m.__file__ = P0.__file__; exec(compile(t.replace(a, f'BANK, GB, CB, PB, LAMB = 268435456, {GBX}, 12, {GBX * 12}, {os.environ.get("FADE", ".98")}'), 'wide', 'exec'), m.__dict__)
J = types.ModuleType('plain_wide'); wide(J); import anyroom as Y; Y.J = J
N, SHEET, ROOMS, REC, FILES = int(ARG[0]), int(ARG[1]), ARG[2].split(','), ARG[3].split(','), ARG[4].split(','); ON, LOOKS = gift.OP, int(os.environ.get('LOOKS', 64)); f = lambda x: ' '.join('%.2f' % float(v) for v in x); CHILD = 'yIL892ADGHKNPRJm'; SHARP = float(os.environ.get('SHARP', .3)); X = GBX - 16; LEAN = float(os.environ.get('LEAN', 0))
def newborn(few, gain, hard, dice, G=X):
    q = torch.Generator().manual_seed(960000 + dice); PB = G * 12; u = lambda *z: (torch.rand(*z, generator=q) * 2 - 1) * 3; ear = torch.zeros(5, G); few = [int(c) for c in few]
    for j in range(G): ear[torch.randperm(5, generator=q)[:few[int(torch.randint(len(few), (1,), generator=q))]], j] = 1.
    return {'look': u(PB, 8) * gain, 'near': torch.zeros(PB, 8), 'place': u(PB, 3), 'lamp': u(PB, 2), 'sound': u(PB, 8), 'past': u(PB, 17) * .6, 'rest': u(PB) * .5, 'ear': (ear * 4 - 2) * hard, 'pace': torch.stack([u(G) * .5 - .5, u(G) * .8 + .5])}
def child_of(file, recs):
    p = P0.load([file] * len(recs)); M = len(recs); n = [int(r.split(':')[0]) for r in recs]; b = [newborn(*(lambda z: (z[1], float(z[2]), float(z[3]), int(z[4])))(r.split(':')) if k else ('2', 1., 1., 1)) for r, k in zip(recs, n)]; ln = p['bank.trust'][:, 1:].mean(1, keepdim=True)
    for k in ('look', 'near', 'place', 'lamp', 'sound', 'past', 'rest'): p['bank.' + k] = torch.cat([p['bank.' + k], torch.stack([x[k] for x in b])], 1)
    for k in ('ear', 'pace'): p['bank.' + k] = torch.cat([p['bank.' + k], torch.stack([x[k] for x in b])], 2)
    p['bank.trust'] = torch.cat([p['bank.trust'], torch.where(torch.arange(X)[None] < torch.tensor(n)[:, None], ln + LEAN, torch.tensor(-1e9))], 1); p['bank.trust'][:, 0] = math.log(SHARP); p['bank.mear'] = torch.zeros(M, GBX); p['bank.mind'] = torch.zeros(M, GBX * 12, 176); return p
@torch.no_grad()
def right(p, M, rm):
    c = ['SCPLNB'.index(x) for x in rm]; keep = []; base = type('q', (RL.Lot,), dict(only=(c[0], c[1] if len(c) > 1 else RL.O))) if len(c) < 3 else type('q', (RL.Lot3,), dict(three=tuple(c)))
    class Q(base):
        def start(s): super().start(); keep.append(s)
    I.WORLDS['~'] = Q; Y.lives(p, [('~', N)], ON, SHEET, True, floors=(.2,), T=LOOKS); return torch.stack(keep[0].right).float().view(LOOKS, M, N).mean(2)[LOOKS // 2:].mean(0)
if __name__ == '__main__':
    print(time.strftime('%H:%M:%S'), 'lives', N, 'sheets', GBX, '| recipes', REC, flush=True); UN = [k for k in I.WORLDS if k not in CHILD + '~' and ord(k) < 0x2000]
    for file in FILES:
        M = len(REC); p = child_of(file, REC); print(file.split('/')[-1].replace('_yIL892ADGHKNPRJm', ''), flush=True); A = []
        for rm in ROOMS:
            if rm in ('child', 'unseen'):
                ks = CHILD if rm == 'child' else UN; r = []
                for k in ks:
                    with torch.no_grad(): r.append(Y.lives(p, [(k, max(N // 2, 40))], ON, 515002, True, floors=(.2,))[k][0])
                print('  ', rm.ljust(7), f(torch.stack(r).mean(0)), time.strftime('%H:%M:%S'), flush=True); continue
            r = right(p, M, rm); A.append(r); print('  ', rm.ljust(4), f(r), flush=True)
        if len(A) > 1: print('   MEAN   ', f(torch.stack(A).mean(0)), time.strftime('%H:%M:%S'), flush=True)
