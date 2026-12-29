# seat na, 12-30, second wall: newborn sheets beside the grown ones (as new granule cells keep being born in the dentate gyrus): wires and ears thrown by lot as at birth, nothing learnt; trust by the food foretold decides whether they are heard.
# GBX=32 python newborn.py N SHEET SHARP HOW BRAIN      HOW: list of dice for the 16 newborn sheets, 0 = none (the sixteen silent)
import sys, os, time, math; ARG = sys.argv[1:]; sys.path[:0] = ['fast9', '.', 'gates', 'body']; sys.argv = ['x', '-']; sys.path.insert(0, "../na_check")
import torch, plain_5, infant2 as I, roomLot as RL, anymind as Y; J = Y.J; OP, T = 1901858568, 64; torch.set_num_threads(int(os.environ.get('TH', 5)))
N, SHEET, SHARP, HOW, FILE = int(ARG[0]), int(ARG[1]), float(ARG[2]), [int(x) for x in ARG[3].split(',')], ARG[4]; M = len(HOW); X = J.GB - 16; f = lambda x: ' '.join('%.2f' % float(v) for v in x); ALL_EARS = os.environ.get('ALL_EARS')
def bank_born(s, G):      # engine.bank_born for G sheets
    q = torch.Generator().manual_seed(960000 + int(s)); PB, D, K, W, CB = G * 12, 8, 3, 8, 12; ear = (torch.rand(G, 5, generator=q) < .5).float(); none = ear[:, :4].sum(1) == 0; ear[none, torch.randint(0, 4, (int(none.sum()),), generator=q)] = 1.; u = lambda *z_: (torch.rand(*z_, generator=q) * 2 - 1) * 3
    if os.environ.get('NOPAST'): ear[:, 4] = 0.
    if os.environ.get('FEW'):      # sparse: every newborn sheet opens only a few ears, how many by lot from the list FEW (a granule cell has some four feet)
        few = [int(x) for x in os.environ['FEW'].split(',')]; ear = torch.zeros(G, 5)
        for j in range(G): ear[j, torch.randperm(5, generator=q)[:few[int(torch.randint(len(few), (1,), generator=q))]]] = 1.
    return {'bank.look': u(PB, D), 'bank.near': torch.zeros(PB, D), 'bank.place': u(PB, K), 'bank.lamp': u(PB, 2), 'bank.sound': u(PB, W), 'bank.past': u(PB, 17) * .6, 'bank.rest': u(PB) * .5, 'bank.ear': (ear.T * 4 - 2) * float(os.environ.get('EARS', 1)), 'bank.pace': torch.stack([u(G) * .5 - .5, u(G) * .8 + .5])}
p = plain_5.load([FILE] * M); new = [bank_born(h or 1, X) for h in HOW]; g_ = p['bank.trust'].mean()
for k in ('look', 'near', 'place', 'lamp', 'sound', 'past', 'rest'): p['bank.' + k] = torch.cat([p['bank.' + k], torch.stack([q['bank.' + k] for q in new])], 1)
for k in ('ear', 'pace'): p['bank.' + k] = torch.cat([p['bank.' + k], torch.stack([q['bank.' + k] for q in new])], 2)
PC = os.environ.get('PACE'); 
if PC: p['bank.pace'][:, 0, 16:], p['bank.pace'][:, 1, 16:] = [float(x) for x in PC.split(',')]
lean = p['bank.trust'][:, 1:]; p['bank.trust'] = torch.cat([p['bank.trust'], torch.stack([lean[m].mean().expand(X) if h else torch.full((X,), -1e9) for m, h in enumerate(HOW)]) + float(os.environ.get('LEAN', 0))], 1); p['bank.mear'] = torch.zeros(M, J.GB); p['bank.mind'] = torch.zeros(M, J.PB, 176); p['food'] = torch.tensor([[math.log(SHARP), 0.]] * M)
@torch.no_grad()
def curve(rule):
    keep = []
    class Q(type('q', (RL.Lot,), dict(only=rule))):
        def start(s): super().start(); keep.append(s)
    I.WORLDS['~'] = Q; Y.lives(p, [('~', N)], OP, SHEET, True, floors=(.2,)); return torch.stack(keep[0].right).float().view(T, M, N).mean(2)
print(time.strftime('%H:%M:%S'), FILE.split('/')[-1][:44], '| newborn sheets from dice', HOW, '(0: none) sharp', SHARP, flush=True); A = {}
for r in RL.PAIRS + RL.ONES: c = curve(r); A[r] = c[32:].mean(0); print('  ', RL.NAME(r), 'never lived' if r in RL.HELD else 'lived      ', f(A[r]), flush=True)
print('   MEAN nine pairs', f(torch.stack([A[r] for r in RL.PAIRS]).mean(0)), '| single clues', f(torch.stack([A[r] for r in RL.ONES]).mean(0)), flush=True)
with torch.no_grad(): c = Y.lives(p, [(k, 60) for k in 'yIL892ADGHKNPRJm'], OP, 515002, True, floors=(.2,)); print('   childhood      ', f(torch.stack([v[0] for v in c.values()]).mean(0)), time.strftime('%H:%M:%S'), flush=True)
