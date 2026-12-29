"""(12-30 04:42, seat 기억) What a brain that wears na's board of pairs does in the rooms of lots, when it has to take one of the three things (na's way of counting: a full belly that rests is not a mistake), and by the hand (resting counts as wrong).
   GIFTDIR=pair_learn PAIRS=1 SHEETS=16 python forced.py LIVES SHEET FILE[#0,1,..] ..      memory empty at the start of every life of 64 looks; the last 32 looks and looks 8 to 16
Rooms: the three-binding room, the nine pairs (their mean), what the board alone was never given: the first; never a closed room."""
import sys, os; N, SHEET, FILES = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3:]; os.chdir('WORK/nursery'); sys.dont_write_bytecode = True; sys.path[:0] = ['fast9', '.', 'gates', 'body', 'night/live', '../na_check']; sys.argv = ['x', '-']
import gift, math, time, torch, anyroom as Y, roomLot as RL, infant2 as I
E, J, DEV, OP = Y.E, Y.J, Y.DEV, gift.OP; torch.set_grad_enabled(False); torch.cuda.set_per_process_memory_fraction(3 / (torch.cuda.get_device_properties(0).total_memory / 2 ** 30)); t0 = time.time()
sds, names = [], []
for f in FILES:
    p, _, w = f.partition('#'); x = torch.load(p, weights_only=True, map_location='cpu'); x = x if isinstance(x, list) else [x]
    for i in ([int(c) for c in w.split(',')] if w else range(len(x))): sds.append(E.one(E.widened(x[i]))); names.append(f'{os.path.basename(p)}#{i}')
th = torch.stack(sds).to(DEV); th[:, E.OFF['bank.trust'][0]] = math.log(.3); M = len(th); p = E.named(th); LET = ['Ⓣ'] + [RL.KEY[RL.NAME(r)] for r in RL.PAIRS]; take, keep = [], []; beat_ = J.beat
def beat(*a, **k): o = beat_(*a, **k); take.append(o[0][..., :3].argmax(-1)); return o
def read(room): z = [read_(room, m) for m in range(M)]; return tuple(torch.cat(x) for x in zip(*z))      # one brain after another: the card holds about two thousand lives with the board
def read_(room, b):
    W0 = I.WORLDS[room]; I.WORLDS['~~'] = type('q', (W0,), dict(start=lambda s: (W0.start(s), setattr(s, 'b_', []), keep.append(s))[0], step=lambda s, a: (s.b_.append(s.best.clone()), W0.step(s, a))[1])); I.FLOOR['~~'] = 1 / 3; J.beat = beat; take.clear(); keep.clear()
    r = Y.lives(E.named(th[b:b + 1]), [('~~', N)], OP, SHEET, True, floors=(.2,))['~~'][0]; J.beat = beat_; m = (torch.stack(take).view(64, 1, N) == torch.stack(keep[0].b_).view(64, 1, N)).float().mean(2); return r.cpu(), m[32:].mean(0).cpu(), m[8:16].mean(0).cpu()
got = {k: read(k) for k in LET}; pairs = [torch.stack([got[k][i] for k in LET[1:]]).mean(0) for i in range(3)]; q = lambda x, m: '%.3f' % float(x[m])
print(time.strftime('%H:%M'), 'lives', N, 'sheet', SHEET, 'gift', os.environ.get('GIFTDIR'), 'patches', J.VP, '| %.0f s' % (time.time() - t0))
for m in range(M): print(f'{names[m]:22s} three together: had to take one, last half {q(got["Ⓣ"][1], m)}, looks 8-16 {q(got["Ⓣ"][2], m)}, by the hand {q(got["Ⓣ"][0], m)} | nine pairs: {q(pairs[1], m)} {q(pairs[2], m)} {q(pairs[0], m)}')
