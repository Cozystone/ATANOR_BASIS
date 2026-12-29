# seat na, 12-30, second wall, second road: as lot_rear.py, but a sheet of the memory is trusted by the food it foretold in this life (foodmind.py).  SHARP: how sharply at the start (learnt from there on)
# python lot_rearf.py TAG MINUTES LIVES LR DICE OLDSHARE SHARP FILE..        env ROOM (the lottery lived in, Ⓐ), GIFT added to the gifts, SAVE
import sys, os, time, math; ARG = sys.argv[1:]; sys.path[:0] = ['fast9', '.', 'gates', 'body']; sys.argv = ['x', '-']; sys.path.insert(0, "../na_check")
import torch, infant2 as I, roomLot as RL, anymind as Y
torch.cuda.set_per_process_memory_fraction(3 / (torch.cuda.get_device_properties(0).total_memory / 2 ** 30)); E, J, DEV = Y.E, Y.J, Y.DEV
TAG, MIN, B, LR, DICE, OLD, SHARP, FILES = ARG[0], float(ARG[1]), int(ARG[2]), float(ARG[3]), int(ARG[4]), float(ARG[5]), float(ARG[6]), ARG[7:]; OP, M, CHILD = 1901858568 | int(os.environ.get('GIFT', 0)), len(FILES), 'yIL892ADGHKNPRJm'; OUT = os.environ.get('OUTD', '../na_check'); EVERY = int(os.environ.get('EVERY', 20)); ROOM = os.environ.get('ROOM', 'Ⓐ'); LOTS = I.WORLDS[ROOM]; UPS = int(os.environ.get('UPS', 10 ** 9)); SH = LOTS.held; PAIRS = RL.PAIRS if ROOM == 'Ⓐ' else RL.ALL
th = E.load(FILES); a_, b_, _ = E.OFF['bank.trust']
if SHARP > 0: th[:, a_] = math.log(SHARP)
if OP & J.MIND and not os.environ.get('KEEPMIND'): E.mind_born(th, [4286 + m for m in range(M)])
opt = E.Adam(th); opts = torch.full((M,), OP, dtype=torch.int32, device=DEV); torch.manual_seed(DICE); g = torch.Generator(device=DEV).manual_seed(DICE); t0 = time.time()
def brain(): p = E.named(th); p['food'] = torch.stack([p['bank.trust'][:, 0], torch.zeros(M, device=DEV)], 1); return p
@torch.no_grad()
def share(rule=None, hid=True, n=400, told=False, sheet=731555):
    keep = []; base = type('q', (RL.Lot,), dict(only=rule, told=told)) if rule else LOTS
    class Q(base):
        def start(s): super().start(); keep.append(s)
    I.WORLDS['~'] = Q; Y.lives(brain(), [('~', n)], OP, sheet, hid, floors=(.2,)); r = torch.stack(keep[0].right).float().view(64, M, n).mean(2); return r[8:16].mean(0), r[32:].mean(0)
f = lambda x: ' '.join('%.2f' % float(v) for v in x)
def look(u):
    a, b = share(None, False), share(None, True); print(time.strftime('%H:%M:%S'), TAG, u, f'visits {u * B / 1e6:.2f}M | lots as lived: second eighth {f(a[0])} last half {f(a[1])} | NEVER LIVED PAIRS: second eighth {f(b[0])} last half {f(b[1])} | sharp', f(th[:, a_].exp()), '| broken', opt.bad.int().tolist(), flush=True)
def by_pair():
    A = []
    for r in PAIRS + RL.ONES: x = share(r)[1]; A.append(x); print('   ', RL.NAME(r), 'never lived' if r in SH else 'lived      ', '| nobody tells', f(x), '| told', f(share(r, told=True)[1]), flush=True)
    A = torch.stack(A); print('    MEAN pairs lived', f(A[[i for i, r in enumerate(PAIRS) if r not in SH]].mean(0)), '| never lived', f(A[[i for i, r in enumerate(PAIRS) if r in SH]].mean(0)), flush=True)
@torch.no_grad()
def child(): x = Y.lives(brain(), [(k, 150) for k in CHILD], OP, 515002, True, floors=(.2,)); return torch.stack([x[k][0] for k in CHILD])
print(time.strftime('%F %H:%M:%S'), 'START', ARG, 'room', ROOM, 'gifts', OP, flush=True); c0 = child(); print('childhood', f(c0.mean(0)), flush=True); look(0); u = 0
while time.time() - t0 < MIN * 60 and u < UPS:
    u += 1; old = int(B * OLD); pl = [(ROOM, B - old)] + ([(k, old // 16) for k in CHILD] if old else []); Y.FT_.clear()
    with torch.no_grad(): _, Z = Y.lives(brain(), pl, OP, DICE * 100000 + u, act=True, floors=(0., .2), rec=True)
    FT = torch.stack(Y.FT_, 1); Y.FT_.clear(); E.learn(th, opt, (*Z, FT), g, opts=opts, gam=.95, lr=LR); del Z, FT
    if u % EVERY == 0: look(u)
look(u); by_pair(); c = child(); print('childhood', f(c.mean(0)), 'was', f(c0.mean(0)), '| worst room', f((c - c0).amin(0)), '|', f'{u / (time.time() - t0) * 60:.1f} updates a minute, GPU GB {torch.cuda.max_memory_allocated() / 2 ** 30:.2f}', flush=True)
for m in range(M): torch.save({**{k: v[m].clone().cpu() for k, v in E.named(th).items()}}, f'{OUT}/{TAG}_{m}.pt')
print(time.strftime('%H:%M:%S'), 'END', TAG, flush=True)
