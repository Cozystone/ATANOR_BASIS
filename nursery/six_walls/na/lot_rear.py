# seat na, 12-30, second wall, first road: copies of the youngest live many visits in the room of lots (roomLot.py: which clues count is drawn anew in every room).  Same brain, same learning (its own wholeness), nothing told.
# python lot_rear.py TAG MINUTES LIVES LR DICE OLDSHARE FILE..        OLDSHARE: part of the lives spent in the rooms of childhood
import sys, os, time; ARG = sys.argv[1:]; sys.path[:0] = ['fast9', '.', 'gates', 'body']; sys.argv = ['x', '-']
import torch, anyroom as Y, infant2 as I, roomLot as RL
torch.cuda.set_per_process_memory_fraction(3 / (torch.cuda.get_device_properties(0).total_memory / 2 ** 30)); E, J, DEV = Y.E, Y.J, Y.DEV
TAG, MIN, B, LR, DICE, OLD, FILES = ARG[0], float(ARG[1]), int(ARG[2]), float(ARG[3]), int(ARG[4]), float(ARG[5]), ARG[6:]; OP, M, CHILD = 1901858568, len(FILES), 'yIL892ADGHKNPRJm'; OUT = os.environ.get('OUTD', '../na_check'); EVERY = int(os.environ.get('EVERY', 20))
th = E.load(FILES); opt = E.Adam(th); opts = torch.full((M,), OP, dtype=torch.int32, device=DEV); torch.manual_seed(DICE); g = torch.Generator(device=DEV).manual_seed(DICE); t0 = time.time()
@torch.no_grad()
def share(rule=None, hid=True, n=400, told=False, sheet=731555):
    keep = []; base = type('q', (RL.Lot,), dict(only=rule, told=told)) if rule else RL.Lot
    class Q(base):
        def start(s): super().start(); keep.append(s)
    I.WORLDS['~'] = Q; Y.lives(E.named(th), [('~', n)], OP, sheet, hid, floors=(.2,)); r = torch.stack(keep[0].right).float().view(64, M, n).mean(2); return r[8:16].mean(0), r[32:].mean(0)
f = lambda x: ' '.join('%.2f' % float(v) for v in x)
def look(u):
    a, b = share(None, False), share(None, True); print(time.strftime('%H:%M:%S'), TAG, u, f'visits {u * B / 1e6:.2f}M | lots as lived: second eighth {f(a[0])} last half {f(a[1])} | NEVER LIVED PAIRS: second eighth {f(b[0])} last half {f(b[1])} | broken', opt.bad.int().tolist(), flush=True)
def by_pair():
    for r in RL.PAIRS + RL.ONES: print('   ', RL.NAME(r), 'never lived' if r in RL.HELD else 'lived      ', '| nobody tells', f(share(r)[1]), '| told', f(share(r, told=True)[1]), flush=True)
@torch.no_grad()
def child(): x = Y.lives(E.named(th), [(k, 150) for k in CHILD], OP, 515002, True, floors=(.2,)); q = torch.stack([x[k][0] for k in CHILD]); return q
print(time.strftime('%F %H:%M:%S'), 'START', ARG, flush=True); c0 = child(); print('childhood', f(c0.mean(0)), flush=True); look(0); u = 0
while time.time() - t0 < MIN * 60:
    u += 1; old = int(B * OLD); pl = [('Ⓐ', B - old)] + ([(k, old // 16) for k in CHILD] if old else [])
    with torch.no_grad(): _, Z = Y.lives(E.named(th), pl, OP, DICE * 100000 + u, act=True, floors=(0., .2), rec=True)
    E.learn(th, opt, Z, g, opts=opts, gam=.95, lr=LR); del Z
    if u % EVERY == 0: look(u)
look(u); by_pair(); c = child(); print('childhood', f(c.mean(0)), 'was', f(c0.mean(0)), '| worst room', f((c - c0).amin(0)), '|', f'{u / (time.time() - t0) * 60:.1f} updates a minute, GPU GB {torch.cuda.max_memory_allocated() / 2 ** 30:.2f}', flush=True)
for m in range(M): torch.save({k: v[m].clone().cpu() for k, v in E.named(th).items()}, f'{OUT}/{TAG}_{m}.pt')
print(time.strftime('%H:%M:%S'), 'END', TAG, flush=True)
