# seat na, 12-30: grown brains with newborn sheets live a little on in the rooms of CHILDHOOD ONLY (no pair room at all): does the reading settle, is childhood kept, do pairs never lived get better?  Every brain twice: newborn wires free to learn / left as thrown.
#   SHEETS=64 BORN=7 python rear_wide.py TAG MINUTES UPS LIVES LR DICE BRAIN..
import sys, os, time, math; ARG = sys.argv[1:]; sys.path[:0] = ['fast9', '.', 'gates', 'body', '../na_check']; sys.argv = ['x', '-']
import gift; import torch, plain_5 as J, engine as E, anyroom as Y, infant2 as I, roomLot as RL; DEV = I.DEV; torch.cuda.set_per_process_memory_fraction(3.4 / (torch.cuda.get_device_properties(0).total_memory / 2 ** 30))
TAG, MIN, UPS, B, LR, DICE, FILES = ARG[0], float(ARG[1]), int(ARG[2]), int(ARG[3]), float(ARG[4]), int(ARG[5]), ARG[6:]; CHILD = 'yIL892ADGHKNPRJm'; ON = gift.OP; f = lambda x: ' '.join('%.2f' % float(v) for v in x); t0 = time.time(); CUTS = int(os.environ.get('CUTS', 4)); MIX = os.environ.get('MIX', CHILD)
th = torch.cat([E.load(FILES), E.load(FILES)]); M = len(th); a_ = E.OFF['bank.trust'][0]; th[:, a_] = math.log(.3); free = torch.arange(M) < len(FILES); opt = E.Adam(th); opts = torch.full((M,), ON, dtype=torch.int32, device=DEV); g = torch.Generator(device=DEV).manual_seed(DICE); hold = torch.zeros(E.SIZE, dtype=torch.bool, device=DEV)
for k in ('look', 'near', 'place', 'lamp', 'sound', 'past', 'rest', 'look2', 'rest2'): a, b, z = E.OFF['bank.' + k]; c = (b - a) // E.PB; hold[a + 192 * c:b] = True
a, b, z = E.OFF['bank.ear']; hold[a:b] = (torch.arange(E.GB, device=DEV) >= 16).repeat(5); a, b, z = E.OFF['bank.two']; hold[a:b] = True; first = th.clone()
@torch.no_grad()
def right(p, only, n, sheet=731555):
    keep = []; base = type('q', (RL.Lot,), dict(only=only)) if only is None or len(only) < 3 else type('q', (RL.Lot3,), dict(three=only))
    class Q(base):
        def start(s): super().start(); keep.append(s)
    I.WORLDS['~'] = Q; Y.lives(p, [('~', n)], ON, sheet, True, floors=(.2,)); return torch.stack(keep[0].right).float().view(64, M, n).mean(2)[32:].mean(0)
@torch.no_grad()
def look(u):
    p = E.named(th); x = {k: Y.lives(p, [(k, 200 if k in '9I' else 60)], ON, 515002, True, floors=(.2,))[k][0] for k in CHILD}; r = [right(p, q, 60) for q in RL.PAIRS]
    print(time.strftime('%H:%M:%S'), TAG, u, '(wires free:', ' '.join('yes' if v else 'no' for v in free), ') | childhood', f(torch.stack(list(x.values())).mean(0)), '| 9', f(x['9']), '| I', f(x['I']), '| 2', f(x['2']), '| nine pairs', f(torch.stack(r).mean(0)), '| place with thing', f((r[1] + r[4]) / 2), '| shape x colour', f(r[0]), '| three', f(right(p, (0, 2, 4), 100)), '| sharp', f(th[:, a_].exp()), flush=True)
print(time.strftime('%F %H:%M:%S'), 'START', ARG, 'sheets', E.GB, 'rooms', MIX, flush=True); look(0); u = 0
while u < UPS and time.time() - t0 < MIN * 60:
    u += 1
    with torch.no_grad(): torch.manual_seed(DICE * 1000 + u); _, Z = Y.lives(E.named(th), [(k, B // len(MIX)) for k in MIX], ON, DICE * 100000 + u, act=True, floors=(0., .2), rec=True)
    E.learn(th, opt, Z, g, opts=opts, gam=.95, lr=LR, cuts=CUTS); del Z
    th[len(FILES):] = torch.where(hold, first[len(FILES):], th[len(FILES):])
    if u % 10 == 0: look(u)
print(f'{u / (time.time() - t0) * 60:.1f} updates a minute, card GB {torch.cuda.max_memory_allocated() / 2 ** 30:.2f}'); [torch.save({k: v[m].clone().cpu() for k, v in E.named(th).items()}, f'../na_check/{TAG}_{m}.pt') for m in range(M)]; print(time.strftime('%H:%M:%S'), 'END', TAG, flush=True)
