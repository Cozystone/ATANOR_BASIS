# seat na, 12-30, second wall: the price first.  Can the child bind two clues when somebody has told it which two (every other clue stands still), and what does it do when nobody tells?
# python lot_look.py N SHEET BRAIN..      copies only; reads brains, changes nothing
import sys, os, time; ARG = sys.argv[1:]; sys.path[:0] = ['fast9', '.', 'gates', 'body']; sys.argv = ['x', '-']
import torch, anyroom as Y, infant2 as I, roomLot as RL
if torch.cuda.is_available(): torch.cuda.set_per_process_memory_fraction(3 / (torch.cuda.get_device_properties(0).total_memory / 2 ** 30))
N, SHEET, FILES = int(ARG[0]), int(ARG[1]), ARG[2:]; J, OP, M = Y.J, 1901858568, len(FILES); p = J.load(FILES); T = 64
@torch.no_grad()
def curve(rule, told, reset=False):      # -> M, 8: right in every eighth of a life
    cl = type('q', (RL.Lot,), dict(only=rule, told=told)) if rule else RL.Lot; keep = []
    class Q(cl):
        def start(s): super().start(); keep.append(s)
    I.WORLDS['~'] = Q; Y.lives(p, [('~', N)], OP, SHEET, True, floors=(.2,), reset=reset); w = keep[0]; return torch.stack(w.right).float().view(T, M, N).mean(2).view(8, T // 8, M).mean(1).T
s8 = lambda x: ' '.join('%.2f' % float(v) for v in x)
print(time.strftime('%F %H:%M:%S'), 'lives', N, 'sheet', SHEET, '| right in every eighth of a life of 64 looks; any 1/3', flush=True); nm = [f.replace('\\', '/').split('/')[-1].replace('_yIL892ADGHKNPRJm', '').replace('.pt', '') for f in FILES]; tot = {}
for r in RL.PAIRS + RL.ONES:
    a, b, z = curve(r, False), curve(r, True), curve(r, False, True)
    for m in range(M): print(f"{RL.NAME(r):3s}{'HELD' if r in RL.HELD else '    '} {nm[m]:18s} nobody tells {s8(a[m])} | told {s8(b[m])} | nobody tells, no memory {float(z[m, 4:].mean()):.2f}", flush=True); tot.setdefault((m, r[1] == RL.O), []).append((a[m, 4:].mean().item(), b[m, 4:].mean().item(), z[m, 4:].mean().item()))
for (m, one), v in sorted(tot.items()): v = torch.tensor(v); print('MEAN last half', nm[m], 'single clues' if one else 'nine pairs  ', 'nobody tells %.3f told %.3f no memory %.3f' % tuple(v.mean(0).tolist()), '| pairs over .60: nobody tells %d told %d of %d' % ((v[:, 0] > .6).sum(), (v[:, 1] > .6).sum(), len(v)), flush=True)
print(time.strftime('%H:%M:%S'), 'GPU GB', round(torch.cuda.max_memory_allocated() / 2 ** 30, 2) if torch.cuda.is_available() else 0)
