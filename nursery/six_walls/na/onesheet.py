# seat na, 12-30, second wall (asked by 말): sixteen copies of one brain, each made to listen to one sheet of the joined memory only.  Is there a sheet that solves the pair at all?
# python onesheet.py N SHEET BRAIN..
import sys, os, time; ARG = sys.argv[1:]; sys.path[:0] = ['fast9', '.', 'gates', 'body']; sys.argv = ['x', '-']
sys.path.insert(0, "../na_check"); import torch, infant2 as I, roomLot as RL
if os.environ.get("CPU"): import cpuany as Y
else: import anyroom as Y
torch.set_num_threads(6); N, SHEET, FILES = int(ARG[0]), int(ARG[1]), ARG[2:]; J, OP, T = Y.J, 1901858568, 64; f = lambda x: ' '.join('%.2f' % float(v) for v in x)
@torch.no_grad()
def curve(p, rule, told, M):
    keep = []
    class Q(type('q', (RL.Lot,), dict(only=rule, told=told))):
        def start(s): super().start(); keep.append(s)
    I.WORLDS['~'] = Q; Y.lives(p, [('~', N)], OP, SHEET, True, floors=(.2,)); return torch.stack(keep[0].right).float().view(T, M, N).mean(2)[32:].mean(0)
for F_ in FILES:
    p = J.load([F_] * 17); e = p['bank.ear'][0].sigmoid(); print(time.strftime('%H:%M:%S'), F_.split('/')[-1][:34], '| column 0: as it is; then only sheet 1..16'); [print('   ear', nm, '    ', f(e[j])) for j, nm in enumerate(('look ', 'place', 'lamp ', 'sound', 'past '))]
    for g in range(16): p['bank.trust'][g + 1, 1 + g] += 60.
    for r in RL.PAIRS + RL.ONES:
        a = curve(p, r, False, 17); b = curve(p, r, True, 17); print('  ', RL.NAME(r), '| nobody tells', '%.2f |' % a[0], f(a[1:]), '| best sheet %.2f |' % a[1:].max(), 'told', '%.2f |' % b[0], f(b[1:]), '| best %.2f' % b[1:].max(), flush=True)
print(time.strftime('%H:%M:%S'))
