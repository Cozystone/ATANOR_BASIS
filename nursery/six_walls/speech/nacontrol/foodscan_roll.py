# python foodscan.py N SHEET BRAIN..     copies that listen by food foretold, at several sharpnesses; nothing is learnt
import sys, os, time, math; ARG = sys.argv[1:]; sys.path[:0] = ['fast9', '.', 'gates', 'body']; sys.argv = ['x', '-']; sys.path.insert(0, "../na_check"); sys.path.insert(0, "../mouth/nacontrol")
import torch, infant2 as I, roomLot as RL, anymind as Y
if torch.cuda.is_available(): torch.cuda.set_per_process_memory_fraction(3 / (torch.cuda.get_device_properties(0).total_memory / 2 ** 30))
torch.set_num_threads(6); N, SHEET, FILES = int(ARG[0]), int(ARG[1]), ARG[2:]; J, OP, T = Y.J, 1901858568, 64; X = [float(x) for x in os.environ.get('X', '0,.03,.1,.3,1,3').split(',')]; M = len(X); f = lambda x: ' '.join('%.2f' % float(v) for v in x); FADE = float(os.environ.get('FADE', .98))
@torch.no_grad()
def curve(p, rule, told=False):
    keep = []
    class Q(type('q', (RL.Lot,), dict(only=rule, told=told))):
        def start(s): super().start(); keep.append(s)
    I.WORLDS['~'] = Q; Y.lives(p, [('~', N)], OP, SHEET, True, floors=(.2,)); return torch.stack(keep[0].right).float().view(T, M, N).mean(2)[32:].mean(0)
print(time.strftime('%H:%M:%S'), 'sharpness', X, '(0: the old trust)', 'lives', N, 'fade', FADE, flush=True)
for F_ in FILES:
    p = J.load([F_] * M); p['food'] = torch.tensor([[math.log(max(x, 1e-9)), float(x == 0)] for x in X], device=p['where'].device); p['food.fade'] = FADE; A = {}; print(F_.split('/')[-1][:44], flush=True)
    for r in RL.PAIRS + RL.ONES: A[r] = curve(p, r); print('  ', RL.NAME(r), 'never lived' if r in RL.HELD else 'lived      ', f(A[r]), flush=True)
    print('   MEAN nine pairs', f(torch.stack([A[r] for r in RL.PAIRS]).mean(0)), '| single clues', f(torch.stack([A[r] for r in RL.ONES]).mean(0)), flush=True)
    with torch.no_grad(): c = Y.lives(p, [(k, 60) for k in 'yIL892ADGHKNPRJm'], OP, 515002, True, floors=(.2,)); print('   childhood      ', f(torch.stack([v[0] for v in c.values()]).mean(0)), flush=True)
print(time.strftime('%H:%M:%S'))
