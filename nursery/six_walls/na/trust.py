# seat na, 12-30, second wall: is it that the youngest does not listen to the sheet that foresaw best?  One number of the brain (how sharply sheets are trusted by how well each foresaw) is turned up on copies; nothing is learnt.
# python trust.py N SHEET BRAIN..
import sys, os, time; ARG = sys.argv[1:]; sys.path[:0] = ['fast9', '.', 'gates', 'body']; sys.argv = ['x', '-']
sys.path.insert(0, "../na_check"); import torch, infant2 as I, roomLot as RL, math
if os.environ.get("CPU"): import cpuany as Y
else: import anyroom as Y
if torch.cuda.is_available(): torch.cuda.set_per_process_memory_fraction(3 / (torch.cuda.get_device_properties(0).total_memory / 2 ** 30))
torch.set_num_threads(6); N, SHEET, FILES = int(ARG[0]), int(ARG[1]), ARG[2:]; J, OP, T = Y.J, 1901858568, 64; X = [float(x) for x in os.environ.get('X', '1,3,10,30,100').split(',')]; M = len(X)
f = lambda x: ' '.join('%.2f' % float(v) for v in x)
@torch.no_grad()
def curve(p, rule, told):
    keep = []
    class Q(type('q', (RL.Lot,), dict(only=rule, told=told))):
        def start(s): super().start(); keep.append(s)
    I.WORLDS['~'] = Q; Y.lives(p, [('~', N)], OP, SHEET, True, floors=(.2,)); return torch.stack(keep[0].right).float().view(T, M, N).mean(2)[32:].mean(0)
print(time.strftime('%H:%M:%S'), 'sharper by', X, 'lives', N, flush=True)
for F_ in FILES:
    p = J.load([F_] * M); print(F_.split('/')[-1][:30], 'sharpness was %.3f' % float(p['bank.trust'][0, 0].exp()), flush=True)
    for m, x in enumerate(X): p['bank.trust'][m, 0] += math.log(x)
    A = {}
    for r in RL.PAIRS + RL.ONES: a, b = curve(p, r, False), curve(p, r, True); A[r] = (a, b); print('  ', RL.NAME(r), '| nobody tells', f(a), '| told', f(b), flush=True)
    g = lambda rs, j: f(torch.stack([A[r][j] for r in rs]).mean(0)); gl = [r for r in RL.PAIRS if r[1] in (RL.L_, RL.N_)]; print('   MEAN thing or place with lamp or sound: nobody tells', g(gl, 0), '| told', g(gl, 1), '| single clues', g(RL.ONES, 0), flush=True)
    with torch.no_grad(): c = Y.lives(p, [(k, 60) for k in 'yIL892ADGHKNPRJm'], OP, 515002, True, floors=(.2,)); print('   childhood', f(torch.stack([v[0] for v in c.values()]).mean(0)), flush=True)
print(time.strftime('%H:%M:%S'))
