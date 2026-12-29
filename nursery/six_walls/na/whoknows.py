# seat na, 12-30, second wall: which sheet of the joined memory KNOWS the pair, whoever is listened to?  The answers of every sheet about the three things are read off by a straight line fitted on other lives.
# python whoknows.py N SHEET BRAIN..
import sys, os, time; ARG = sys.argv[1:]; sys.path[:0] = ['fast9', '.', 'gates', 'body']; sys.argv = ['x', '-']
sys.path.insert(0, "../na_check"); import torch, infant2 as I, roomLot as RL
if os.environ.get("CPU"): import cpuany as Y
else: import anyroom as Y
torch.set_num_threads(6); N, SHEET, FILES = int(ARG[0]), int(ARG[1]), ARG[2:]; J, OP, T = Y.J, int(os.environ.get('OP', 1901858568)), 64; f = lambda x: ' '.join('%.2f' % float(v) for v in x); RULES = os.environ.get('RULES', 'SP CP SL SN PL PN SC').split(); HOW = [bool(int(x)) for x in os.environ.get('HOW', '1 0').split()]
real = torch.einsum; CAP = []
def spy(eq, *a):
    if eq == 'mng,mngqc,mnkgc->mnkq': CAP.append((real('mngqc,mnkgc->mngkq', a[1], a[2]), a[0]))
    return real(eq, *a)
torch.einsum = spy
@torch.no_grad()
def know(p, rule, told):
    keep, X, G = [], [], []
    class Q(type('q', (RL.Lot,), dict(only=rule, told=told))):
        def start(s): super().start(); keep.append(s)
    I.WORLDS['~'] = Q; CAP.clear(); want = []
    def watch(t, ws, a): 
        q, tr = CAP.pop(); CAP.clear()
        if t >= 40: X.append(q[0]); want.append(None)
    class Q2(Q):
        def sense(s): super().sense(); G.append(s.best.clone())
    I.WORLDS['~'] = Q2; Y.lives(p, [('~', N)], OP, SHEET, True, floors=(.2,), watch=watch); right = torch.stack(keep[0].right).float()[40:].mean().item(); X = torch.stack(X)[..., :3, :]; B = torch.stack(G)[40:]      # t, n, g, k, q
    tr_, te = slice(0, N // 2), slice(N // 2, N); y = torch.nn.functional.one_hot(B.clamp(max=2), 3).float(); out = []
    for g in list(range(X.shape[2])) + ['all']:
        x = X[:, :, g] if g != 'all' else X.permute(0, 1, 3, 2, 4).flatten(3); x = x - x.mean(2, keepdim=True); yy = y - 1 / 3; a, b = x[:, tr_].reshape(-1, x.shape[-1]), yy[:, tr_].reshape(-1, 1); w = torch.linalg.solve(a.T @ a + 1e-1 * torch.eye(a.shape[1]) * (a ** 2).mean() * 10, a.T @ b); out.append(((x[:, te] @ w)[..., 0].argmax(2) == B[:, te]).float().mean().item())
    return right, out
for F_ in FILES:
    p = J.load([F_]); e = p['bank.ear'][0].sigmoid(); print(time.strftime('%H:%M:%S'), F_.split('/')[-1][:40], '| what it took itself in looks 41-64 | what a straight line reads from the answers of sheet 1..16 | from all'); [print('   ear', nm, '           ', f(e[j])) for j, nm in enumerate(('look ', 'place', 'lamp ', 'sound', 'past '))]
    for r in RL.ALL + RL.ONES:
        if RL.NAME(r) not in RULES: continue
        for told in HOW: a, o = know(p, r, told); print('  ', RL.NAME(r), 'told        ' if told else 'nobody tells', '%.2f |' % a, f(o[:-1]), '| %.2f' % o[-1], flush=True)
