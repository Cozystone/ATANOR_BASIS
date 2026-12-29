# seat na, 12-30, second wall: what would it be worth if the youngest listened to the sheets that foresaw the FOOD best in this life?  Same brain, same memory, nothing learnt in the brain; only the listening is done anew, outside it.
# lines (one a sheet) are fitted on lives of the LIVED lots only; the test pairs lie apart.   python whotrust.py N SHEET BRAIN..
import sys, os, time; ARG = sys.argv[1:]; sys.path[:0] = ['fast9', '.', 'gates', 'body']; sys.argv = ['x', '-']
sys.path.insert(0, "../na_check"); import torch, infant2 as I, roomLot as RL
if os.environ.get("CPU"): import cpuany as Y
else: import anyroom as Y
torch.set_num_threads(6); N, SHEET, FILES = int(ARG[0]), int(ARG[1]), ARG[2:]; J, OP, T = Y.J, int(os.environ.get('OP', 1901858568)), 64; f = lambda x: ' '.join('%.2f' % float(v) for v in x)
real = torch.einsum; CAP = []
def spy(eq, *a):
    if eq == 'mng,mngqc,mnkgc->mnkq': CAP.append(real('mngqc,mnkgc->mngkq', a[1], a[2])[0, :, :, :3])
    return real(eq, *a)
torch.einsum = spy
@torch.no_grad()
def live(p, rule, n, sheet, hid=True):      # -> answers t,n,g,k,q ; best t,n ; taken t,n ; right t,n
    X, B, A_, keep = [], [], [], []; base = type('q', (RL.Lot,), dict(only=rule)) if rule else RL.Lot
    class Q(base):
        def start(s): super().start(); keep.append(s)
        def sense(s): super().sense(); B.append(s.best.clone())
        def step(s, a): o = super().step(a); A_.append(o[1].clone()); return o
    I.WORLDS['~'] = Q; CAP.clear(); Y.lives(p, [('~', n)], OP, sheet, hid, floors=(.2,), watch=lambda *a: X.append(CAP.pop())); CAP.clear(); return torch.stack(X), torch.stack(B).clamp(max=2), torch.stack(A_), torch.stack(keep[0].right).float()
def solve(a, b): return torch.linalg.solve(a.T @ a + 1e-3 * len(a) * (a ** 2).mean() * torch.eye(a.shape[1]), a.T @ b)
def picks(V, B, A_, beta, lean=None, fade=1.):      # V t,n,g,k: what every sheet says each thing is worth; trusted by how well it foretold what came of the thing taken
    L = torch.zeros(V.shape[1], V.shape[2]); R = []; i = torch.arange(V.shape[1])
    for t in range(len(V)):
        w = (-beta * L + (0 if lean is None else lean)).softmax(1); R.append(((w[:, :, None] * V[t]).sum(1).argmax(1) == B[t]).float()); a = A_[t]; on = a < 3; e = (V[t][i, :, a.clamp(max=2)] - ((a == B[t]).float() - 1 / 3)[:, None]) ** 2; L = L * fade + e * on[:, None]
    return torch.stack(R)
for F_ in FILES:
    p = J.load([F_]); X, B, A_, r0 = live(p, None, 3 * N, SHEET, False); y = torch.nn.functional.one_hot(B, 3).float() - 1 / 3; T0 = 12; C = X      # answers as they are: the thing taken is judged alone, so the line has a constant too
    G = X.shape[2]; one = lambda x: torch.cat([x, torch.ones_like(x[..., :1])], -1); W1 = torch.stack([solve(one(X[T0:, :, g]).reshape(-1, 13), y[T0:].reshape(-1, 1))[:, 0] for g in range(G)]); allx = lambda X: one(X.permute(0, 1, 3, 2, 4).flatten(3)); WA = solve(allx(X[T0:]).reshape(-1, G * 12 + 1), y[T0:].reshape(-1, 1)); say = lambda X: torch.einsum('tngkq,gq->tngk', one(X), W1); V = say(X); lh = lambda r: float(r[32:].mean())
    best = max((lh(picks(V, B, A_, b, fade=fa)), b, fa) for b in (.3, 1, 3, 6, 10, 20) for fa in (1., .97)); print(time.strftime('%H:%M:%S'), F_.split('/')[-1][:40], 'lived lots: the child %.2f | one line for all sheets together %.2f | sheets trusted by the food they foretold %.2f (sharpness %s, fade %s)' % (lh(r0), float(((allx(X) @ WA)[..., 0].argmax(2) == B).float()[32:].mean()), *best), flush=True); tot = []
    for r in RL.PAIRS + RL.ONES:
        X, B, A_, r0 = live(p, r, N, SHEET + 7); V = say(X); a, b, c = lh(r0), float(((allx(X) @ WA)[..., 0].argmax(2) == B).float()[32:].mean()), lh(picks(V, B, A_, best[1], fade=best[2])); q = lh(torch.stack([(V[:, :, g].argmax(2) == B).float() for g in range(G)]).view(G, T, -1)[(torch.stack([(V[32:, :, g].argmax(2) == B[32:]).float().mean() for g in range(G)])).argmax()]); tot.append((a, b, c, q)); print('  ', RL.NAME(r), 'never lived' if r in RL.HELD else 'lived      ', '| the child itself %.2f | one fixed line %.2f | trusted by food foretold %.2f | the best single sheet, known beforehand %.2f' % (a, b, c, q), flush=True)
    print('   nine pairs: child %.3f, fixed line %.3f, trusted by food %.3f, best sheet %.3f' % tuple(torch.tensor(tot[:9]).mean(0).tolist()))
