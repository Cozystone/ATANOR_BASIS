# seat na, 12-30, second wall: rivals without a mind that get what the child gets (raw numbers), not the names of the clues.  Every one fits all it has felt in this life anew at every look.
import sys, os; sys.path[:0] = ['fast9', '.', 'gates', 'body']; sys.argv = ['x', '-']; import torch, roomLot as RL; from infant2 import DEV
torch.set_num_threads(6); f = lambda x: ' '.join('%.2f' % float(v) for v in x.view(8, -1).mean(1)); eye = torch.eye(3)
def chans(w): n = w.n; return [w.look / .99, eye.expand(n, 3, 3), torch.stack([w.lamp, 1 - w.lamp], 1)[:, None].expand(n, 3, 2), (w.sound / 1.2)[:, None].expand(n, 3, 8)]      # look (shape and colour in one), place, lamp, sound
def kern(how, A, B):      # lists of n,a,d and n,b,d
    lin = [x @ y.transpose(1, 2) for x, y in zip(A, B)]; rbf = [torch.exp(-1.5 * torch.cdist(x, y) ** 2) for x, y in zip(A, B)]
    if how == 'nearest whole scene (all numbers in one)': return torch.exp(-1. * sum(torch.cdist(x, y) ** 2 for x, y in zip(A, B)))
    if how == 'straight line on all numbers': return sum(lin) + 1
    if how == 'straight line on all products of two numbers': return (sum(lin) + 1) ** 2
    if how == 'products of three numbers': return (sum(lin) + 1) ** 3
    if how == 'all pairs of senses, nearest within each': return sum(rbf[a] * rbf[b] for a in range(4) for b in range(a + 1, 4)) + sum(rbf)
def run(how, n=600, seed=21, lam=.05, hid=True, only=None):
    cl = RL.Lot if only is None else type('q', (RL.Lot,), dict(only=only)); w = cl(n, torch.Generator(device=DEV).manual_seed(seed), hid); w.floor = .2; i = torch.arange(n); P, y = [], []
    for t in range(64):
        w.sense(); x = chans(w); s = torch.zeros(n, 3)
        if P: past = [torch.stack([q[k] for q in P], 1) for k in range(4)]; Y = torch.stack(y, 1)[..., None]; Kt = kern(how, past, past); s = (kern(how, x, past) @ torch.linalg.solve(Kt + lam * Kt.diagonal(dim1=1, dim2=2).mean(1)[:, None, None] * torch.eye(len(P)), Y))[..., 0]
        a = (s + 1e-3 * torch.rand(n, 3)).argmax(1); P.append([q[i, a] for q in x]); y.append((a == w.best).float() - 1 / 3); w.step(a)
    return torch.stack(w.right).float().mean(1)
for how in ('nearest whole scene (all numbers in one)', 'straight line on all numbers', 'straight line on all products of two numbers', 'products of three numbers', 'all pairs of senses, nearest within each'):
    r = run(how); v = [run(how, 300, only=p)[32:].mean().item() for p in RL.PAIRS]; print(f'{how:46s}', 'never lived pairs', f(r), '| last half %.3f' % r[32:].mean(), '| by pair', ' '.join('%s %.2f' % (RL.NAME(p), q) for p, q in zip(RL.PAIRS, v)), '| mean %.2f' % (sum(v) / 9), flush=True)
