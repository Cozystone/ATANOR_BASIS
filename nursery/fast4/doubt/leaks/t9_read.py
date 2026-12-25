# can the right answer be read off what is seen at the moment of the question (things, sound, lamp; belly and feelings left out)?  small net, half of the lives to fit, the other half to try
import os, sys
os.environ['CUDA_VISIBLE_DEVICES'] = '-1'; sys.dont_write_bytecode = True
import torch; from torch import nn; torch.set_num_threads(6); Z = torch.load('t9.pt'); KEEP = [*range(32), 33]
def reader(X, y, life, seed=0, steps=3000):
    torch.manual_seed(seed); X = X[:, KEEP]; tr = life % 2 == 0; C = 4; net = nn.Sequential(nn.Linear(33, 192), nn.ReLU(), nn.Linear(192, 192), nn.ReLU(), nn.Linear(192, C)); opt = torch.optim.AdamW(net.parameters(), 2e-3, weight_decay=.05); idx = tr.nonzero()[:, 0]
    for s in range(steps):
        for g in opt.param_groups: g['lr'] = 2e-3 * (1 - s / steps) + 1e-5
        b = idx[torch.randint(0, len(idx), (1024,))]; l = nn.functional.cross_entropy(net(X[b]), y[b]); opt.zero_grad(); l.backward(); opt.step()
    with torch.no_grad(): h = (net(X[~tr]).argmax(1) == y[~tr]).float()
    base = torch.bincount(y[tr], minlength=C).argmax(); g0 = (y[~tr] == base).float(); lf = life[~tr]; u, inv = lf.unique(return_inverse=True); L = len(u); d = torch.zeros(L).index_add_(0, inv, h - g0); c = torch.bincount(inv, minlength=L).float(); m = float(d.sum() / c.sum()); se = float(((d - m * c) ** 2).sum().sqrt() / c.sum()); return float(h.mean()), float(g0.mean()), m, se, len(h)
for tag in ('exam', 'lived'):
    print(tag, 'form: right by reading the scene / always the commonest answer (gain, se over lives; questions tried)')
    for r in 'ADGHKNPR':
        a, b, m, se, k = reader(*Z[tag, r]); c = reader(*Z[tag, r + '0'], steps=1500); print(f'  {r}: at the questions {a:.3f} / {b:.3f} ({m:+.3f}, {se:.3f}; {k})   | at the first look of a life {c[0]:.3f} / {c[1]:.3f} ({c[2]:+.3f}, {c[3]:.3f})', flush=True)
