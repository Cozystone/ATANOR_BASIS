# right after a bite: how well does the one look (belly now, strength of the bite) tell how long the bite's look lasted?  with the rule of 09:36 and with the one before; small net, half of the lives to fit
import os; os.environ['CUDA_VISIBLE_DEVICES'] = '-1'
import torch; from torch import nn; torch.set_num_threads(6); Z = torch.load('t14.pt')
def fit(F, y, tr, steps=4000, seed=0):
    torch.manual_seed(seed); F = ((F - F[tr].mean(0)) / (F[tr].std(0) + 1e-6)).clamp(-8, 8); net = nn.Sequential(nn.Linear(F.shape[1], 128), nn.ReLU(), nn.Linear(128, 64), nn.ReLU(), nn.Linear(64, 1)); opt = torch.optim.AdamW(net.parameters(), 3e-3, weight_decay=.02); idx = tr.nonzero()[:, 0]; m, s = y[tr].mean(), y[tr].std()
    for k in range(steps):
        for g in opt.param_groups: g['lr'] = 3e-3 * (1 - k / steps) + 1e-5
        b = idx[torch.randint(0, len(idx), (512,))]; l = ((net(F[b])[:, 0] - (y[b] - m) / s) ** 2).mean(); opt.zero_grad(); l.backward(); opt.step()
    with torch.no_grad(): return net(F)[:, 0] * s + m
for nm, z in Z.items():
    y = torch.log2(z['dt'].clamp(min=.2)); tr = z['life'] % 2 == 0; x50, belly = z['x'][:, 50], z['x'][:, 32]; one = torch.stack([x50, x50.clamp(min=1e-3).log(), belly], 1); eye = nn.functional.one_hot(z['infant'], 16).float()
    for name, F in (('strength of the bite and belly now', one), ('the core, one reader an infant told whose', torch.cat([z['h'], eye], 1))):
        p = fit(F, y, tr); te = ~tr; r = 1 - float(((p - y)[te] ** 2).sum() / ((y[te] - y[te].mean()) ** 2).sum()); u, inv = z['life'][te].unique(return_inverse=True); g = torch.Generator().manual_seed(1); a, b = torch.zeros(len(u)).index_add_(0, inv, (p - y)[te] ** 2), torch.zeros(len(u)).index_add_(0, inv, (y[te] - y[te].mean()) ** 2); d = []
        for _ in range(100): w = torch.bincount(torch.randint(0, len(u), (len(u),), generator=g), minlength=len(u)).float(); d.append(1 - float((a * w).sum() / (b * w).sum()))
        print(f'bite felt {nm:14s} | {name:44s} tells the length of its look: R2 {r:.3f} (se {float(torch.tensor(d).std()):.3f}), typical miss a factor of {2 ** float((p - y)[te].abs().median()):.2f}   ({int(te.sum())} bites tried)', flush=True)
