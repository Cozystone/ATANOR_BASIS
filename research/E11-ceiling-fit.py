"""Evaluator diagnostic: from the senses at a forked moment, how well can the best of five actions be told?
Supervised with the true outcomes of all five actions. Never enters the animal."""
import sys, glob, torch, numpy as np
from torch import nn
torch.manual_seed(0); np.random.seed(0)
dev = "cuda"
files = sorted(glob.glob(sys.argv[1] + "/*.pt"), key=lambda p: int(p.split("\\")[-1].split("/")[-1][:-3]))
D = [torch.load(f) for f in files]
cut = int(len(D) * 0.75)
def cat(parts): return torch.cat([p[0] for p in parts]).to(dev), torch.cat([p[1] for p in parts]).to(dev)
(Xa, Va), (Xb, Vb) = cat(D[:cut]), cat(D[cut:])
print("moments: train", len(Xa), "test", len(Xb))
def score(v, a):
    gap = v.max(1).values - v.mean(1); d = v.max(1).values - v.gather(1, a[:, None]).flatten()
    hit, lost = (d == 0).float(), d / gap
    idx = torch.randint(0, len(v), (2000, len(v)), device=v.device)
    b = lost[idx].mean(1)
    return f"hit {100 * hit.mean():.1f}%  lost share {lost.mean():.3f} [{b.quantile(.025):.3f}, {b.quantile(.975):.3f}]"
adv = lambda v: v - v.mean(1, keepdim=True)
print("the animal's own choice        ", score(Vb, Xb[:, 497:502].argmax(1)))
print("always the on-average best act ", score(Vb, adv(Va).mean(0).argmax().expand(len(Vb))))
print("random                         ", score(Vb, torch.randint(0, 5, (len(Vb),), device=dev)))
views = {"senses (497)": slice(0, 497), "picture only (480)": slice(0, 480), "inner state (128)": slice(506, 634), "senses + inner state": None}
def take(X, s): return torch.cat([X[:, :497], X[:, 506:]], 1) if s is None else X[:, s]
for name, s in views.items():
    A, B = take(Xa, s), take(Xb, s)
    mu, sd = A.mean(0), A.std(0) + 1e-3
    A, B = (A - mu) / sd, (B - mu) / sd
    Y = adv(Va)
    for lam in (10.0, 100.0, 1000.0):                         # ridge
        W = torch.linalg.solve(A.T @ A + lam * torch.eye(A.shape[1], device=dev), A.T @ Y)
        print(f"{name:22s} ridge {lam:6.0f}   ", score(Vb, (B @ W).argmax(1)))
    n = len(A); perm = torch.randperm(n, device=dev); tr, va = perm[: int(.85 * n)], perm[int(.85 * n):]
    votes = 0
    for seed in range(5):                                     # small MLP, early stopping on held-out training moments
        torch.manual_seed(seed)
        net = nn.Sequential(nn.Linear(A.shape[1], 256), nn.ReLU(), nn.Dropout(.3), nn.Linear(256, 64), nn.ReLU(), nn.Linear(64, 5)).to(dev)
        opt = torch.optim.AdamW(net.parameters(), 1e-3, weight_decay=1e-2)
        best, keep = 1e9, None
        for ep in range(300):
            net.train()
            for i in range(0, len(tr), 256):
                j = tr[torch.randperm(len(tr), device=dev)[:256]]
                loss = ((net(A[j]) - Y[j]) ** 2).mean(); opt.zero_grad(); loss.backward(); opt.step()
            net.eval()
            with torch.no_grad():
                e = float(((net(A[va]) - Y[va]) ** 2).mean())
            if e < best: best, keep = e, net(B).detach()
        votes = votes + keep
    print(f"{name:22s} MLP, 5 seeds   ", score(Vb, votes.argmax(1)))
