"""check-G: two ways to ask 'does it know more than what happened to each of the two things alone?'
 (1) WEIGHED, my own build of the analyst's proposal: his wording only, not his code. A small reader (antisymmetric net + straight part, cross-fitted on two halves of the lives) guesses the truth from the private records of the two things;
     answers with the chance of the truth between .1 and .9 count, each weighted by 1 / that chance.
 (2) LED: for 44 beats a guide moves the hand: at every pair the better thing is taken with the same chance q, whatever the pair. For the inner things of a list the private records then are exchangeable (each inner thing is the better one in one neighbour
     pair and the worse one in the other, and is taken equally often in either role), so every rule on private records is right in exactly half. No reader, no weights, every answer counts."""
from mine import *
from torch import nn
PAIRS6 = [(1, 3), (1, 4), (2, 4)]

def features(rec, w, extra=()):
    """w: n, the thing. everything that happened to it alone, times scaled to 0..1"""
    i = rec.i; g = lambda x: x[i, w]; T = 44.; f = [rec.shown, rec.fed, rec.hurt, rec.left, rec.cnt]
    f = [g(x) / 5 for x in f] + [(g(x) + 1) / T for x in (rec.last_hurt, rec.last_fed, rec.last_taken, rec.last_left, rec.last_shown)] + [g(x).clamp(max=T) / T for x in (rec.first_hurt, rec.first_fed, rec.first_left, rec.first_shown)]
    f += [g(rec.mean()), g(rec.first_out), g(rec.last_out), g(rec.sum) / 5, g(rec.felt), g(rec.felt) / g(rec.cnt).clamp(min=1), g(rec.last_felt), (g(rec.hurt) > 0).float(), (g(rec.fed) > 0).float(), (g(rec.last_hurt) > g(rec.last_fed)).float()] + [g(v) for v in rec.mov.values()] + [g(x) for x in extra]
    return torch.stack(f, 1)

class Net(nn.Module):
    """antisymmetric: f(a, b) = u(a, b) - u(b, a) + w . (a - b)"""
    def __init__(s, d, k=64): super().__init__(); s.u = nn.Sequential(nn.Linear(2 * d, k), nn.Tanh(), nn.Linear(k, 1)); s.w = nn.Linear(d, 1, bias=False)
    def forward(s, a, b): return (s.u(torch.cat([a, b], 1)) - s.u(torch.cat([b, a], 1)) + s.w(a - b))[:, 0]

def chance_of_truth(A, B, life, steps=500, seed=0, wd=1e-3):
    """A features of the better thing, B of the worse one. returns for every answer the reader's chance that the better one is the better one, read by a reader fitted on the other half of the lives"""
    mu, sd = torch.cat([A, B]).mean(0), torch.cat([A, B]).std(0).clamp(min=1e-3); A, B = (A - mu) / sd, (B - mu) / sd; half = life % 2 == 0; out = torch.zeros(len(A)); loss_out = 0.
    for part in (half, ~half):
        torch.manual_seed(seed); net = Net(A.shape[1]); opt = torch.optim.AdamW(net.parameters(), 5e-3, weight_decay=wd); sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps); a, b = A[part], B[part]
        for _ in range(steps): q = torch.randint(0, len(a), (2048,)); l = nn.functional.softplus(-net(a[q], b[q])).mean(); opt.zero_grad(); l.backward(); opt.step(); sch.step()
        with torch.no_grad(): out[~part] = torch.sigmoid(net(A[~part], B[~part]))
    return out

def weighed(p, hit, life, lo=.1, hi=.9):
    """hit in 0 .. 1 (dice .5). returns the score, its error (clustered on lives), the share of the answers that count, and how good the reader is"""
    on = (p > lo) & (p < hi); w = on / p.clamp(min=1e-6); s = float((w * hit).sum() / w.sum()); n = int(life.max()) + 1; e = torch.zeros(n).index_add_(0, life, w * (hit - s)); return s, float(e.square().sum().sqrt() / w.sum()), float(on.float().mean()), float((p > .5).float().mean())
