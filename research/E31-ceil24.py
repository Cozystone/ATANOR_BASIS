"""Ceiling for 'learning to learn' inside one life: one who already knows what KIND of room this is and only has to find its particulars, against one who must also find out the kind (all four kinds possible) - first 24 beats of a room."""
import os, sys; os.environ['CUDA_VISIBLE_DEVICES'] = '-1'; sys.argv = ['x', 'none']
import torch, laws as Lw, infant2 as I, day
from infant2 import DEV, K, A
from torch.nn import functional as F
import itertools
def run(true, know, n=256, seed=3, T=24):
    g = torch.Generator().manual_seed(seed); I.Base.floor = .2; f = day.NEWK[true]; w = Lw.room('k', **f, turn=0, cross=0)(n, g, False); w.quiet = torch.zeros_like(w.quiet); H = []      # hypothesis: kind, which thing/place is good in each of the states
    for k in know:
        q = day.NEWK[k]; two = q['when'] == Lw.SOUND
        for c in (itertools.product(range(3), repeat=2) if two else itertools.product(range(3), repeat=4)): H.append((k, c if two else c)) if len(set(c[:2])) > 1 else None
    kinds = torch.tensor([h[0] for h in H]); m = len(H); goal = torch.tensor([list(h[1]) + [0] * (4 - len(h[1])) for h in H]); prior = torch.zeros(m)
    for k in know: prior[kinds == k] = 1. / (kinds == k).sum() / len(know)
    P = prior.expand(n, -1).clone(); ok = []; att = torch.tensor([day.NEWK[k]['att'] == Lw.LOOK for k in range(4)])[kinds]; bo = torch.tensor([day.NEWK[k]['when'] == Lw.BOTH for k in range(4)])[kinds]
    for t in range(T):
        w.sense(); c = torch.where(bo[None], (w.lampnow.long() + 2 * w.bell.long())[:, None], w.bell.long()[:, None]); tgt = goal[None].expand(n, -1, -1).gather(2, c[..., None])[..., 0]      # n m
        good = torch.where(att[None, :, None], w.o[:, None] == tgt[..., None], torch.arange(K)[None, None] == tgt[..., None]).float(); a = ((P[..., None] * good).sum(1) + 1e-5 * torch.rand(n, K)).argmax(1); vv = w.v.clone(); ok.append(a == w.best); w.step(a)
        got = vv[torch.arange(n), a] > 0; like = torch.where((good[torch.arange(n), :, a] > 0) == got[:, None], 1., .001); P = P * like; P = P / P.sum(1, keepdim=True)
    return torch.stack(ok).float().mean().item()
for k, name in enumerate(('sound-look', 'sound-place', 'both-look', 'both-place')): print(f'{name:12s} knows the kind {run(k, [k]):.2f} | must find the kind too {run(k, [0, 1, 2, 3]):.2f}', flush=True)
