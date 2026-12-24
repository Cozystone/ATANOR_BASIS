# how much better than foreseen: kernel against flock.learn's loop
import torch
from engine import *
th = born([1, 2]); Z = live(th, rooms([{k: 40 for k in KINDS}] * 2), 3); X, a, LP, V, R, mk, _, hand = Z; M, T, n = a.shape; al = (mk & 1).float(); gm = torch.tensor([.95, .98], device=DEV); adv = torch.empty_like(R); LEARN.gae(M * n, M, n, T, R, V, mk, gm, .95, adv, block=128); last = nv = torch.zeros(M, n, device=DEV); old = torch.zeros_like(R); G = gm[:, None]
for t in reversed(range(T)): on = al[:, t + 1] if t + 1 < T else torch.zeros(M, n, device=DEV); d = R[:, t] * 10 + G * nv * on - V[:, t]; last = d + G * .95 * last * on; old[:, t] = last; nv = V[:, t]
print('largest difference', float((old - adv).abs().max()))
