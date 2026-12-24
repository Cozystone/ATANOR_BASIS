# fed lives: how many lives touch the floor, die, and is everything else untouched
import torch, sys
from engine import *
th = load(['out/snap/f2_ADGHKNPR_2104_u900.pt']); o = torch.tensor([7], dtype=torch.int32, device=DEV); n = 3000
for f in (0, 8, 16):
    form = torch.tensor([[0, 0, f, 0]], dtype=torch.int32, device=DEV); X, a, LP, V, R, mk, end, hand = live(th, rooms([{k: n for k in KINDS}]), 11, opts=o, form=form); e = end.view(-1, n, 8); b = X[0, :, :, 32].view(64, -1, n); print('fed', f, '/16 |', ' | '.join(f"{k} alive {float(e[i, :, 3].mean()):.2f} at the brink {float(((b[1:, i] > 0) & (b[1:, i] < .2005)).float().mean()):.2f} whole {float(e[i, :, 6].mean()):.2f}" for i, k in enumerate(sorted(KINDS))))
