"""Take infants into rooms they never lived in, the ordinary exam.   python cross.py NET ROOMS CKPT..."""
import sys, torch, flock as F
net, rooms, ck = sys.argv[1], sys.argv[2], sys.argv[3:]; sd = [torch.load(f'out/{c}.pt', weights_only=True) for c in ck]
p = {k: torch.stack([s[k] for s in sd]).float().to(F.DEV) for k in sd[0] if k != 'eye'}; E = F.exam(net, p, rooms)
for c, e in zip(ck, E): print(c[-26:].ljust(27), {k: (round(e['hidden_fed'][k], 2), 'wiped', round(e['hidden_fed_wiped'][k], 2)) for k in rooms}, flush=True)
