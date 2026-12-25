# at four looks a second: how often is the hand right at the first, second, third, fourth look at a scene?   python tmp/g3lead/byglance.py N SEED FILE:OPTS ..   (births of the same options together)
import sys; ARG = sys.argv[1:]; sys.argv = sys.argv[:1]; sys.path[:0] = ['fast4']
import torch, os
from engine import *
n, seed = int(ARG[0]), int(ARG[1]); F_ = [a.rsplit(':', 1) for a in ARG[2:]]; th = load([f for f, _ in F_]); M = len(th); op = torch.tensor([int(o) for _, o in F_], dtype=torch.int32, device=DEV); w = pack(th)
for k, frm in (('A', 20), ('D', 24), ('G', 8), ('H', 8), ('P', 32)):
    Z = live(th, rooms([{k: n}] * M), seed, HID | GREEDY | RECORD, floor=0. if k == 'H' else .2, packed=w, opts=op, gap=.25, span=64., T=256); X, R, mk = Z[0], Z[9], Z[5]; al = (mk & 1) > 0; good = ((mk >> 1) & 1) > 0; sec = {'H': 32, 'P': 16}.get(k, 4); r = []
    for i in (0, 1, 2, 3): t = torch.arange(frm * 4 + i, 256, sec, device=DEV); r.append(float((good[:, t] & al[:, t]).sum() / al[:, t].sum()))
    c = X[:, 1:, :, 42:45].argmax(3)      # not used: place reached
    print(k, 'share of looks at which the hand is right: first %.3f second %.3f third %.3f fourth %.3f' % tuple(r), flush=True)
