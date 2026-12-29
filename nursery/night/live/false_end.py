"""How much of the push comes from the false ending of a stretch (12-30 01:28): the learning step takes the last look held for the last look of life.  python night/live/false_end.py FILE"""
import sys, os, subprocess; ARG = sys.argv[1:]; sys.path[:0] = ['fast9', '.', 'gates', 'body']; sys.argv = ['x', '-']
import torch, numpy as np, anyroom as Y
from multiprocessing.connection import Listener
E, J, DEV = Y.E, Y.J, Y.DEV; OP = 1901858568; th = E.load(ARG); pipe = rf'\\.\pipe\fe_{os.getpid()}'; hear = Listener(pipe, family='AF_PIPE'); q_ = subprocess.Popen([sys.executable, 'night/live/walker2.py', pipe, '0', '992']); c = hear.accept(); c.recv()
CH = 'yIL892ADGHKNPRJm'; kinds = [CH[i % 16] if i % 2 else 'c7'[i // 2 % 2] for i in range(68)]; c.send(({k: v[0].cpu().numpy() for k, v in E.named(th).items()}, kinds)); L, _ = c.recv(); c.send(None); L = torch.from_numpy(L)
W, N = 256, 256; n = (len(L) - W) // N; at = (torch.arange(n) * N)[:, None] + torch.arange(W + N); q = L[at].transpose(0, 1)[None].to(DEV); r, v = q[..., 52].contiguous(), q[..., 58].contiguous(); mk = torch.ones(1, W + N, n, dtype=torch.uint8, device=DEV); mk[:, :W] = 0; one = torch.ones_like(r)
print('worth: mean %.2f spread %.2f | reward x10: mean %.2f spread %.2f' % (v.mean(), v.std(), 10 * r.mean(), 10 * r.std()))
r2 = r.clone(); r2[:, -1] = v[:, -1] / 10
for name, R in (('as is', r), ('mended', r2)):
    a = E.gae(R.contiguous(), v, mk, .95, .95, one)[0, W:]; print(f'{name:8s} mean {a.mean():+.3f} spread {a.std():.3f} | mean of the last 40 looks {a[-40:].mean():+.3f}, of the others {a[:-40].mean():+.3f} | share of all squares in the last 40 of 256: {(a[-40:] ** 2).sum() / (a ** 2).sum():.2f}')
