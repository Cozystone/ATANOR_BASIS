"""How far what the child was sure of while living (whole memory) lies from what it would be after only WARM looks of getting back (12-30).  python night/live/mismatch.py FILE"""
import sys, os, subprocess; ARG = sys.argv[1:]; sys.path[:0] = ['fast9', '.', 'gates', 'body']; sys.argv = ['x', '-']
import torch, numpy as np, anyroom as Y
from multiprocessing.connection import Listener
E, J, DEV, A = Y.E, Y.J, Y.DEV, Y.A; OP = 1901858568; th = E.load(ARG); pipe = rf'\\.\pipe\mis_{os.getpid()}'; hear = Listener(pipe, family='AF_PIPE'); q_ = subprocess.Popen([sys.executable, 'night/live/walker2.py', pipe, '0', '991']); c = hear.accept(); c.recv()
CH = 'yIL892ADGHKNPRJm'; kinds = [CH[i % 16] if i % 2 else 'c7'[i // 2 % 2] for i in range(64)]; c.send(({k: v[0].cpu().numpy() for k, v in E.named(th).items()}, kinds)); L, _ = c.recv(); c.send(None); L = torch.from_numpy(L); print(L.shape)
for WARM in (64, 128, 256, 512):
    LEN = 256; n = (len(L) - 512) // LEN; at = (torch.arange(n) * LEN + 512 - WARM)[:, None] + torch.arange(WARM + LEN); q = L[at].transpose(0, 1)[None].to(DEV); p = E.named(th)
    with torch.no_grad():
        st = J.fresh(1, n, opts=OP); lp, v = [], []
        for t in range(WARM + LEN): x = q[:, t]; lg, w, _, st = J.beat(p, x[..., :24].reshape(1, n, 3, 8), x[..., 32], x[..., 33], x[..., 24:32], x[..., 34:51], st, OP); lp.append(lg.reshape(1, n, A).log_softmax(2).gather(2, x[..., 51].long()[..., None])[..., 0]); v.append(w.reshape(1, n))
    lp, v = torch.stack(lp, 1)[:, WARM:], torch.stack(v, 1)[:, WARM:]; d = (lp - q[:, WARM:, :, 54]).exp(); dv = v - q[:, WARM:, :, 58]
    print('WARM', WARM, '| odds new/lived within 20 per cent: %.3f, within 5: %.3f | worth: spread %.3f, off by %.3f' % (((d - 1).abs() < .2).float().mean(), ((d - 1).abs() < .05).float().mean(), q[:, WARM:, :, 58].std(), dv.abs().mean()))
