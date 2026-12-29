"""(12-30 07:50, seat ga) what does the hand of each birth lean to, memory empty, nothing heard or felt?  Six orders of places, belly full or low.  Log-odds among the three things, a colour."""
import os, sys, itertools; os.environ.update(CUDA_VISIBLE_DEVICES='-1', CPU='1'); D_ = 'WORK/'; os.chdir(D_ + 'nursery'); sys.dont_write_bytecode = True; sys.path[:0] = ['fast9', '.', 'body']; sys.argv = ['x', '-']; sys.stdout.reconfigure(encoding='utf-8')
import torch, plain_5 as J, eye8; torch.set_num_threads(2); torch.set_grad_enabled(False); OP = 1901858568; Z = torch.load(D_ + 'maker/life_now.pt', map_location='cpu', weights_only=False)
base = eye8.look(torch.tensor([[1., .1, .1], [.1, .2, 1.], [1., .9, .1]])[None].clone())[0]; PM = torch.tensor(list(itertools.permutations(range(3))))      # red blue yellow
for B in ('home', '4283', '4284', '4285'):
    P = J.load([Z['brain'] if B == 'home' else f'out/snap/one5_yIL892ADGHKNPRJm_{B}_u300.pt'])
    for bl in (1., .3):
        n = 6; st = J.fresh(1, n, opts=OP); look = base[PM]; lg, _, _, _ = J.beat(P, look[None].float(), torch.full((1, n), bl), torch.zeros(1, n), torch.zeros(1, n, 8), torch.zeros(1, n, 17), st, OP); lg = lg.reshape(n, 4); lp = lg[:, :3].log_softmax(1); c = torch.zeros(3); pl = lp.mean(0)
        for k in range(3): c[k] = lp[PM == k].mean()
        pr = lg.softmax(1); print(f"{B:5s} belly {bl:.1f} | red blue yellow {' '.join('%+.2f' % x for x in (c - c.mean()))} | place 1 2 3 {' '.join('%+.2f' % x for x in (pl - pl.mean()))} | rests {float(pr[:, 3].mean()):.2f} | first choice by order (r b y): {' '.join('rby'[int(PM[o, lp[o].argmax()])] for o in range(6))}")
