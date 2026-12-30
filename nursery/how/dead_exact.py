"""(lead, 12-30 11:36)  ARE THE DEAD WIRES REALLY DEAD?  Same made-up life twice (64 looks, 64 lives), once with the links as they are, once with every dead group filled with noise three times as strong.  If they are dead the two agree to the last bit.  On the processor."""
import os, sys; os.environ['CPU'] = '1'; os.environ['CUDA_VISIBLE_DEVICES'] = '-1'; sys.path[:0] = ['fast9', '.', 'gates', 'body', 'night/live']; sys.argv = ['x', '-']; import torch, plain_5 as J; torch.set_grad_enabled(False); OP = 1901858568
DEAD = 'after.weight gain.weight back.weight ask.weight past.weight bind.weight beat.weight beat.bias gate2.weight gate2.bias'.split()
for b in (4286, 4283, 4284, 4285):
    p = {k: v.float() for k, v in J.load([f'out/snap/one5_yIL892ADGHKNPRJm_{b}_u300.pt']).items()}; g = torch.Generator().manual_seed(5); q = {k: torch.randn(v.shape, generator=g) * 3 if k in DEAD else v for k, v in p.items()}; out = []
    for P in (p, q):
        g = torch.Generator().manual_seed(9); st = J.fresh(1, 64, opts=OP); felt = torch.zeros(1, 64, 17); R = []
        for t in range(64):
            look = (torch.rand(1, 64, 3, 8, generator=g) < .4).float() if t % 5 == 0 else look; el = torch.where(torch.rand(1, 64, generator=g) < .3, .5, 1.); lg, v, _, st = J.beat(P, look, torch.rand(1, 64, generator=g), torch.zeros(1, 64), torch.zeros(1, 64, 8), felt, st, OP, el); a = lg.reshape(64, 4).argmax(1); felt = torch.zeros(1, 64, 17); th = a < 3; felt[0, th, :8] = look[0, th, a[th]]; felt[0, torch.arange(64), 8 + a] = 1.; felt[0, torch.arange(64), 12 + a] = 1.; felt[0, :, 16] = torch.randn(64, generator=g); R.append(lg.flatten())
        out.append(torch.cat(R))
    print(b, 'largest difference in any chance number over 64 looks:', float((out[0] - out[1]).abs().max()), '| links dead', sum(p[k].numel() for k in DEAD if k in p), 'of', sum(v.numel() for v in p.values()))
