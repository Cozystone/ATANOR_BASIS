"""Would quietness alone keep an infant from learning? Numbers instead of an eye, but the seen thing is made S times as loud and laid on a constant offset (as the eyed infant's look is).   S=.09 OFF=.3 python quiet.py SLOTS   (env and queue as flock.py)"""
import os, sys, time, torch, flock as N; from flock import DEV, D
S, OFF = float(os.environ['S']), float(os.environ.get('OFF', 0)); old = N.fwd; o = torch.randn(3, D, generator=torch.Generator().manual_seed(7)).to(DEV) * OFF
def fwd(net, p, look, rest, felt, *a, **b): f = felt.clone(); on = (f[..., D:].abs().sum(-1, keepdim=True) > 0).float(); f[..., :D] = (f[..., :D] * S + o[0]) * on; return old(net, p, look * S + o, rest, f, *a, **b)
N.fwd = fwd
if __name__ == '__main__':
    g = torch.Generator(device=DEV).manual_seed(int(time.time())); fl = N.Flock('corr'); fl.add(N.take(int(sys.argv[1])))
    while fl.jobs: fl.turn(g)
