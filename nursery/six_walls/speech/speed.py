import os, sys, time; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from inner import B, J, OP; import torch
D = J.DEV; P = J.load(['out/snap/one5_yIL892ADGHKNPRJm_4286_u300.pt']); torch.set_grad_enabled(False)
for n in (1024, 3072):
    st = J.fresh(1, n, opts=OP); a = [torch.randn(1, n, 3, 8, device=D), torch.rand(1, n, device=D), torch.zeros(1, n, device=D), torch.randn(1, n, 8, device=D), torch.randn(1, n, 17, device=D)]
    f = lambda look, store, lamp, sound, felt, *s: (lambda r: (r[0], *r[3]))(B.beat(P, look, store, lamp, sound, felt, s, OP)); sync = lambda: torch.cuda.synchronize() if D == 'cuda' else None
    def go(fn, k=30):
        s = st; sync(); t = time.time()
        for _ in range(k): o = fn(*a, *s); s = o[1:]
        sync(); return (time.time() - t) / k * 1000, o[0]
    go(f, 5); t1, o1 = go(f); tr = torch.jit.trace(f, (*a, *st), check_trace=False); go(tr, 10); t2, o2 = go(tr); print(D, n, 'plain %.1f ms' % t1, '| traced %.1f ms' % t2, '| largest difference', float((o1 - o2).abs().max()), flush=True)
