"""does the child move of itself when nothing is lacking?  Belly full and never falling, nothing feeds, nothing harms; 600 looks.  At look 300 one thing is quietly changed for one it has never met.
python parent/alive.py BRAIN ..      also a newborn brain, which has lived nothing"""
import sys; Fs = sys.argv[1:]; sys.path[:0] = ['fast9', '.', 'body']; sys.argv = ['x', '-']
import torch, anyroom as Y, engine as E, room8n as R8, eye8
J, DEV, OP, N = Y.J, Y.DEV, 1901858568, 400
@torch.no_grad()
def go(p, full, T=600, op=OP):
    g = torch.Generator(device=DEV).manual_seed(5); w = R8.W8(N, g, True); w.slip[:] = 0; w.haz[:] = 0; w.know[:] = 1; w.stay[:] = True; w.floor = 0. if full else .2; w.drain[:] = 0. if full else .05; st = J.fresh(1, N, opts=op); felt = torch.zeros(N, 17, device=DEV); ev = lambda z: z.view(1, N, *z.shape[1:]).float(); H = []; new = torch.randint(0, 3, (N,), generator=g, device=DEV); i = w.i; z = torch.zeros(N, device=DEV)
    for t in range(T):
        if t == 300: c = torch.rand(N, 3, generator=g, device=DEV); w.base[i, new] = eye8.look((c / c.amax(1, keepdim=True).clamp(min=1e-3))[:, None])[:, 0]
        w.t = min(w.t, 40); w.sense()
        if full: w.v[:] = 0.; w.store[:] = 1.
        o = w.o.clone(); look = w.look.clone(); al = w.alive.clone(); lg, _, _, st = J.beat(p, ev(w.look), ev(w.store), ev(z), torch.zeros(1, N, 8, device=DEV), ev(felt), st, op); a = lg.reshape(N, 4).argmax(1); r, e, *_ = w.step(a)
        if full: w.store[:] = 1.; r = r * 0
        felt = J.felt_of(look, e, a, r, al); H.append(torch.where(e < 3, o[i, e.clamp(max=2)], 3))
    H = torch.stack(H); mv = (H < 3).float(); ch = (H[1:] != H[:-1]).float(); f = lambda x: '%.2f' % x.mean().item(); kinds = torch.stack([(H[100:300] == k).any(0) for k in range(3)]).float().sum(0); b = (H[260:300] == new).float().mean(0); a1 = (H[300:320] == new).float().mean(0); a2 = (H[400:500] == new).float().mean(0)
    return f"moves {f(mv[:100])} then {f(mv[200:300])} later {f(mv[500:])} | changes what it does {f(ch[200:299])} | wholly still for the last 100: {f((mv[500:].sum(0) == 0).float())} | things visited of three {f(kinds)} | the changed thing: before {f(b)} just after {f(a1)} later {f(a2)}"
nb = E.named(E.born([1]))
for nm, p in [(F.split('/')[-1], J.load([F])) for F in Fs] + [('newborn', nb)]:
    for full in (False, True): print(f"{nm:22s} {'nothing lacking' if full else 'as at home    '} {go(p, full)}", flush=True)
