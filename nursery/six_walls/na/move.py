# seat na, 12-30: if the taught brain is put into the home child, can it read the four days already lived?  Copies of the saved life only, processor only; nothing of the home is touched.
# Two brains (the one at home, the taught one) x two memories (the child's own four days, empty).  tells: at every call the food moves and the thing that now feeds is called.  quiet: food stays, nobody calls.
import sys, torch; sys.path[:0] = ['fast9', '.', 'body']; N, CALLS, LIFE = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3]; BR = sys.argv[4:]; sys.argv = ['x', '-']
import plain_5 as J, infant2 as I, room8n as R8, eye8, talk
from torch.nn import functional as f_
assert I.DEV == 'cpu', I.DEV
OP = 1901858568; WID = torch.tensor([0, 1, 3]); torch.set_num_threads(8)
@torch.no_grad()
def run(brain, own, way, seed, warm=8):
    z = torch.load(LIFE, map_location='cpu', weights_only=False); p = J.load([brain]); g = torch.Generator().manual_seed(seed); w = R8.W8(N, g, True); w.base = eye8.look(torch.tensor([[1., .1, .1], [.1, .2, 1.], [1., .9, .1]]).expand(N, 3, 3).clone())
    w.slip[:] = 0; w.haz[:] = 0; w.know[:] = 1; w.stay[:] = True; w.drain[:] = .05; w.floor = .2; rep = lambda x: x.repeat(N, *[1] * (x.dim() - 1)); w.role, w.o, w.store = rep(z['role']), rep(z['o']), rep(z['store'])
    st = tuple(x.repeat(1, N, *[1] * (x.dim() - 2)) for x in z['st']) if own else J.fresh(1, N, opts=OP); felt = rep(z['felt']) if own else torch.zeros(N, 17); mean = z['mean'][None].repeat(N, 1, 1); heard = torch.tensor(z['heard']).float()[None].repeat(N, 1); V = talk.voices()[1].cpu(); M0 = torch.load('body/ear/mean0.pt', map_location='cpu'); i = torch.arange(N)
    met = torch.full((N,), -1); ev = lambda x: x.view(1, N, *x.shape[1:]).float(); came = asked = 0.; eat = []; by = []
    for t in range(warm + 4 * CALLS):
        at = way == 'tells' and t >= warm and (t - warm) % 4 == 0; call = torch.zeros(N, dtype=torch.bool); said = met.clone()
        if at:
            old = w.role.argmin(1); new = (old + 1 + torch.randint(0, 2, (N,), generator=g)) % 3; w.role = torch.where(torch.arange(3)[None] == new[:, None], 0, 1 + ((torch.arange(3)[None] - new[:, None]) % 3) // 2); said = new; call[:] = True
        on = said >= 0; k = said.clamp(min=0); x = V[WID[k], torch.randint(0, 9, (N,), generator=g)]; heard[i, k] += on.float(); d = (x - mean[i, k]) / heard[i, k].clamp(max=20)[:, None]; mean[i, k] += d * on[:, None]; x = x - (20 * M0 + 60 * mean.mean(1)) / 80; snd = 1.4 * f_.normalize(x, dim=1) * on[:, None]
        w.t = 0 if w.t > 60 else w.t; w.sense(); o = w.o.clone(); look = w.look.clone(); al = w.alive.clone()
        lg, v, _, st = J.beat(p, ev(w.look), ev(w.store), ev(call.float()), ev(snd), ev(felt), st, OP); a = lg.reshape(N, 4).argmax(1); r, e, *_ = w.step(a); felt = J.felt_of(look, e, a, w.savour, al); met = torch.where(e < 3, o[i, e.clamp(max=2)], -1); food = w.role.argmin(1)
        eat.append((met == food).float().mean().item())
        if at: q = (met == new).float().mean().item(); by.append(q); came += q; asked += 1
    return eat, by
m = lambda x: sum(x) / max(1, len(x))
for b in BR:
    for own in (True, False):
        eat, _ = run(b, own, 'quiet', 7); _, by = run(b, own, 'tells', 11)
        print(f"{b.split('/')[-1]:44s} {'own four days' if own else 'empty memory '} | quiet, on the food: first look {eat[0]:.2f}, looks 1-8 {m(eat[:8]):.2f}, 9-40 {m(eat[8:40]):.2f}, last 40 {m(eat[-40:]):.2f} | called truly, came at once: calls 1-4 {m(by[:4]):.2f}, 5-12 {m(by[4:12]):.2f}, last 12 {m(by[-12:]):.2f}", flush=True)
