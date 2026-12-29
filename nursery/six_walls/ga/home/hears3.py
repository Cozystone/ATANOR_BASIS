# seat ga, 12-30: copies of the home child's saved life (life_copy.pt), CPU only; nothing of the home is touched.
# as visited: food stays on yellow, a random thing is called | tells: at every call the food moves to another thing and that thing is called (as in its childhood, parent/days.py)
# silent: the food moves the same way, nobody calls | false: the food moves, a wrong thing is called | allfeed: all three feed, a random thing is called | allfeed_silent
import sys, torch; sys.path[:0] = ['fast9', '.', 'body']; N, CALLS = int(sys.argv[1]), int(sys.argv[2]); LIFE = sys.argv[3]; sys.argv = ['x', '-']
import plain_5 as J, infant2 as I, room8n as R8, eye8, talk
from torch.nn import functional as f_
DEV, OP = I.DEV, 1901858568; WID = torch.tensor([0, 1, 3]); torch.set_num_threads(4)
@torch.no_grad()
def run(way, seed):
    z = torch.load(LIFE, map_location='cpu', weights_only=False); p = J.load([z['brain']]); g = torch.Generator().manual_seed(seed); w = R8.W8(N, g, True); w.base = eye8.look(torch.tensor([[1., .1, .1], [.1, .2, 1.], [1., .9, .1]]).expand(N, 3, 3).clone())
    w.slip[:] = 0; w.haz[:] = 0; w.know[:] = 1; w.stay[:] = True; w.drain[:] = .05; w.floor = .2; rep = lambda x: x.repeat(N, *[1] * (x.dim() - 1)); w.role, w.o, w.store = rep(z['role']), rep(z['o']), rep(z['store'])
    st = tuple(x.repeat(1, N, *[1] * (x.dim() - 2)) for x in z['st']); felt = rep(z['felt']); mean = z['mean'][None].repeat(N, 1, 1); heard = torch.tensor(z['heard']).float()[None].repeat(N, 1); V = talk.voices()[1].cpu(); M0 = torch.load('body/ear/mean0.pt', map_location='cpu'); i = torch.arange(N)
    met = torch.full((N,), -1); ev = lambda x: x.view(1, N, *x.shape[1:]).float(); came = torch.zeros(3); asked = torch.zeros(3); tofood = 0.; n_ = 0; toy = 0.; curve = []
    if way.startswith('allfeed'): w.role[:] = 0
    for t in range(8 + 4 * CALLS):
        at = t >= 8 and (t - 8) % 4 == 0; call = torch.zeros(N, dtype=torch.bool); said = met.clone(); target = torch.randint(0, 3, (N,), generator=g)
        if at:
            old = w.role.argmin(1)
            if way in ('tells', 'silent', 'false'):
                new = (old + 1 + torch.randint(0, 2, (N,), generator=g)) % 3; w.role = torch.where(torch.arange(3)[None] == new[:, None], 0, 1 + ((torch.arange(3)[None] - new[:, None]) % 3) // 2); food = new
                target = new if way == 'tells' else (new + 1 + torch.randint(0, 2, (N,), generator=g)) % 3
            else: food = old
            if way not in ('silent', 'allfeed_silent'): said = target; call[:] = True
        on = said >= 0; k = said.clamp(min=0); x = V[WID[k], torch.randint(0, 9, (N,), generator=g)]; heard[i, k] += on.float(); d = (x - mean[i, k]) / heard[i, k].clamp(max=20)[:, None]; mean[i, k] += d * on[:, None]; x = x - (20 * M0 + 60 * mean.mean(1)) / 80; snd = 1.4 * f_.normalize(x, dim=1) * on[:, None]
        w.t = 0 if w.t > 60 else w.t; w.sense(); o = w.o.clone(); look = w.look.clone(); al = w.alive.clone()
        lg, v, _, st = J.beat(p, ev(w.look), ev(w.store), ev(call.float()), ev(snd), ev(felt), st, OP); a = lg.reshape(N, 4).argmax(1); r, e, *_ = w.step(a); felt = J.felt_of(look, e, a, w.savour, al); met = torch.where(e < 3, o[i, e.clamp(max=2)], -1)
        if at: curve.append(round((met == target).float().mean().item(), 2)); came += f_.one_hot(target, 3)[met == target].sum(0); asked += f_.one_hot(target, 3).sum(0); tofood += (met == food).float().sum().item(); toy += (met == 2).float().sum().item(); n_ += N
    print('   by call:', curve); return came, asked, tofood / n_, toy / n_
for way in ('visited', 'tells', 'silent', 'false', 'allfeed', 'allfeed_silent'):
    c, q, f, y = run(way, 12); print(f"{way:15s} went to the thing named {c.sum()/q.sum():.3f} (red {c[0]/q[0]:.2f} blue {c[1]/q[1]:.2f} yellow {c[2]/q[2]:.2f}) | went to what feeds now {f:.3f} | went to yellow {y:.3f}", flush=True)
