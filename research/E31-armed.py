"""An infant with the founder's eye and a company's arm (gate 8, second piece; 12-24). Brain, eye and way of learning are eyed.py's, blank at birth; what changes is the body and the world (body/world.py, body/sight.py).
Acts: five pushes instead of 'touch thing k'. In place of 'which thing I touched and how it looked' it feels: its two joints' angles, whether the hand is on something, its last push, what it gained or lost. How things looked must come from its own eye.
    python armed.py TAG UPDATES SEED [SEED..]      env as eyed.py; EVERY exams; python armed.py try"""
import os, sys, time, json, torch, numpy as np
sys.path.insert(0, 'body')
import eyed as Y, flock as N
from eyed import DEV, D, L, K, GL, BOX, F, RetinaGPU
from world import World
from sight import Sight
MOVE = bool(int(os.environ.get('MOVE', 0)))      # MOVE=1: the second world, a touched thing changes places with another
WORTH = [float(x) for x in os.environ.get('WORTH', '.03/.15/.1').split('/')]      # hunger a beat / food / hurt. .02/.25/.06 from 12-24 03:50: at the old values even a hand that knew everything starved in the second world
FROM = [x for x in os.environ.get('FROM', '').split(',') if x]      # one a seed: '-' blank at birth, or a brain that learnt to see among pictures; the wires to the pushes are blank in both
P5 = 5; ONE = torch.eye(P5, device=DEV); LINES = open('body/world.py', encoding='utf8').read(); _born, _full = Y.born, None
def born(net, seed):
    sd = _born(net, seed).state_dict(); torch.manual_seed(seed + 9000); w = sd['act.2.weight'].shape[1]; a, b = torch.nn.Linear(w, 2 * P5), torch.nn.Linear(2 * K, 2 * P5, bias=False)
    with torch.no_grad(): a.weight.mul_(float(sd['act.2.weight'].std() / a.weight.std())); a.bias.zero_(); b.weight.mul_(.1)
    return Y.Born({**sd, 'act.2.weight': a.weight.detach(), 'act.2.bias': a.bias.detach(), 'arm_mix.weight': b.weight.detach()})
def fwd(net, p, look, rest, felt, sound, h):
    """flock.fwd (corr) with five pushes: what is made of the three looks is mixed into the pushes by learnt wires, no push belongs to any look"""
    M, T, n = look.shape[:3]; H = p['cell.weight_hh_l0'].shape[2]; x = torch.cat([look.flatten(3), sound, rest, felt], 3); lin = N.lin
    y = torch.stack([torch.gru(x[m], h[m:m + 1, :, :H].contiguous(), [p[f'cell.{q}_l0'][m] for q in ('weight_ih', 'weight_hh', 'bias_ih', 'bias_hh')], True, 1, 0., torch.is_grad_enabled(), False, False)[0] for m in range(M)])
    z = lin(p, 'see', look) + p['where'][:, None, None] + lin(p, 'ctx', torch.cat([y, sound], 3))[:, :, :, None]; P, Q = p['look.weight'].shape[1], p['post.weight'].shape[1]; pre = torch.tanh(lin(p, 'pre', torch.cat([y, x], 3))) / P ** .5; g, keep = lin(p, 'gate', y).sigmoid().unbind(3); post = torch.tanh(lin(p, 'post', y)); key = lin(p, 'look', look)
    f = lambda v: v.transpose(1, 2).reshape(M * n, T, *v.shape[3:]); S, q = N.corr(h[..., H:].reshape(M * n, Q, P), f(keep), f(g), f(post), f(pre), f(key)); q = q.view(M, n, T, K, Q).transpose(1, 2); c = torch.cat([y[:, -1], S.reshape(M, n, Q * P)], 2)
    z = lin(p, 'thing.1', torch.tanh(z + lin(p, 'read', q))); o = (lin(p, 'act.2', torch.tanh(lin(p, 'act.0', y))) + lin(p, 'arm_mix', z.flatten(3))).view(M, T, n, P5, 2); return c, N.firm(o[..., 0]), lin(p, 'val', y)[..., 0], o[..., 1]
Y._fwd = fwd; SIGHT = None
DRAWN = int(os.environ.get('DRAWN', 0))      # DRAWN=1 (12-24 05:55): the eye's twelve landing places are no longer fixed dots of the picture: each slides to the middle of whatever stands out near it (as living eyes land on the middle of a thing). Which place to go to is still its own choice; nothing says what is good. 0 = as before
class Drawn(RetinaGPU):
    @torch.no_grad()
    def drawn(s, rgb):
        x = rgb.float() / 255; out = (x - x.flatten(1, 2).median(1).values[:, None, None]).square().sum(3).sqrt(); out = (out - .12).clamp(min=0); U, V = torch.arange(s.W, device=s.dev) + .5, torch.arange(s.H, device=s.dev) + .5; c = s.cand * torch.tensor([s.W, s.H], device=s.dev, dtype=torch.float32); c = c[None].expand(s.n, -1, -1).clone()
        for wx, wy in ((13., 8.), (9., 7.), (6., 6.), (6., 6.)):      # row and column weights apart: the same sums, a thousandth of the room
            gx, gy = (-(U - c[..., :1]).square() / (2 * wx * wx)).exp(), (-(V - c[..., 1:]).square() / (2 * wy * wy)).exp(); rows = torch.bmm(gy, out); w = rows * gx; t = w.sum(2, keepdim=True); m = torch.stack([(w * U).sum(2), (torch.bmm(gx, out.transpose(1, 2)) * gy * V).sum(2)], 2) / t.clamp(min=1e-6); c = torch.where(t > .5, m, c)
        s.place = c / torch.tensor([s.W, s.H], device=s.dev, dtype=torch.float32)
    @torch.no_grad()
    def topheavy(s, rgb): s.drawn(rgb); return super().topheavy(rgb)
    @torch.no_grad()
    def choose(s, scores, rgb=None, t=None, span=1., which=None):
        x0, y0, owed = s.cx.clone(), s.cy.clone(), s.pending >= 0; k = super().choose(scores, rgb, t, span, which); go = k >= 0; q = s.place[torch.arange(s.n, device=s.dev), k.clamp(min=0)]; f = torch.where(owed, 1., s.nb['hypo']); s.cx = torch.where(go, x0 + f * (q[:, 0] - x0), s.cx); s.cy = torch.where(go, y0 + f * (q[:, 1] - y0), s.cy); s._clamp(); return k
if DRAWN: RetinaGPU = Drawn
@torch.no_grad()
def live(net, p, n, g, seed, care=1., act=False, reset=False, shut=False, others=False, strong=(.8, 1.2), flip=False, film=None):
    global SIGHT; SIGHT = SIGHT or Sight(DEV); M = len(next(iter(p.values()))); Q = M * n; w = World(Q, seed, strong, flip, threads=min(14, Q), drain=WORTH[0] * care, gain=WORTH[1], hurt=WORTH[2] * care, move=MOVE); i = torch.arange(Q, device=DEV); H = p['cell.weight_hh_l0'].shape[2]; h = torch.zeros(M, n, N.HID[net], device=DEV); felt = torch.zeros(Q, 17, device=DEV); Z = [[] for _ in range(18)]
    gl = torch.Generator(device=DEV).manual_seed(seed + 1); true = F.normalize(torch.randn(Q, 3, D, generator=gl, device=DEV), dim=2); W_ = lambda x: x.view(M, n, *x.shape[1:]); V = lambda x: x.view(M, 1, n, *x.shape[1:]); T_ = lambda a: torch.tensor(a, dtype=torch.float32, device=DEV)
    e = RetinaGPU(Q, 40, 120, device=DEV, newborn=True, fov_deg=(62., 22.)); every = torch.ones(Q, dtype=torch.bool, device=DEV); clock = 0.; near = []; keep = torch.empty(M, L, n, GL, BOX, dtype=torch.uint8, device=DEV) if act else None; count = torch.zeros(Q, 2, device=DEV); sound = torch.zeros(Q, 8, device=DEV); xyz = T_(w.things()); u = (xyz - SIGHT.cam) @ SIGHT.ax; spot = torch.stack([.5 - SIGHT.f * u[..., 0] / u[..., 2] / 120, .5 + SIGHT.f * u[..., 1] / u[..., 2] / 40], 2)
    for beat in range(L):
        ang = T_(w.arm()); al = T_(w.alive); rest = torch.stack([T_(w.store), torch.zeros(Q, device=DEV)], 1); rgb = SIGHT(true, T_(w.things()), ang[:, 0], ang[:, 1], gl); rgb = rgb * 0 + 128 if shut else rgb.roll(1, 0) if others else rgb
        felt[:, :5] = torch.cat([ang.sin(), ang.cos(), T_(w.on >= 0)[:, None]], 1); felt = felt * al[:, None]; top = e.topheavy(rgb) * e.nb['top_w']; ctx = torch.cat([W_(rest), W_(felt), W_(sound), h[..., :H]], 2); s = Y.start(p, ctx); X, P_, O_, lpg = [], [], [], torch.zeros(Q, device=DEV)
        for j in range(GL):
            clock += .7
            if j:
                base = top.masked_fill((e._now(clock) - e.ior) < e.nb['ior'], -1e4); lg = (N.lin(p, 'eye_go', s).view(Q, 12) + base).log_softmax(1); pick = torch.multinomial(lg.exp(), 1, generator=g)[:, 0] if act else lg.argmax(1); own = (e.pending < 0).float()
                lpg += lg[i, pick] * own; e.choose(F.one_hot(pick, 12).float() * 1e3, t=clock, which=every); P_.append(pick); O_.append(torch.cat([base, own[:, None]], 1))
            xy = torch.stack([e.cx, e.cy], 1).clone(); r = (e.look(rgb, t=clock) * 255).round().clamp(0, 255).to(torch.uint8).flatten(1); s = Y.tick(p, Y.seen(p, W_(r), W_(xy)), s); X.append(xy)
            if act: keep[:, beat, :, j] = W_(r)
        raw = N.lin(p, 'eye_out', s)
        if Y.LOUD and act and beat == 0 and n > 1:      # one life alone has no spread to measure
            mid = raw.mean(1); var = raw.var(1) + 1e-6; new = (p['eyeA_mid'] == 0).all(1, keepdim=True).float(); p['eyeA_mid'], p['eyeA_var'] = torch.lerp(p['eyeA_mid'], mid, new), torch.lerp(p['eyeA_var'], var, new)
        look = Y.heard(p, raw).view(Q, K, D); near.append(((torch.stack(X, 1)[:, :, None] - spot[:, None]).abs() * T_([120, 40]) < 8).all(3).any(2).float().mean()); ob = (look, rest, felt, sound); h, lg, v, _ = fwd(net, p, *map(V, ob), h * 0 if reset else h); lp = lg.reshape(Q, P5).log_softmax(1); a = torch.multinomial(lp.exp(), 1, generator=g)[:, 0] if act else lp.argmax(1)
        if film is not None: film.append(dict(z=w.z[0].copy(), rgb=rgb[0].cpu(), xy=torch.stack(X, 1)[0].cpu(), store=float(w.store[0]), alive=bool(w.alive[0]), a=int(a[0]), food=int(w.food[0]), look=true[0].cpu(), g0=w.goal[0].copy()))
        rw, hit = w.step(a.cpu().numpy()); film is None or film[-1].update(g1=w.goal[0].copy(), hit=int(hit[0])); rw, hit = T_(rw), torch.tensor(hit, device=DEV); ok = hit == torch.tensor(w.food, device=DEV); count[:, 0] += ok; count[:, 1] += (hit >= 0) & ~ok
        full = (torch.stack(X, 1), torch.stack(P_, 1), torch.stack(O_, 1), ctx.reshape(Q, -1), lpg) if act else ()
        for z, x in zip(Z, (look, rest, felt, sound, a, lp[i, a], v.reshape(Q), rw, al, ok.float(), (hit >= 0).float(), *full)): z.append(x)
        felt = torch.zeros(Q, 17, device=DEV); felt[:, 5:10] = ONE[a]; felt[:, 16] = rw * 10
    N.NEAR = round(float(torch.stack(near).mean()), 2); live.count = count.view(M, n, 2); live.alive = W_(T_(w.alive)); return [torch.stack([y.view(M, n, *y.shape[1:]) for y in z], 1) for z in Z if z] + ([keep] if act else [])
def exam(net, p, n=256, seed=880000):
    M = len(next(iter(p.values()))); out = [{} for _ in range(M)]
    for name, kw in dict(sees={}, shut=dict(shut=True), others=dict(others=True), forgets=dict(reset=True), weak=dict(strong=(.55, .65)), strong=dict(strong=(1.4, 1.5))).items():
        live(net, p, n, None, seed, **kw); c = live.count; near = N.NEAR
        for m in range(M): out[m][name] = dict(food=round(float(c[m, :, 0].mean()), 2), other=round(float(c[m, :, 1].mean()), 2), right=round(float(c[m, :, 0].sum() / c[m].sum().clamp(min=1)), 3), alive=round(float(live.alive[m].mean()), 2), near=near)
    return out
if __name__ == '__main__':
    torch.cuda.set_per_process_memory_fraction(float(os.environ.get('ROOM', .32))); net = 'corr'; test = sys.argv[1] == 'try'; tag, ups, seeds = ('t', 1, [91]) if test else (sys.argv[1], int(sys.argv[2]), [int(x) for x in sys.argv[3:]]); every, care0 = int(os.environ.get('EVERY', 30)), float(os.environ.get('CARE', .3)); n = N.B
    sd = [born(net, q).state_dict() for q in seeds]
    for q, f in zip(sd, FROM):
        if f != '-': old = torch.load(f'out/keep/{f}.pt', weights_only=True, map_location='cpu'); q.update({k: old[k].to(v) if 'eyeA' not in k else v * 0 for k, v in q.items() if k in old and not k.startswith('act.2')}); print('from', f, 'blank:', [k for k in q if k not in old or k.startswith('act.2') or 'eyeA' in k], flush=True)
    p = {k: torch.stack([q[k] for q in sd]).to(DEV) for k in sd[0] if k != 'eye'}; opt = N.Adam(p); g = torch.Generator(device=DEV).manual_seed(int(time.time())); H = []; print('weights', sum(v[0].numel() for v in p.values()), 'eye', sum(v[0].numel() for k, v in p.items() if k.startswith('eye_')), flush=True)
    for u in range(1, ups + 1):
        care = min(1., care0 + (1 - care0) * u / 120); t = time.time(); Z = live(net, p, n, g, int(torch.randint(1 << 30, (1,), generator=g, device=DEV)), care, act=True); b = time.time(); c = live.count.mean(1); q0 = {k: v.clone() for k, v in p.items()} if test else 0; Y.learn(net, p, opt, Z, g); torch.cuda.synchronize(); del Z
        if u % 10 == 0 or test: print(time.strftime('%H:%M'), tag, 'u', u, 'while learning: food, other', [[round(float(x), 1) for x in y] for y in c], 'alive', [round(float(x), 2) for x in live.alive.mean(1)], 'looked at things', N.NEAR, f'live {b - t:.0f} s learn {time.time() - b:.0f} s', flush=True)
        if test: print('parts that did not move', [k for k in q0 if torch.equal(q0[k], p[k])], 'peak GB', round(torch.cuda.max_memory_allocated() / 1e9, 1))
        if u % every == 0 or u == ups:
            for m, e in enumerate(exam(net, p, 128 if test else 256)): H.append(dict(u=u, seed=seeds[m], **e)); print(time.strftime('%H:%M'), 'EXAM', tag, seeds[m], u, f'{u * n / 1e6:.2f}M', *(f"| {k} food {x['food']} right {x['right']:.2f} alive {x['alive']:.2f}" for k, x in e.items()), flush=True); test or torch.save({k: v[m].clone().cpu() for k, v in p.items()}, f'out/arm{tag}_{seeds[m]}.pt')
            test or open(f'out/arm{tag}.json', 'w').write(json.dumps(H)); torch.cuda.empty_cache()
