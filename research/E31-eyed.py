"""The nursery with a real eye (gate 8, first piece; 12-23 night). Rooms, wholeness and the way of learning are those of flock.py; what changes is how things reach the infant.
Before: every thing came as eight numbers, already cut out. Now: a small picture of the table (picture.py), seen by the founder's own eye (atanor_os/emerge/eye_gpu.py RetinaGPU, newborn=True, unchanged). In one beat the eye takes GLANCES glances.
GIVEN: the retina, its newborn reflexes (short jumps then a correcting one, not back at once, a weak pull to top-heavy places), the number of glances. BLANK at birth: what the seen means, and which of the twelve landing places to look at next (scores come from the brain; learnt from wholeness alone, no pay for new or for looking).
After touching, what it feels carries its own seen look of the thing, not the true numbers.      python eyed.py SLOTS     (same env and queue as flock.py)"""
import os, sys, time, torch
sys.path.insert(0, 'D:/ATANOR-experiments/2026-09-19/developmental-research/atanor_os/emerge')
from torch.nn import functional as F
import flock as N, infant2 as I
from eye_gpu import RetinaGPU
from picture import draw
from flock import DEV, D, A, L, GAM, EYE, ENT, MICRO
K, GL, SZ, E, BOX = 3, int(os.environ.get('GLANCES', 4)), 2, 64, 27 * 256
_make, _fwd, _exam = N.make, N.fwd, N.exam
class Born:
    def __init__(s, sd): s.sd = sd
    def state_dict(s): return s.sd
def born(net, seed):
    sd = _make(net, seed).state_dict(); core = sd['cell.weight_hh_l0'].shape[1]; torch.manual_seed(seed + 5000); C, Li = torch.nn.Conv2d, torch.nn.Linear
    parts = dict(c1=C(27, 16, 5, 2, 2), c2=C(16, 24, 3, 2, 1), f=Li(384, E), xy=Li(2, E, bias=False), ctx=Li(core + 2 + 17 + 8, E), x=Li(E, 3 * E), h=Li(E, 3 * E, bias=False), out=Li(E, K * D), go=Li(E, 12))
    with torch.no_grad(): parts['go'].weight.mul_(.01); parts['go'].bias.zero_()
    return Born({**sd, **{f'eye_{k}.{q}': v.detach().clone() for k, m in parts.items() for q, v in m.named_parameters()}})
N.make = born
lin = N.lin
def seen(p, ret, xy):
    """M x B x 27*256 bytes -> M x B x E: what one glance says"""
    out = []
    for m in range(len(ret)):      # one infant at a time: the grouped form was fifty times slower going back
        x = (ret[m].view(-1, 27, 16, 16).to(torch.bfloat16) / 255 - .5).to(memory_format=torch.channels_last)
        for k in ('c1', 'c2'): w = p[f'eye_{k}.weight'][m].to(x.dtype); x = torch.tanh(F.conv2d(x, w, p[f'eye_{k}.bias'][m].to(x.dtype), 2, w.shape[-1] // 2))
        out.append(x.flatten(1).float())
    return torch.tanh(lin(p, 'eye_f', torch.stack(out)) + lin(p, 'eye_xy', xy * 2 - 1))
def tick(p, x, h):
    r, z, c = lin(p, 'eye_x', x).chunk(3, -1); u, v, w = lin(p, 'eye_h', h).chunk(3, -1); return torch.lerp(torch.tanh(c + torch.sigmoid(r + u) * w), h, torch.sigmoid(z + v))
start = lambda p, c: torch.tanh(lin(p, 'eye_ctx', c))
@torch.no_grad()
def live(net, p, plan, g, hid=False, harm=None, act=False, reset=False):
    M, n = len(plan), sum(plan[0].values()); kinds = sorted({k for q in plan for k in q}); ws, rows = [], []; at = [0] * M
    for k in kinds:
        r = []
        for m, q in enumerate(plan): c = q.get(k, 0); r.append(torch.arange(c) + m * n + at[m]); at[m] += c
        r = torch.cat(r); w = I.WORLDS[k](len(r), g, hid); rows.append(r)
        if harm is not None: w.harm = harm.repeat_interleave(torch.tensor([q.get(k, 0) for q in plan], device=DEV))
        if harm is not None and k in N.HUNGRY: w.drain = w.drain * N.HUNGER
        ws.append(w)
    cut = [len(r) for r in rows]; order = torch.cat(rows).to(DEV); back = order.argsort(); Q = M * n; i = torch.arange(Q, device=DEV); H = p['cell.weight_hh_l0'].shape[2]; h = torch.zeros(M, n, N.HID[net], device=DEV); felt = torch.zeros(Q, D + 2 * A + 1, device=DEV); Z = [[] for _ in range(18)]; V = lambda x: x.view(M, 1, n, *x.shape[1:]); W_ = lambda x: x.view(M, n, *x.shape[1:])
    e = RetinaGPU(Q, 20 * SZ, 60 * SZ, device=DEV, newborn=True, fov_deg=(62., 22.)); every = torch.ones(Q, dtype=torch.bool, device=DEV); clock = 0.; near = []; keep = torch.empty(M, L, n, GL, BOX, dtype=torch.uint8, device=DEV) if act else None      # what was seen is written straight into its place, never held twice
    for beat in range(L):
        for w in ws: w.sense()
        c = lambda k: torch.cat([getattr(w, k) for w in ws])[back]; rest, sound, al = torch.stack([c('store'), c('lamp')], 1), c('sound'), c('alive').float(); true = c('look')
        rgb = draw(true, g, k=SZ).permute(0, 2, 3, 1) * 255; top = e.topheavy(rgb) * e.nb['top_w']; ctx = torch.cat([W_(rest), W_(felt), W_(sound), h[..., :H]], 2); s = start(p, ctx); X, P_, O_, lpg = [], [], [], torch.zeros(Q, device=DEV)
        for j in range(GL):
            clock += .7
            if j:
                base = top.masked_fill((e._now(clock) - e.ior) < e.nb['ior'], -1e4); lg = (lin(p, 'eye_go', s).view(Q, 12) + base).log_softmax(1); pick = torch.multinomial(lg.exp(), 1, generator=g)[:, 0] if act else lg.argmax(1); own = (e.pending < 0).float()      # a correcting jump still owed is the reflex's, not a choice
                lpg += lg[i, pick] * own; e.choose(F.one_hot(pick, 12).float() * 1e3, t=clock, which=every); P_.append(pick); O_.append(torch.cat([base, own[:, None]], 1))
            xy = torch.stack([e.cx, e.cy], 1).clone(); r = (e.look(rgb, t=clock) * 255).round().to(torch.uint8).flatten(1); s = tick(p, seen(p, W_(r), W_(xy)), s); X.append(xy)
            if act: keep[:, beat, :, j] = W_(r)
        look = lin(p, 'eye_out', s).view(Q, K, D); near.append(((torch.stack(X, 1)[:, :, :1] - torch.tensor([1 / 6, .5, 5 / 6], device=DEV)).abs().amin(1) < .1).float().mean()); ob = (look, rest, felt, sound)
        h, lg, v, _ = _fwd(net, p, *map(V, ob), h * 0 if reset else h); lp = lg.reshape(Q, A).log_softmax(1); a = torch.multinomial(lp.exp(), 1, generator=g)[:, 0] if act else lp.argmax(1)
        rw, ef, ok, pr, _ = [torch.cat(x)[back] for x in zip(*[w.step(x) for w, x in zip(ws, a[order].split(cut))])]
        full = (torch.stack(X, 1), torch.stack(P_, 1), torch.stack(O_, 1), ctx.reshape(Q, -1), lpg) if act else ()
        for z, x in zip(Z, (ob[0], rest, felt, sound, a, lp[i, a], v.reshape(Q), rw, al, ok.float(), pr.float(), *full)): z.append(x)
        felt = torch.cat([F.pad(look, (0, 0, 0, 1))[i, ef], EYE[ef], EYE[a], rw[:, None] * 10], 1) * al[:, None]
    N.NEAR = round(float(torch.stack(near).mean()), 2); return [torch.stack([y.view(M, n, *y.shape[1:]) for y in z], 1) for z in Z if z] + ([keep] if act else [])
def learn(net, p, opt, Z, g, epochs=4, parts=4, clip=.2, lam=.95):
    _, rest, felt, sound, a, lp0, V, R, M, _, _, xy, pick, base, ctx, lpg, ret = Z; m_, _, n = a.shape; adv = torch.zeros_like(R); last = nextv = torch.zeros(m_, n, device=DEV); s2 = lambda x: x.sum((1, 2), keepdim=True); lp0 = lp0 + lpg
    for t in reversed(range(L)):
        on = M[:, t + 1] if t + 1 < L else torch.zeros(m_, n, device=DEV); d = R[:, t] * 10 + GAM * nextv * on - V[:, t]; last = d + GAM * lam * last * on; adv[:, t] = last; nextv = V[:, t]
    r_ = adv + V; mu = s2(adv * M) / s2(M); sd = (s2((adv - mu) ** 2 * M) / s2(M)).sqrt(); adv = (adv - mu) / (sd + 1e-6); ks = list(p)
    for _ in range(epochs):
        for qq in torch.randperm(n, generator=g, device=DEV).chunk(parts):
            cnt = M[:, :, qq].sum((1, 2)); G_ = None
            for q in qq.chunk(MICRO):
                u = len(q); m = M[:, :, q]; f = lambda x: (x * m).sum((1, 2)) / cnt; pr = {k: v.detach().requires_grad_() for k, v in p.items()}
                z = seen(pr, ret[:, :, q].flatten(1, 3), xy[:, :, q].flatten(1, 3)).view(m_, L * u, GL, E); s = start(pr, ctx[:, :, q].flatten(1, 2)); gz = 0.
                for j in range(GL):
                    if j: b = base[:, :, q, j - 1].flatten(1, 2); l_ = (lin(pr, 'eye_go', s) + b[..., :12]).log_softmax(2); gz = gz + l_.gather(2, pick[:, :, q, j - 1].flatten(1, 2)[..., None])[..., 0] * b[..., 12]
                    s = tick(pr, z[:, :, j], s)
                look = lin(pr, 'eye_out', s).view(m_, L, u, K, D)
                _, lg, v, fo = _fwd(net, pr, look, rest[:, :, q], felt[:, :, q], sound[:, :, q], torch.zeros(m_, u, N.HID[net], device=DEV)); lp = lg.log_softmax(3); aa = a[:, :, q, None]; k = (lp.gather(3, aa)[..., 0] + gz.view(m_, L, u) - lp0[:, :, q]).exp(); ad = adv[:, :, q]
                loss = -f(torch.min(k * ad, k.clamp(1 - clip, 1 + clip) * ad)) + .5 * f((v - r_[:, :, q]) ** 2) + f((fo.gather(3, aa)[..., 0] - R[:, :, q] * 10) ** 2); G = torch.autograd.grad(loss.sum(), [pr[k] for k in ks], allow_unused=True); G_ = G if G_ is None else [y if x is None else x if y is None else x + y for x, y in zip(G_, G)]
            opt.step(p, dict(zip(ks, G_)))
def exam(net, p, kinds, n=512, seed=880000): r = _exam(net, p, kinds, n, seed); N.say(time.strftime('%H:%M'), 'things looked at', N.NEAR); return r
N.live, N.learn, N.exam = live, learn, exam
if __name__ == '__main__':
    if sys.argv[1] == 'try':
        g = torch.Generator(device=DEV).manual_seed(1); f = N.Flock('corr'); f.add([dict(tag='t', net='corr', seed=q, ups=9, kinds='H', pat=9, every=99, care=1., frm='') for q in (91, 92)]); print('weights', sum(v[0].numel() for v in f.p.values()), 'of them the eye', sum(v[0].numel() for k, v in f.p.items() if k.startswith('eye_'))); torch.cuda.reset_peak_memory_stats()
        for _ in range(1): t = time.time(); harm = torch.ones(2, device=DEV); Z = live('corr', f.p, [j['share'] for j in f.jobs], g, harm=harm, act=True); torch.cuda.synchronize(); b = time.time(); q = {k: v.clone() for k, v in f.p.items()}; learn('corr', f.p, f.opt, Z, g); torch.cuda.synchronize(); print('live', round(b - t, 1), 's learn', round(time.time() - b, 1), 's; looked at', N.NEAR, '; still parts', [k for k in q if torch.equal(q[k], f.p[k])], '; peak GB', round(torch.cuda.max_memory_allocated() / 1e9, 1), flush=True)
        sys.exit()
    torch.cuda.set_per_process_memory_fraction(float(os.environ.get('ROOM', .4)))      # leave the card to the others: spare memory is given back before more is taken
    g = torch.Generator(device=DEV).manual_seed(int(time.time())); fl = {}; idle = 0
    while idle < 6:
        js = N.take(int(sys.argv[1]) - sum(len(f.jobs) for f in fl.values()))
        for net in {j['net'] for j in js}: fl.setdefault(net, N.Flock(net)).add([j for j in js if j['net'] == net]); N.say(time.strftime('%H:%M'), 'START', net, [(j['tag'], j['kinds'], j['seed']) for j in js if j['net'] == net])
        busy = [f for f in fl.values() if f.jobs]; idle = 0 if busy else idle + 1
        for f in busy: f.turn(g)
        if not busy: time.sleep(5)
