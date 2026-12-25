"""Many infants reared side by side in one pass: every one with its own weights, own lives, own age, own rooms. Same rooms, same learning as infant2/infant3.
jobs come from flock.txt, one a line:  TAG NET SEED UPDATES KINDS [PATIENCE]     python flock.py SLOTS        results: out/inf{TAG}_{KINDS}_{SEED}.pt/.json, trial/flock.log"""
import os, sys, time, json
import torch
from torch.nn import functional as F
import infant2 as I, infant3 as X, rooms3, roomsE, rooms4, roomsQ, roomsK, roomsV, roomsW, roomsW2, roomsX, drawrooms, roomsS
from infant2 import DEV, K, D, A, W, L, OUT, GAM, CARE, FLOOR
B, LR, ENT = int(os.environ.get('LIVES', 8184)), float(os.environ.get('LR', 5e-4)), I.ENT
__import__('warnings').filterwarnings('ignore')
def make(net, seed):
    torch.manual_seed(seed)
    return X.PLAIN() if net == 'gru' else X.Hebb() if net in ('hebb', 'corr', 'unit') else X.Hebb(256, 40, 24)
@torch.jit.script
def gru(x, w, b, h):
    out = []
    for t in range(x.shape[0]):
        r, z, c = x[t].chunk(3, 2); p, q, s = torch.baddbmm(b, h, w).chunk(3, 2); r = torch.sigmoid(r + p); z = torch.sigmoid(z + q); h = torch.lerp(torch.tanh(c + r * s), h, z); out.append(h)
    return torch.stack(out)
@torch.jit.script
def corr(S, keep, g, post, pre, key):
    """NET=corr (E31, 12-23 15:30): the hebb sheet, but a synapse writes only what it does not already say: S <- keep S + 2 g (post - S pre) pre. No new weights, no new signal to the being.   S n x Q x P; keep, g n x T; post n x T x Q; pre n x T x P; key n x T x K x P"""
    out = []
    for t in range(pre.shape[1]):
        r = pre[:, t].unsqueeze(1); e = (post[:, t].unsqueeze(2) - torch.bmm(S, r.transpose(1, 2))) * (2 * g[:, t])[:, None, None]
        S = torch.baddbmm(S * (keep[:, t][:, None, None] if keep.dim() == 2 else keep[:, t][:, :, None]), e, r); out.append(torch.bmm(key[:, t], S.transpose(1, 2)))
    return S, torch.stack(out, 1)
def lin(p, k, x):
    s = x.shape; y = torch.bmm(x.reshape(s[0], -1, s[-1]), p[k + '.weight'].transpose(1, 2)); b = p.get(k + '.bias'); return (y if b is None else y + b[:, None]).view(*s[:-1], -1)
SPREAD = float(os.environ.get('SPREAD', 0))      # SPREAD=b (12-24 06:15, net corr only): the rows of the memory sheet are born to fade at different speeds: row 0 as before, the last row's keep is b higher before the squash (b=6: half gone after 16 beats .. after some thousands). No new weight, no new signal. 0 = as before
FIRM = float(os.environ.get('FIRM', 0))   # FIRM=R (12-23): the four wishes to act share one bounded strength (divisive normalisation, as in living nerve sheets): turned as freely as before, never longer than R. When wholly sure of one act, each other keeps about exp(-1.15 R). 0 = off, as before
FALL = float(os.environ.get('FALL', 0))   # FALL=c (12-23 22:40): no wish falls further than c behind the strongest one; wishes close together are left as they are (FIRM pressed them together fivefold). Wholly sure of one act, each other keeps about exp(-c). 0 = off
CELLS, ON, ROWS = int(os.environ.get('CELLS', 0)), int(os.environ.get('ON', 8)), 4      # CELLS=256 (12-24 07:25, net corr only): a second memory sheet, 4 rows wide, whose key is the look of a thing spread over many cells by wiring fixed at birth, only the ON strongest speaking (as the fly's mushroom body and the dentate gyrus keep like things apart). Written under the look of what was just touched, by the same error-mending rule; what to write, when, how fast it fades and how to use it are learnt. Told: that looks are filed apart. Not told: what is good. 0 = as before
if CELLS: WIRE = torch.randn(CELLS, D, generator=torch.Generator().manual_seed(77)).to(DEV)
@torch.no_grad()
def cells(x): z = x @ WIRE.T; t = z.topk(ON, -1).values; z = (z >= t[..., -1:]) * z.clamp(min=0); return F.normalize(z, dim=-1) * (x.square().sum(-1, keepdim=True) > 1e-6)
def grown(sd, seed=0):      # the second sheet's wires, added to a brain that has none
    g = torch.Generator().manual_seed(5000 + seed); H = sd['cell.weight_hh_l0'].shape[1]; R = lambda a, b, k: torch.randn(a, b, generator=g) * k
    return {**sd, 'post2.weight': R(ROWS, H, H ** -.5), 'post2.bias': torch.zeros(ROWS), 'gate2.weight': R(2, H, .1 * H ** -.5), 'gate2.bias': torch.tensor([0., 6.]), 'read2.weight': R(128, ROWS, .1 * ROWS ** -.5)}
def firm(l):
    if FALL: d = l.amax(-1, keepdim=True) - l; return -d / (1 + (d / FALL) ** 2).sqrt()
    if not FIRM: return l
    l = l - l.mean(-1, keepdim=True); return l / (1 + (l * l).sum(-1, keepdim=True) / FIRM ** 2).sqrt()
def fwd(net, p, look, rest, felt, sound, h):
    """M x T x n x ..;  h M x n x hid"""
    M, T, n = look.shape[:3]; H = p['cell.weight_hh_l0'].shape[2]; x = torch.cat([look.flatten(3), sound, rest, felt], 3)
    if T == 1: xw = (torch.bmm(x.flatten(1, 2), p['cell.weight_ih_l0'].transpose(1, 2)) + p['cell.bias_ih_l0'][:, None]).view(M, T, n, 3 * H).transpose(0, 1); y = gru(xw, p['cell.weight_hh_l0'].transpose(1, 2), p['cell.bias_hh_l0'][:, None], h[..., :H]).transpose(0, 1)
    else: y = torch.stack([torch.gru(x[m], h[m:m + 1, :, :H].contiguous(), [p[f'cell.{q}_l0'][m] for q in ('weight_ih', 'weight_hh', 'bias_ih', 'bias_hh')], True, 1, 0., torch.is_grad_enabled(), False, False)[0] for m in range(M)])
    c = y[:, -1]
    z = lin(p, 'see', look) + p['where'][:, None, None] + lin(p, 'ctx', torch.cat([y, sound], 3))[:, :, :, None]
    if net != 'gru':
        P, Q = p['look.weight'].shape[1], p['post.weight'].shape[1]; pre = torch.tanh(lin(p, 'pre', torch.cat([y, x], 3))) / P ** .5; g, keep = lin(p, 'gate', y).unbind(3); g = g.sigmoid(); keep = keep.sigmoid() if not SPREAD else (keep[..., None] + torch.linspace(0, SPREAD, Q, device=y.device)).sigmoid(); post = torch.tanh(lin(p, 'post', y)) * (1 if net in ('corr', 'unit') else g[..., None] * 2); key = lin(p, 'look', look)
        if net == 'unit': pre = F.normalize(pre, dim=3); g = g * .5      # NET=unit (E31, 12-23 16:00): corr, with what is written on at length one, so the gate alone sets the share of the error put right at once, 0 to 1
        if net in ('corr', 'unit'):
            f = lambda v: v.transpose(1, 2).reshape(M * n, T, *v.shape[3:]); S, q = corr(h[..., H:H + Q * P].reshape(M * n, Q, P), f(keep), f(g), f(post), f(pre), f(key)); q = q.view(M, n, T, K, Q).transpose(1, 2); c = torch.cat([c, S.reshape(M, n, Q * P)], 2)
            if CELLS and net == 'corr':
                g2, k2 = lin(p, 'gate2', y).sigmoid().unbind(3); S2, q2 = corr(h[..., H + Q * P:].reshape(M * n, ROWS, CELLS), f(k2), f(g2) * .5, f(torch.tanh(lin(p, 'post2', y))), f(cells(felt[..., :D])), f(cells(look))); c = torch.cat([c, S2.reshape(M, n, ROWS * CELLS)], 2); z = z + lin(p, 'read2', q2.view(M, n, T, K, ROWS).transpose(1, 2))
        elif T == 1: S = h[..., H:].view(M * n, Q, P) * keep[:, 0].reshape(M * n, 1, 1) + post[:, 0].reshape(M * n, Q, 1) * pre[:, 0].reshape(M * n, 1, P); q = (key[:, 0].reshape(M * n, K, P) @ S.transpose(1, 2)).view(M, 1, n, K, Q); c = torch.cat([c, S.view(M, n, Q * P)], 2)
        else:
            c0 = keep.clamp(min=1e-6).log().cumsum(1).transpose(1, 2).reshape(M * n, T); dec = (c0[:, :, None] - c0[:, None]).clamp(max=0).exp().tril(); f = lambda v: v.transpose(1, 2).reshape(M * n, *v.shape[1:2], *v.shape[3:])
            a = (f(key).flatten(1, 2) @ f(pre).transpose(1, 2)).view(M * n, T, K, T) * dec[:, :, None]; q = (a.flatten(1, 2) @ f(post)).view(M, n, T, K, Q).transpose(1, 2)
        z = z + lin(p, 'read', q)
    z = lin(p, 'thing.1', torch.tanh(z)); o = lin(p, 'act.2', torch.tanh(lin(p, 'act.0', y))).view(M, T, n, A, 2) + F.pad(z, (0, 0, 0, 1)); return c, firm(o[..., 0]), lin(p, 'val', y)[..., 0], o[..., 1]
QUEUE = os.environ.get('QUEUE', 'flock.txt')
HID = dict(gru=192, hebb=176 + 24 * 12, corr=176 + 24 * 12, unit=176 + 24 * 12, big=256 + 40 * 24); HID['corr'] += ROWS * CELLS; EYE = torch.eye(A, device=DEV)
@torch.no_grad()
def live(net, p, plan, g, hid=False, harm=None, act=False, reset=False):
    """plan: for every infant a dict kind -> lives (every infant the same total). Returns the lives' record, M x T x n."""
    M, n = len(plan), sum(plan[0].values()); kinds = sorted({k for q in plan for k in q}); ws, rows = [], []; at = [0] * M
    for k in kinds:
        r = []
        for m, q in enumerate(plan): c = q.get(k, 0); r.append(torch.arange(c) + m * n + at[m]); at[m] += c
        r = torch.cat(r); w = I.WORLDS[k](len(r), g, hid); rows.append(r)
        if harm is not None: w.harm = harm.repeat_interleave(torch.tensor([q.get(k, 0) for q in plan], device=DEV))
        if harm is not None and k in HUNGRY: w.drain = w.drain * HUNGER      # rearing only: how hungry these rooms are; exams keep the old hunger
        ws.append(w)
    cut = [len(r) for r in rows]; order = torch.cat(rows).to(DEV); back = order.argsort(); N = M * n; i = torch.arange(N, device=DEV); h = torch.zeros(M, n, HID[net], device=DEV); felt = torch.zeros(N, D + 2 * A + 1, device=DEV); Z = [[] for _ in range(11)]; V = lambda x: x.view(M, 1, n, *x.shape[1:])
    for _ in range(L):
        for w in ws: w.sense()
        c = lambda k: torch.cat([getattr(w, k) for w in ws])[back]; ob = (c('look'), torch.stack([c('store'), c('lamp')], 1), felt, c('sound')); al = c('alive').float()
        h, lg, v, _ = fwd(net, p, *map(V, ob), h * 0 if reset else h); lp = lg.reshape(N, A).log_softmax(1); a = torch.multinomial(lp.exp(), 1, generator=g)[:, 0] if act else lp.argmax(1)
        rw, e, ok, pr, _ = [torch.cat(x)[back] for x in zip(*[w.step(x) for w, x in zip(ws, a[order].split(cut))])]
        for z, x in zip(Z, (*ob, a, lp[i, a], v.reshape(N), rw, al, ok.float(), pr.float())): z.append(x)
        felt = torch.cat([F.pad(ob[0], (0, 0, 0, 1))[i, e], EYE[e], EYE[a], rw[:, None] * 10], 1) * al[:, None]
    return [torch.stack([y.view(M, n, *y.shape[1:]) for y in z], 1) for z in Z]
SNAP = os.environ.get('SNAP', '') == '1'      # keep the brain of every exam, so that a room can be read later by any ruler
HUNGRY, HUNGER = os.environ.get('HUNGRY', ''), float(os.environ.get('HUNGER', 1))
FLOOR.update({x[0]: float(x[1:]) for x in os.environ.get('BARS', '').split()})      # BARS='A.61': pass line = this + .15 (E31, 12-23 12:30: A's line .76)
SPLIT = bool(int(os.environ.get('SPLIT', 0))); MICRO, FOCUS = int(os.environ.get('MICRO', 1)), os.environ.get('FOCUS', '')
def learn(net, p, opt, Z, g, epochs=4, parts=4, clip=.2, lam=.95):
    look, rest, felt, sound, a, lp0, V, R, M, _, _ = Z; m_, _, n = a.shape; adv = torch.zeros_like(R); last = nextv = torch.zeros(m_, n, device=DEV); s2 = lambda x: x.sum((1, 2), keepdim=True)
    for t in reversed(range(L)):
        on = M[:, t + 1] if t + 1 < L else torch.zeros(m_, n, device=DEV); d = R[:, t] * 10 + GAM * nextv * on - V[:, t]; last = d + GAM * lam * last * on; adv[:, t] = last; nextv = V[:, t]
    ret = adv + V; mu = s2(adv * M) / s2(M); sd = (s2((adv - mu) ** 2 * M) / s2(M)).sqrt(); adv = (adv - mu) / (sd + 1e-6); ks = list(p)
    for _ in range(epochs):
        for qq in torch.randperm(n, generator=g, device=DEV).chunk(parts):
            cnt = M[:, :, qq].sum((1, 2)); G_ = H_ = None
            for q in qq.chunk(MICRO):      # one step from the whole part, its push added up in MICRO pieces (memory only)
                m = M[:, :, q]; f = lambda x: (x * m).sum((1, 2)) / cnt; pr = {k: v.detach().requires_grad_() for k, v in p.items()}
                _, lg, v, fo = fwd(net, pr, look[:, :, q], rest[:, :, q], felt[:, :, q], sound[:, :, q], torch.zeros(m_, len(q), HID[net], device=DEV)); lp = lg.log_softmax(3); aa = a[:, :, q, None]; k = (lp.gather(3, aa)[..., 0] - lp0[:, :, q]).exp(); ad = adv[:, :, q]
                act = -f(torch.min(k * ad, k.clamp(1 - clip, 1 + clip) * ad)) - ENT * f(-(lp.exp() * lp).sum(3)); know = .5 * f((v - ret[:, :, q]) ** 2) + f((fo.gather(3, aa)[..., 0] - R[:, :, q] * 10) ** 2); loss = act if SPLIT else act + know; plus = lambda o, n_: n_ if o is None else [y if x is None else x if y is None else x + y for x, y in zip(o, n_)]
                G_ = plus(G_, torch.autograd.grad(loss.sum(), [pr[k] for k in ks], allow_unused=True, retain_graph=SPLIT))
                if SPLIT: H_ = plus(H_, torch.autograd.grad(know.sum(), [pr[k] for k in ks], allow_unused=True))
            opt.step(p, dict(zip(ks, G_)))
            if SPLIT: opt.step(p, dict(zip(ks, H_)), part='#')
class Adam:
    """each infant its own: own step count, own clipping"""
    def __init__(s, p): z = lambda: {q + k: torch.zeros_like(v) for q in (('', '#') if SPLIT else ('',)) for k, v in p.items()}; s.m, s.v = z(), z(); s.t = torch.zeros(len(next(iter(p.values()))), device=DEV)
    @torch.no_grad()
    def step(s, p, g, b1=.9, b2=.999, part=''):      # SPLIT=1: learning to choose and learning to foresee keep their own running size of push, each step 1/sqrt 2 long, so one cannot drown the other
        s.t += part == ''; lr = LR * (.5 ** .5 if SPLIT else 1.); nrm = sum(x.flatten(1).square().sum(1) for x in g.values() if x is not None).sqrt(); sc = (1. / (nrm + 1e-6)).clamp(max=1.); E = lambda q, x: q.view(-1, *[1] * (x.dim() - 1))
        for k, x in g.items():
            if x is None: continue
            x = x * E(sc, x); q = part + k; s.m[q].lerp_(x, 1 - b1); s.v[q].mul_(b2).addcmul_(x, x, value=1 - b2); p[k] = p[k] - lr * (s.m[q] / E(1 - b1 ** s.t, x)) / ((s.v[q] / E(1 - b2 ** s.t, x)).sqrt() + 1e-8)
@torch.no_grad()
def exam(net, p, kinds, n=2048, seed=880000):
    """every infant in every room of kinds"""
    M = len(next(iter(p.values()))); outs = [{} for _ in range(M)]
    for name, hid, reset, say in (('met', False, False, 'true'), ('hidden', True, False, 'true'), ('hidden_wiped', True, True, 'true'), ('hidden_silent', True, False, 'silent'), ('hidden_swapped', True, False, 'swapped'), ('hidden_fed', True, False, 'true'), ('hidden_fed_wiped', True, True, 'true')):
        ks = [k for k in kinds if k == 'H'] if 'silent' in name or 'swapped' in name else sorted(kinds)
        for o in outs: o[name], o[name + '_alive'], o[name + '_touch'] = {}, {}, {}
        if not ks: continue
        I.Base.floor = .2 if 'fed' in name else 0.; I.WH.say = say; g = torch.Generator(device=DEV).manual_seed(seed); Z = live(net, p, [{k: n for k in ks}] * M, g, hid, reset=reset); I.Base.floor = 0.; I.WH.say = 'true'
        for j, k in enumerate(ks):
            c = slice(j * n, j * n + n); a, al, ok, pr = (Z[q][:, :, c] for q in (4, 8, 9, 10)); tot = pr.sum((1, 2)).clamp(min=1); r = (ok * pr).sum((1, 2)) / tot; v = al[:, -1].mean(1); to = ((a < K) * pr).sum((1, 2)) / tot
            for m in range(M): outs[m][name][k], outs[m][name + '_alive'][k], outs[m][name + '_touch'][k] = round(float(r[m]), 3), round(float(v[m]), 2), round(float(to[m]), 3)
    return outs
def gap(e, k): return e['hidden_fed'][k] - max(e['hidden_fed_wiped'][k], FLOOR.get(k, 0)) if k != 'H' else e['hidden']['H'] - max(e['hidden_silent']['H'], e['hidden_swapped']['H'])
def say(*x):
    s = ' '.join(map(str, x)); print(s, flush=True); open('trial/' + QUEUE[:-4] + '.log', 'a').write(s + '\n')
def shares(kinds, G, FOCUS=None):
    FOCUS = globals()['FOCUS'] if FOCUS is None else FOCUS
    z = {k: 1 / (.1 + max(0., min(.4, G.get(k, 0)))) for k in kinds}
    if FOCUS and FOCUS[0] in kinds and len(kinds) > 1: z[FOCUS[0]] = 0.; z[FOCUS[0]] = sum(z.values()) * float(FOCUS[1:]) / (1 - float(FOCUS[1:]))      # FOCUS='G.5': half of all lives in room G, the rest shared as before
    t = sum(z.values()); q = {k: int(B * v / t) for k, v in z.items()}; q[kinds[0]] += B - sum(q.values()); return q
SEASON = int(os.environ.get('SEASON', 0))
def season(j):
    """SEASON=74: half of an infant's lives go to one room for 74 updates, the rest to all others as before; then the next room it has not passed, the one longest without a season (the weakest first when equal). Set by the nursery from exam scores, nothing of it is told to the infant."""
    G, f = j['G'][-1], j.get('focus'); had = j.setdefault('had', {})
    if f and j['u'] - j['since'] < SEASON: return f + '.5'
    todo = [k for k in j['kinds'] if G.get(k, 0) < .15 and k != f] or [k for k in j['kinds'] if G.get(k, 0) < .15]
    if not todo: j['focus'] = None; return ''
    f = min(todo, key=lambda k: (had.get(k, -1), G.get(k, 0))); had[f] = j['u']; j['focus'], j['since'] = f, j['u']; say(time.strftime('%H:%M'), 'SEASON', j['tag'], j['seed'], j['u'], f); return f + '.5'
SHELTER = float(os.environ.get('SHELTER', 0))
def harm_of(j):
    """SHELTER=.54 (with SEASON): each season opens with a new shelter, harm rising from none to whole over that many million lives"""
    if SHELTER and j.get('focus'): return min(1., (j['u'] - j['since']) * B / 1e6 / SHELTER)
    return min(1., j['u'] * B / 1e6 / j['care']) if j['care'] else 1.
class Flock:
    def __init__(s, net):
        s.net, s.jobs, s.p, s.opt = net, [], None, None; deaf = [k for k in ('SPLIT', 'ENT', 'SPREAD', 'CELLS') if k in os.environ]      # nets from other files copy learn() without these switches: better to stop than to rear something else than was asked (audit of 24 December)
        assert net in ('gru', 'hebb', 'corr', 'unit', 'big') or not deaf, f'net {net} does not know the switches {deaf}'
    def add(s, js):
        sd = [torch.load(f"out/{j['frm'].split(':')[0]}.pt", weights_only=True) if j['frm'] else make(s.net, j['seed']).state_dict() for j in js]; new = {k: torch.stack([q[k] for q in sd]).to(DEV) for k in sd[0] if k != 'eye'}; o = Adam(new)
        if s.p is None or not s.jobs: s.p, s.opt = new, o
        else:
            s.p = {k: torch.cat([s.p[k], new[k]]) for k in new}; s.opt.t = torch.cat([s.opt.t, o.t])
            for q in 'mv': setattr(s.opt, q, {k: torch.cat([getattr(s.opt, q)[k], getattr(o, q)[k]]) for k in getattr(o, q)})
        for j in js: j.update(u=int(j['frm'].split(':')[1]) if j['frm'] else 0, H=[], share=shares(j['kinds'], {}), t0=time.time(), G=[]); s.jobs.append(j)
    def keep(s, idx):
        t = torch.tensor(idx, device=DEV, dtype=torch.long); s.jobs = [s.jobs[i] for i in idx]; s.p = {k: v[t] for k, v in s.p.items()}; s.opt.t = s.opt.t[t]; s.opt.m = {k: v[t] for k, v in s.opt.m.items()}; s.opt.v = {k: v[t] for k, v in s.opt.v.items()}
    def turn(s, g):
        for j in s.jobs: j['u'] += 1
        harm = torch.tensor([harm_of(j) for j in s.jobs], device=DEV); learn(s.net, s.p, s.opt, live(s.net, s.p, [j['share'] for j in s.jobs], g, harm=harm, act=True), g)
        done = set(); due = {}
        for i, j in enumerate(s.jobs):
            if j['u'] % j['every'] == 0 or j['u'] == j['ups']: due.setdefault(j['kinds'] if len(j['kinds']) == 1 else os.environ.get('EXAM', 'ADFGHMPRS'), []).append(i)
        for ks, ii in due.items():
            es = exam(s.net, {k: v[torch.tensor(ii, device=DEV)] for k, v in s.p.items()}, ks)
            for i, e in zip(ii, es):
                j = s.jobs[i]; j['H'].append(dict(u=j['u'], sec=round(time.time() - j['t0']), **e)); j['G'].append({k: round(gap(e, k), 3) for k in e['hidden_fed']}); G = [[q[k] for k in j['kinds']] for q in j['G'][-2:]]; f = OUT / f"inf{j['tag']}-{s.net}_{j['kinds']}_{j['seed']}"
                torch.save({**{k: v[i].clone().cpu() for k, v in s.p.items()}, 'eye': torch.eye(A)}, f'{f}.pt'); SNAP and torch.save({k: v[i].clone().cpu() for k, v in s.p.items()}, OUT / f"snap/{j['tag']}_{j['kinds']}_{j['seed']}_u{j['u']}.pt"); f.with_suffix('.json').write_text(json.dumps(j['H']))
                say(time.strftime('%H:%M'), j['tag'], s.net, j['kinds'], j['seed'], j['u'], f"{j['u'] * B / 1e6:.1f}M", *(f"| {k}{'' if k in j['kinds'] else '(unlived)'} {e['hidden_fed'][k]:.2f} wiped {e['hidden_fed_wiped'][k]:.2f} gap {j['G'][-1][k]:.2f} alive {e['hidden_alive'][k]:.2f}" for k in e['hidden_fed'])); why = ''
                if len(j['kinds']) > 1: j['share'] = shares(j['kinds'], j['G'][-1], season(j) if SEASON else None)
                if len(G) == 2 and min(map(min, G)) >= .15 and not j['tag'].startswith('full'): why = 'learnt'
                elif len(G) == 2 and j['u'] >= j['pat'] and max(map(max, G)) < .05: why = 'flat'
                elif j['u'] >= j['ups']: why = 'time up'
                if why: say(time.strftime('%H:%M'), 'STOP', why, j['tag'], s.net, j['kinds'], j['seed'], 'gaps', G); done.add(i)
        if due: torch.cuda.empty_cache()
        if done: s.keep([i for i in range(len(s.jobs)) if i not in done])
def take(room):
    """the next lines of flock.txt, as many as fit"""
    try: q = [x for x in open(QUEUE).read().splitlines() if x.strip()]
    except OSError: return []
    a, b = q[:room], q[room:]
    if a: open(QUEUE, 'w', newline='\n').write('\n'.join(b) + ('\n' if b else ''))
    out = []
    for x in a: t = x.split(); out.append(dict(tag=t[0], net=t[1], seed=int(t[2]), ups=int(t[3]), kinds=t[4], pat=int(t[5]) if len(t) > 5 else 180, every=int(os.environ.get('EVERY', 60 if len(t[4]) == 1 else 150)), care=float(t[6]) if len(t) > 6 else CARE, frm=t[7] if len(t) > 7 else ''))
    return out
if __name__ == '__main__':
    slots, dice = int(sys.argv[1]), int(os.environ.get('GSEED', time.time())); g = torch.Generator(device=DEV).manual_seed(dice); fl = {}; idle = 0; say(time.strftime('%Y-%m-%d %H:%M'), 'DICE', dice, ' '.join(f'{k}={v}' for k, v in os.environ.items() if k in ('FIRM', 'FALL', 'CARE', 'GAM', 'LIVES', 'LR', 'EVERY', 'EXAM', 'BARS', 'HUNGRY', 'HUNGER', 'GROUP', 'ORGAN', 'JUDGE', 'WAKE', 'SPAN', 'SNAP', 'FOCUS', 'SEASON', 'SHELTER', 'SPLIT', 'ENT', 'MICRO', 'SPREAD', 'CELLS', 'ALPHA', 'BETA', 'KAP', 'TH', 'RATE')))
    while idle < 120:
        js = take(slots - sum(len(f.jobs) for f in fl.values()))
        for net in {j['net'] for j in js}: fl.setdefault(net, Flock(net)).add([j for j in js if j['net'] == net]); say(time.strftime('%H:%M'), 'START', net, [(j['tag'], j['kinds'], j['seed']) for j in js if j['net'] == net])
        try: out = set(open('drop.txt').read().splitlines())      # lines "TAG NET KINDS SEED": let go of these
        except OSError: out = set()
        for f in fl.values():
            k = [i for i, j in enumerate(f.jobs) if f"{j['tag']} {f.net} {j['kinds']} {j['seed']}" not in out]
            if len(k) < len(f.jobs): f.keep(k)
        busy = [f for f in fl.values() if f.jobs]; idle = 0 if busy else idle + 1
        for f in busy: f.turn(g)
        if not busy: time.sleep(5)
