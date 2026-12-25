"""Artificial infant: one being, six kinds of world, only wholeness (E30 section 10; first words added 12-23).
A rules change in life | B what I cause vs what comes anyway | C worth follows a relation, things keep changing | D my acts are wired differently
G order of a list from neighbours only | H a voice tells which thing feeds, by look words (compositions held out)
Each world has a hidden form never met in rearing. probe = beats that count, right = the true best act was taken.
  python infant.py grow KINDS SEED UPDATES [LIVES]   KINDS e.g. ABCDGH or G        python infant.py refs"""
import sys, time, json, os
import torch
from torch import nn
from torch.nn import functional as F
import nursery as N
from nursery import DEV, K, D, L, OUT, GAIN, whole, bank
A, W = K + 1, 8; fix = lambda s, *z: F.normalize(torch.randn(*z, generator=torch.Generator().manual_seed(s)), dim=-1).to(DEV)
SHAPE, SKIN, SAY1, SAY2 = fix(1, 6, 4), fix(2, 6, 4), fix(3, 6, W), fix(4, 6, W); HELD = ((torch.arange(36) // 6 + torch.arange(36) % 6) % 3 == 0).to(DEV)
_q = torch.cartesian_prod(*[torch.arange(6)] * 4); _q = _q[(_q[:, 0] != _q[:, 2]) & (_q[:, 1] != _q[:, 3])]; _z = torch.stack([(_q[:, i] + _q[:, j]) % 3 == 0 for i in (0, 2) for j in (1, 3)], 1); QUAD = {True: _q[_z.all(1)].to(DEV), False: _q[~_z.any(1)].to(DEV)}
PERMS = torch.tensor([p for p in __import__('itertools').permutations(range(A))], device=DEV); PH = torch.arange(24, device=DEV) % 4 == 1

ENT = float(os.environ.get('ENT', 0))   # a push to keep wavering; 0 since 12-23 01:45 (principle: no exploration from outside)
CARE, GAM, TAG = float(os.environ.get('CARE', 0)), float(os.environ.get('GAM', .9)), os.environ.get('TAG', '')   # CARE: lives (millions) over which harm grows from none to full, a sheltered childhood
class Base:
    drain, effort, harm, floor = float(os.environ.get('DRAIN', .05)), 0., 1., 0.   # floor: exam only, nobody starves, so every being is counted and not just the survivors
    def __init__(s, n, g, hid=False):
        s.n, s.g, s.hid = n, g, hid; s.i = torch.arange(n, device=DEV); s.t = 0; s.store = torch.full((n,), .5, device=DEV); s.alive = torch.ones(n, dtype=torch.bool, device=DEV)
        s.lamp = torch.zeros(n, device=DEV); s.sound = torch.zeros(n, W, device=DEV); s.start()
    def r(s, *z): return torch.rand(*z, generator=s.g, device=DEV)
    def ri(s, k, *z): return torch.randint(0, k, z, generator=s.g, device=DEV)
    def looks(s, k): return F.normalize(torch.randn(s.n, k, D, generator=s.g, device=DEV), dim=-1)
    def order(s): return s.r(s.n, K).argsort(1)
    def eff(s, a): return a
    def gain(s, a, e): return torch.where(e < K, s.v[s.i, e.clamp(max=K - 1)], 0.)
    def step(s, a):
        e = s.eff(a); dv = s.gain(a, e); dv = torch.where(dv < 0, dv * s.harm, dv); s.savour = dv * s.alive; right = e == s.best; w0 = whole(s.store)
        s.store = (s.store + dv - s.drain - s.effort * (a < K)).clamp(s.floor, 1) * s.alive; died = s.alive & (s.store <= 0); al = s.alive; s.alive = al & ~died; s.t += 1
        return (whole(s.store) - w0) * al, e, right, s.probe & al, died

class WA(Base):
    def start(s): s.w = N.World(bank(s.n, int(s.ri(2**31 - 1, 1)), s.hid), s.i, s.g)
    def sense(s): s.look = s.w.sense(); s.lamp = s.w.lamp.float(); s.v = s.w.v; s.best = s.v.argmax(1); s.probe = torch.full((s.n,), s.t >= 20, device=DEV)
    def gain(s, a, e): dv = super().gain(a, e); s.w.store = s.store.clone(); s.w.alive = s.alive.clone(); s.w.step(a); return dv
class WB(Base):
    drain, effort = .05, .02   # an ignorant touch pays a little (+.0025 a beat), so there is no valley before learning
    def start(s): s.base = s.looks(K); s.flip = s.r(s.n) < .5; s.lampnow = s.r(s.n) < .5
    def sense(s):
        s.lampnow ^= s.r(s.n) < .15; s.lamp = s.lampnow.float(); o = s.order(); s.look = s.base[s.i[:, None], o]; late = s.hid and s.t >= 32
        s.free = s.lampnow ^ s.flip ^ late; s.v = (o == 0) * 1.; s.best = torch.where(s.free, K, s.v.argmax(1)); s.probe = torch.full((s.n,), s.t >= (44 if s.hid else 20), device=DEV)
    def gain(s, a, e): return .15 * (s.r(s.n) < .9) * torch.where(s.free, 1., super().gain(a, e))
class WC(Base):
    def start(s): x = s.ri(16, s.n * 8).view(s.n, 8); held = x % 5 == 2; s.ax = x[s.i, (held if s.hid else ~held).long().argmax(1)]
    def sense(s):
        new = s.t % 4 == 0
        if new: s.look = (s.r(s.n, K, D) * 2 - 1) * .6
        z = s.look[s.i, :, s.ax // 2] * (1 - 2. * (s.ax % 2))[:, None]; rank = z.argsort(1).argsort(1); s.v = (rank - 1) * GAIN; s.best = rank.argmax(1); s.probe = torch.full((s.n,), new and s.t >= 32, device=DEV)
class WD(Base):
    def start(s): s.base = s.looks(K); p = torch.where(PH if s.hid else ~PH)[0]; s.wire = PERMS[p[s.ri(len(p), s.n)]]
    def sense(s): o = s.order(); s.look = s.base[s.i[:, None], o]; s.v = (1 - o) * GAIN; s.best = s.v.argmax(1); s.probe = torch.full((s.n,), s.t >= 24, device=DEV)
    def eff(s, a): return s.wire[s.i, a]
class WG(Base):
    def start(s): s.m = 6 if s.hid else 5; s.base = s.looks(s.m); s.told = torch.zeros(s.n, s.m, dtype=torch.bool, device=DEV)
    def sense(s):
        m = s.m; far = s.t >= 44
        lo = s.ri(m - 1, s.n); hi = lo + 1
        if far: p = s.r(s.n, m).argsort(1)[:, :2]; lo, hi = p.amin(1), p.amax(1)
        o = s.order(); look = torch.stack([s.base[s.i, lo], s.base[s.i, hi], torch.zeros(s.n, D, device=DEV)], 1); s.look = look[s.i[:, None], o]
        s.v = torch.tensor([GAIN, -GAIN, 0.], device=DEV)[o]; s.best = s.v.argmax(1); s.probe = (hi - lo > 1) & (lo > 0) & (hi < m - 1) & ~s.told[s.i, lo] & ~s.told[s.i, hi]   # only before either was met in a far pair: nothing but the neighbours to go by
        if far: s.told[s.i, lo] = s.told[s.i, hi] = True
class WH(Base):
    say = 'true'
    def start(s): pass
    def sense(s):
        s.sound = torch.zeros(s.n, W, device=DEV); new = s.t % 8 == 0
        if new:
            f = QUAD[s.hid]; a, b, x, y = f[s.ri(len(f), s.n)].T; q = a * 6 + b; out = s.ri(3, s.n) + 1   # a 2 x 2 family of looks, all four told in rearing (or all four held out); the food and two of its three kin are shown: looks alone say nothing
            sh = torch.stack([a, a, x, x], 1); sk = torch.stack([b, y, b, y], 1); keep = torch.tensor([[0, 2, 3], [0, 1, 3], [0, 1, 2]], device=DEV)[out - 1]; s.o = s.order(); at = keep.gather(1, s.o); s.kind = torch.cat([SHAPE[sh.gather(1, at)], SKIN[sk.gather(1, at)]], 2) * .7; s.names = torch.stack([sh.gather(1, at), sk.gather(1, at)], 2)
            t = torch.roll(q, 1) if s.say == 'swapped' else q; s.sound = (SAY1[t // 6] + SAY2[t % 6]) * (s.say != 'silent'); s.v = torch.where(s.o == 0, GAIN, -GAIN / 2); s.best = s.v.argmax(1)
        s.look = s.kind; s.probe = torch.full((s.n,), new, device=DEV)
FLOOR = dict(A=.66, B=.51, S=.54, F=.5, G=.5)   # the best score without the ability: A stay with what just paid, B always the right thing (or always rest), S always pass, F a guess between the two that are not the toy, G a guess between two
WORLDS = dict(A=WA, B=WB, C=WC, D=WD, G=WG, H=WH)

class Infant(nn.Module):
    def __init__(s, hid=192):
        super().__init__(); s.hid = hid; s.cell = nn.GRU(K * D + W + 2 + D + 2 * A + 1, hid); s.act = nn.Sequential(nn.Linear(hid, 128), nn.Tanh(), nn.Linear(128, 2 * A)); s.val = nn.Linear(hid, 1)
        s.see = nn.Linear(D, 128); s.where = nn.Parameter(torch.randn(K, 128) * .1); s.ctx = nn.Linear(hid + W, 128, bias=False); s.thing = nn.Sequential(nn.Tanh(), nn.Linear(128, 2)); s.register_buffer('eye', torch.eye(A))
    def forward(s, look, rest, felt, sound, h):
        """all with a leading time axis: T x n x ..; h 1 x n x hid"""
        T, n = look.shape[:2]; y, h = s.cell(torch.cat([look.flatten(2), sound, rest, felt], 2), h)
        z = s.thing(s.see(look) + s.where + s.ctx(torch.cat([y, sound], 2))[:, :, None]); o = s.act(y).view(T, n, A, 2) + F.pad(z, (0, 0, 0, 1)); return h, o[..., 0], s.val(y)[..., 0], o[..., 1]

@torch.no_grad()
def live(net, ws, g, learn=False, reset=False):
    n = sum(w.n for w in ws); cut = [w.n for w in ws]; i = torch.arange(n, device=DEV); h = torch.zeros(1, n, net.hid, device=DEV); felt = torch.zeros(n, D + 2 * A + 1, device=DEV); Z = [[] for _ in range(11)]
    for _ in range(L):
        for w in ws: w.sense()
        c = lambda k: torch.cat([getattr(w, k) for w in ws]); ob = (c('look'), torch.stack([c('store'), c('lamp')], 1), felt, c('sound')); al = c('alive').float()
        h, lg, v, _ = net(*[x[None] for x in ob], h * 0 if reset else h); lp = lg[0].log_softmax(1); a = torch.multinomial(lp.exp(), 1, generator=g)[:, 0] if learn else lp.argmax(1)
        rw, e, ok, pr, _ = map(torch.cat, zip(*[w.step(x) for w, x in zip(ws, a.split(cut))]))
        for z, x in zip(Z, (*ob, a, lp[i, a], v[0], rw, al, ok.float(), pr.float())): z.append(x)
        felt = torch.cat([F.pad(ob[0], (0, 0, 0, 1))[i, e], net.eye[e], net.eye[a], rw[:, None] * 10], 1) * al[:, None]
    Z = [torch.stack(z) for z in Z]
    if learn: return Z
    a, M, OK, P = Z[4], Z[8], Z[9], Z[10]; sh = lambda x, y: [round(float(p.sum() / q.sum().clamp(min=1)), 3) for p, q in zip(x.split(cut, 1), y.split(cut, 1))]
    return sh(OK * P, P), [round(float(m[-1].mean()), 2) for m in M.split(cut, 1)], sh((a < K) * P, P)

def learn(net, opt, Z, g, epochs=4, parts=4, clip=.2, lam=.95):
    """PPO on whole lives (the store of the last lived batch only)."""
    look, rest, felt, sound, a, lp0, V, R, M, _, _ = Z; n = a.shape[1]; adv = torch.zeros_like(R); last = nextv = torch.zeros(n, device=DEV)
    for t in reversed(range(L)):
        live_on = M[t + 1] if t + 1 < L else torch.zeros(n, device=DEV); d = R[t] * 10 + GAM * nextv * live_on - V[t]; last = d + GAM * lam * last * live_on; adv[t] = last; nextv = V[t]
    ret = adv + V; mu = (adv * M).sum() / M.sum(); sd = (((adv - mu) ** 2 * M).sum() / M.sum()).sqrt(); adv = (adv - mu) / (sd + 1e-6)
    for _ in range(epochs):
        for q in torch.randperm(n, generator=g, device=DEV).chunk(parts):
            m = M[:, q]; f = lambda x: (x * m).sum() / m.sum(); _, lg, v, fo = net(look[:, q], rest[:, q], felt[:, q], sound[:, q], torch.zeros(1, len(q), net.hid, device=DEV)); lp = lg.log_softmax(2); aa = a[:, q, None]
            k = (lp.gather(2, aa)[..., 0] - lp0[:, q]).exp(); ad = adv[:, q]; loss = -f(torch.min(k * ad, k.clamp(1 - clip, 1 + clip) * ad)) + .5 * f((v - ret[:, q]) ** 2) + f((fo.gather(2, aa)[..., 0] - R[:, q] * 10) ** 2) - ENT * f(-(lp.exp() * lp).sum(2))
            opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(net.parameters(), 1.); opt.step()

@torch.no_grad()
def exam(net, n=2048, seed=880000, kinds='ABCDGH'):
    out = {}
    for name, hid, reset, say in (('met', False, False, 'true'), ('hidden', True, False, 'true'), ('hidden_wiped', True, True, 'true'), ('hidden_silent', True, False, 'silent'), ('hidden_swapped', True, False, 'swapped'), ('hidden_fed', True, False, 'true'), ('hidden_fed_wiped', True, True, 'true')):
        Base.floor = .2 if 'fed' in name else 0.
        g = torch.Generator(device=DEV).manual_seed(seed); WH.say = say; ks = 'H' if 'silent' in name or 'swapped' in name else kinds
        if ks == 'H' and 'H' not in kinds: out.update({name: {}, name + '_alive': {}, name + '_touch': {}}); continue
        s, al, to = live(net, [WORLDS[k](n, g, hid) for k in ks], g, reset=reset); WH.say = 'true'; out[name] = dict(zip(ks, s)); out[name + '_alive'] = dict(zip(ks, al)); out[name + '_touch'] = dict(zip(ks, to))
    Base.floor = 0.; return out

def grow(kinds, seed, ups, B=8184):
    share = {k: 1 / len(kinds) for k in kinds}
    torch.manual_seed(seed); g = torch.Generator(device=DEV).manual_seed(seed); net = Infant().to(DEV); opt = torch.optim.Adam(net.parameters(), 5e-4); t0 = time.time(); H = []
    for u in range(1, ups + 1):
        Base.harm = min(1., u * B / 1e6 / CARE) if CARE else 1.
        learn(net, opt, live(net, [WORLDS[k](int(B * share[k]), g) for k in kinds], g, True), g)
        if u % max(1, ups // 10) == 0:
            Base.harm = 1.; e = exam(net, kinds=kinds if len(kinds) == 1 else 'ABCDGH'); H.append(dict(u=u, sec=round(time.time() - t0), **e)); torch.save(net.state_dict(), OUT / f'inf{TAG}_{kinds}_{seed}.pt'); (OUT / f'inf{TAG}_{kinds}_{seed}.json').write_text(json.dumps(H))
            print(kinds, seed, u, f"{u*B/1e6:.1f}M {H[-1]['sec']}s", *(f"| {k} {e['met'][k]:.2f} {e['hidden'][k]:.2f} wiped {e['hidden_wiped'][k]:.2f} alive {e['hidden_alive'][k]:.2f} touch {e['hidden_touch'][k]:.2f} all {e['hidden_fed'][k]:.2f} all wiped {e['hidden_fed_wiped'][k]:.2f}" for k in kinds), *([f"(silent {e['hidden_silent']['H']:.2f} swapped {e['hidden_swapped']['H']:.2f})"] if 'H' in kinds else []), flush=True)
            # Rule fixed 12-23 00:58, before any of these runs: gap = every being counted, hidden form, minus the same being without what the world is for.
            gap = lambda e, k: e['hidden_fed'][k] - max(e['hidden_fed_wiped'][k], FLOOR.get(k, 0)) if k != 'H' else e['hidden']['H'] - max(e['hidden_silent']['H'], e['hidden_swapped']['H']); G = [[gap(e, k) for k in kinds] for e in H[-2:]]
            z = {k: 1 / (.1 + max(0., min(.4, G[-1][i]))) for i, k in enumerate(kinds)}; share = {k: v / sum(z.values()) for k, v in z.items()} if len(kinds) > 1 else share
            if len(G) == 2 and min(map(min, G)) >= .15: print('STOP learnt: gap', [[round(x, 2) for x in y] for y in G], flush=True); return
            if len(G) == 2 and u >= int(os.environ.get('PATIENCE', 180)) * len(kinds) ** .5 and max(map(max, G)) < .05: print('STOP flat: gap', [[round(x, 2) for x in y] for y in G], flush=True); return

@torch.no_grad()
def refs(n=2048):
    """who: always the true best act; a random act. Checks that every world can be lived and what chance gives."""
    for hid in (False, True):
        for who in ('answer', 'random'):
            for k in WORLDS:
                g = torch.Generator(device=DEV).manual_seed(5); w = WORLDS[k](n, g, hid); hit = tot = 0.; W0 = 0.
                for _ in range(L):
                    w.sense(); a = w.best if who == 'answer' else w.ri(A, n)
                    if who == 'answer' and k == 'D': a = (w.wire == w.best[:, None]).long().argmax(1)
                    r, e, ok, p, _ = w.step(a); hit += float((ok & p).sum()); tot += float(p.sum()); W0 += float(whole(w.store).mean()) / L
                print('hidden' if hid else 'met', who, k, f"right {hit/max(tot,1):.3f} probes/life {tot/n:.2f} alive {float(w.alive.float().mean()):.2f} wholeness {W0:.2f}", flush=True)

if __name__ == '__main__':
    refs() if sys.argv[1] == 'refs' else grow(sys.argv[2], *[int(x) for x in sys.argv[3:]])
