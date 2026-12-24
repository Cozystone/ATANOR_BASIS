"""Nursery: OG2's fast world (12-01, passed) with a grammar of rules in place of five fixed rule kinds.
Question: with equal lived beats, does the NUMBER OF DIFFERENT RULES decide how well a being learns inside a life under rules it never met?
A rule: 4 hidden states; in each, one of three things feeds, one does nothing, one harms (any order). Worth follows the thing's look or its
place. A state gives way to another by a trigger: time spent, food eaten n times, harm taken, a rest, or (HIDDEN, never in rearing) the touch
of one particular thing. In some rules a lamp shifts the state while it is on. Looks are drawn fresh for every life.
Only signal: change of whole(). Rearing recipe = OG2 unchanged (actor-critic on whole change, acts drawn from the being's own policy).
  python nursery.py speed | refs | grow NRULES SEED UPDATES [LIVES] | exam NRULES SEED"""
import sys, time, json
from pathlib import Path
import torch
from torch import nn
from torch.nn import functional as F
DEV = 'cuda' if torch.cuda.is_available() else 'cpu'; HERE = Path(__file__).parent; OUT = HERE / 'out'; OUT.mkdir(exist_ok=True)
K, D, L, S, A = 3, 8, 64, 4, 4; DRAIN, GAIN = .01, .15; NONE, TIMER, ATE, HARM, REST, ORDER = range(6)
PROTO = F.normalize(torch.randn(K, D, generator=torch.Generator().manual_seed(0)), dim=-1).to(DEV)
whole = lambda s: 1 - (1 - s) ** 2

def bank(n, seed, hidden=False):
    """n rules. hidden: every rule has the never-reared trigger in every state; otherwise none has it."""
    g = torch.Generator().manual_seed(seed); r = lambda a, b, *z: torch.randint(a, b, z, generator=g)
    perm = torch.rand(n, S, K, generator=g).argsort(2); val = torch.tensor([GAIN, 0., -GAIN])[perm]
    ty = r(0, 5, n, S, 2); ty[:, :, 0] = r(1, 5, n, S)                                             # first trigger always there
    if hidden: ty[:, :, 0] = ORDER; ty[:, :, 1] = NONE
    pa = torch.where(ty == TIMER, r(8, 25, n, S, 2), torch.where(ty == ORDER, r(0, K, n, S, 2), r(1, 5, n, S, 2)))
    to = (torch.arange(S)[None, :, None] + r(1, S, n, S, 2)) % S
    return {k: v.to(DEV) for k, v in dict(val=val, ty=ty, pa=pa, to=to, place=torch.rand(n, generator=g) < .33, lamp=torch.rand(n, generator=g) < .25).items()}

class World:
    def __init__(s, bk, rid, g, rho=1.):
        s.n = n = len(rid); s.b = {k: v[rid] for k, v in bk.items()}; s.g = g; s.i = torch.arange(n, device=DEV); s.t = 0
        s.st = torch.zeros(n, dtype=torch.long, device=DEV); s.clock = s.st.clone(); s.ate = s.st.clone()
        role = (s.b['val'][:, 0] * -1).argsort(1).argsort(1)                                        # 0 = what feeds at the start
        s.look = F.normalize((1 - rho) * PROTO[role] + rho * F.normalize(torch.randn(n, K, D, generator=g, device=DEV), dim=-1), dim=-1)
        s.store = torch.full((n,), .5, device=DEV); s.alive = torch.ones(n, dtype=torch.bool, device=DEV)
    def sense(s):
        s.lamp = (torch.rand(s.n, generator=s.g, device=DEV) < .5); s.slot = torch.rand(s.n, K, generator=s.g, device=DEV).argsort(1)
        now = torch.where(s.b['lamp'] & s.lamp, (s.st + 1) % S, s.st); v = s.b['val'][s.i, now]     # worth of thing j, or of place j
        s.v = torch.where(s.b['place'][:, None], v, v.gather(1, s.slot))                            # worth of what stands in each place now
        return s.look[s.i[:, None], s.slot]
    def step(s, a):
        w0 = whole(s.store); on = a < K; q = a.clamp(max=K - 1); dv = torch.where(on, s.v[s.i, q], 0.)
        s.store = (s.store + dv - DRAIN).clamp(0, 1) * s.alive; died = s.alive & (s.store <= 0); s.alive = s.alive & ~died
        what = torch.where(s.b['place'], q, s.slot[s.i, q]); s.clock += 1; s.ate += dv > 0
        ty, pa, to = (s.b[k][s.i, s.st] for k in ('ty', 'pa', 'to'))
        hit = ((ty == TIMER) & (s.clock[:, None] >= pa)) | ((ty == ATE) & (s.ate[:, None] >= pa)) | ((ty == HARM) & (dv < 0)[:, None]) \
            | ((ty == REST) & ~on[:, None]) | ((ty == ORDER) & on[:, None] & (what[:, None] == pa))
        go = hit.any(1); s.st = torch.where(go, to[s.i, hit.long().argmax(1)], s.st)
        s.clock = s.clock * ~go; s.ate = s.ate * ~go; s.t += 1
        return (whole(s.store) - w0) * (s.alive | died), dv, died

class Being(nn.Module):
    """OG2's being, told also the place of each thing and of what it touched."""
    def __init__(s, hid=128):
        super().__init__(); s.hid = hid; s.cell = nn.GRUCell(D + K + 4, hid); s.rest = nn.Linear(hid, 2); s.val = nn.Linear(hid, 1)
        s.thing = nn.Sequential(nn.Linear(D + K + hid + 1, 128), nn.Tanh(), nn.Linear(128, 2)); s.register_buffer('eye', torch.eye(K))
    def forward(s, look, lamp, store, felt, h):
        n = len(look); h = s.cell(torch.cat([felt, store[:, None], lamp[:, None]], 1), h)
        z = s.thing(torch.cat([look, s.eye.expand(n, K, K), h[:, None].expand(n, K, s.hid), lamp[:, None, None].expand(n, K, 1)], 2))
        o = torch.cat([z, s.rest(h)[:, None]], 1); return h, o[..., 0], s.val(h)[:, 0], o[..., 1]

def life(net, w, learn=False, reset=False):
    n = w.n; h = torch.zeros(n, net.hid, device=DEV); felt = torch.zeros(n, D + K + 2, device=DEV); Z = [[] for _ in range(8)]
    for _ in range(L):
        look = w.sense(); lamp = w.lamp.float(); h = h * 0 if reset else h; h, lg, v, q = net(look, lamp, w.store, felt, h); lp = lg.log_softmax(1)
        a = torch.multinomial(lp.detach().exp(), 1, generator=w.g)[:, 0] if learn else lg.argmax(1)
        al = w.alive; best = w.v.amax(1); r, dv, _ = w.step(a); on = (a < K).float()[:, None]; k = a.clamp(max=K - 1)
        for z, x in zip(Z, (lp[w.i, a], v, r, -(lp.exp() * lp).sum(1), q[w.i, a], al.float(), dv, on[:, 0])): z.append(x)
        felt = torch.cat([look[w.i, k] * on, net.eye[k] * on, on, r[:, None] * 10], 1) * al[:, None]
    lp, V, R, E, Q, M, DV, ON = map(torch.stack, Z)
    if not learn: return DV, ON * M, M
    ret = torch.zeros(n, device=DEV); rets = []
    for t in reversed(range(L)): ret = R[t] * 10 + .9 * ret; rets.append(ret)
    rets = torch.stack(rets[::-1]); m = lambda x: (x * M).sum() / M.sum(); adv = (rets - V).detach()
    return m(-lp * adv) + .5 * m((V - rets) ** 2) + m((Q - R * 10) ** 2) - .01 * m(E), float(R.sum(0).mean())

def read(DV, ON, M):
    f = ((DV > 0) * ON).float(); sh = lambda a, b: float(f[a:b].sum() / ON[a:b].sum().clamp(min=1))
    return dict(first=round(sh(0, 3), 3), late=round(sh(20, L), 3), meals=round(float(f.sum(0).mean()), 2), alive=round(float(M[-1].mean()), 3))

@torch.no_grad()
def exam(net, seed=970000, n=8192, own=None):
    out = {}
    for name, bk in (('own', own), ('unmet', bank(n, seed)), ('hidden', bank(n, seed + 1, True))):
        if bk is None: continue
        for reset in (False, True):
            g = torch.Generator(device=DEV).manual_seed(seed + 2); rid = torch.arange(n, device=DEV) % len(bk['ty'])
            out[name + ('_wiped' if reset else '')] = read(*life(net, World(bk, rid, g), reset=reset))
    return out

@torch.no_grad()
def refs(n=8192, seed=970000):
    """floors and ceiling on the exam worlds: random touch; repeat what last fed, else another (knows identities; reference only); true answer."""
    for name, bk in (('unmet', bank(n, seed)), ('hidden', bank(n, seed + 1, True))):
        for who in ('random', 'last-outcome', 'answer'):
            g = torch.Generator(device=DEV).manual_seed(seed + 2); w = World(bk, torch.arange(n, device=DEV), g); mem = torch.full((n, K), .05, device=DEV); Z = [[], [], []]
            for _ in range(L):
                w.sense(); see = torch.where(w.b['place'][:, None], mem, mem.gather(1, w.slot)); tie = torch.rand(n, K, generator=g, device=DEV) * 1e-3
                a = (tie if who == 'random' else see + tie if who == 'last-outcome' else w.v).argmax(1); what = torch.where(w.b['place'], a, w.slot[w.i, a]); al = w.alive
                _, dv, _ = w.step(a); mem = mem + (.05 - mem) * .1; mem[w.i, what] = dv
                for z, x in zip(Z, (dv, al.float(), al.float())): z.append(x)
            print(name, who, read(*map(torch.stack, Z)), flush=True)

def grow(nr, seed, ups, B=4096):
    torch.manual_seed(seed); g = torch.Generator(device=DEV).manual_seed(seed); net = Being().to(DEV); opt = torch.optim.Adam(net.parameters(), 1e-3)
    bk = bank(nr, 1000 + seed) if nr else None; t0 = time.time(); H = []
    for u in range(1, ups + 1):
        b = bk or bank(B, 10_000_000 + seed * 1_000_000 + u); rid = torch.randint(0, len(b['ty']), (B,), generator=g, device=DEV)
        loss, ret = life(net, World(b, rid, g, min(1., u * B / 1e6)), True); opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(net.parameters(), 1.); opt.step()
        if u % max(1, ups // 12) == 0:
            e = exam(net, 960000, 4096, bk); H.append(dict(u=u, sec=round(time.time() - t0), **e)); torch.save(net.state_dict(), OUT / f'n{nr}_{seed}.pt'); (OUT / f'n{nr}_{seed}.json').write_text(json.dumps(H))
            print(nr, seed, u, f"{u*B/1e6:.1f}M lives {H[-1]['sec']}s", {k: v['late'] for k, v in e.items()}, flush=True)

if __name__ == '__main__':
    m, v = sys.argv[1], [int(x) for x in sys.argv[2:]]
    if m == 'refs': refs(*v)
    if m == 'grow': grow(*v)
    if m == 'exam':
        net = Being().to(DEV); net.load_state_dict(torch.load(OUT / f'n{v[0]}_{v[1]}.pt', map_location=DEV)); print(json.dumps(exam(net, own=bank(v[0], 1000 + v[1]) if v[0] else None), indent=1))
    if m == 'speed':
        for B in (1024, 4096, 16384):
            net = Being().to(DEV); g = torch.Generator(device=DEV).manual_seed(1); bk = bank(1000, 1); f = lambda: life(net, World(bk, torch.randint(0, 1000, (B,), generator=g, device=DEV), g), True)[0].backward()
            f(); t = time.time(); [f() for _ in range(5)]; torch.cuda.synchronize(); print(B, f"{5*B*L/(time.time()-t):,.0f} beats/s with learning, card GB {torch.cuda.max_memory_allocated()/2**30:.1f}", flush=True)
