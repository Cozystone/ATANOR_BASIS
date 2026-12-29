"""A mouth for the child (12-30, speech).  Her brain (4286) is not touched: not one old wire changes, and her own voice is not led into the old ear.  New: one small organ.
 given   her own ear's sounds are kept on a sheet of their own under the look of what was touched when they came (what to write, how firmly, how long: learnt); she speaks of one thing at a time, chosen by lot among what is in view; the choice hears what the hand wishes (how much: learnt, starts at nought)
 learnt  every wire of the organ, by nothing but the change of her own wholeness less a breath; with GUESS also by trying to guess the word that comes with a touch before it is heard
 not given   when to call, that a call brings anything, which sound means what (names, colours and food are new in every life)
Room: things within reach (touch feeds, does nothing or harms; a mobile names what was just touched) | held in arms: things are seen but the hands are held; whoever listens hands over the thing whose name the sound comes near to (cos > .6), else nothing happens.
   python mouth.py grow TAG SEED UPDATES [GUESS] [WISH 1|0]     python mouth.py exam TAG"""
import os, sys, json, time, math; HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); ARG = sys.argv[1:]
from inner import B, J, OP; import torch, eye8; from torch import nn; from torch.nn import functional as F
DEV = J.DEV; BR = 'out/snap/one5_yIL892ADGHKNPRJm_4286_u300.pt'; P = J.load([BR]); PAY = torch.tensor([.3, 0., -.1], device=DEV); whole = lambda s: 1 - (1 - s) ** 2; BREATH, NEAR, HZ, PM, NX = .01, .6, 48, 24, 42; u1 = lambda x: x[None].float(); nrm = lambda x: x / (x.square().sum(-1, keepdim=True) + 1e-4).sqrt()
_tr = {}; WHO = float(os.environ.get('WHO', '0') == '1')      # WHO=1 (ga and the lead, 12-30 05:09): what is handed to her is felt as touched but her own act is written down as 'kept still'; and what she said comes back to her own ear at the next look, without the lamp, if nothing else sounds.  s.own says when: the mouth's own sheet leaves that out (she knows it was she)
def think(look, store, lamp, snd, felt, st):
    n = look.shape[1]
    if n not in _tr: _tr[n] = torch.jit.trace(lambda a, b, c, d, e, *s: (lambda r: (r[0], *r[3]))(B.beat(P, a, b, c, d, e, s, OP)), (look, store, lamp, snd, felt, *st), check_trace=False)
    o = _tr[n](look, store, lamp, snd, felt, *st); return o[0], tuple(o[1:])
@torch.jit.script
def run(k, kj, g, snd, keep):      # the sheet over a whole life: k T n P (what was touched), kj T n 3 P (what is seen), g T n (how firmly), snd T n 8 -> what was guessed of the word before it was written, what is answered for each thing
    T = k.shape[0]; n = k.shape[1]; S = torch.zeros(n, 8, k.shape[2], device=k.device); G = []; R = []
    for t in range(T):
        kt = k[t].unsqueeze(2); a = torch.bmm(S, kt); S = S * keep + torch.bmm((snd[t].unsqueeze(2) - a) * g[t].view(n, 1, 1), kt.transpose(1, 2)); G.append(a.squeeze(2)); R.append(torch.bmm(kj[t], S.transpose(1, 2)))
    return torch.stack(G), torch.stack(R)
class Mouth(nn.Module):
    def __init__(s, wish=True):
        super().__init__(); s.cell = nn.GRU(NX, HZ); s.key = nn.Linear(8, PM); s.gate = nn.Linear(HZ + 2, 1); s.keep = nn.Parameter(torch.tensor(4.)); s.pull = nn.Parameter(torch.zeros(1)); s.look = nn.Linear(8 + HZ, 24); s.look2 = nn.Linear(24, 1, bias=False); s.throat = nn.Linear(8, 8, bias=False); s.own = nn.Linear(HZ, 8); s.when = nn.Sequential(nn.Linear(HZ + 9, 32), nn.Tanh(), nn.Linear(32, 1)); s.val = nn.Sequential(nn.Linear(HZ + 9 + 11, 64), nn.Tanh(), nn.Linear(64, 1)); s.wish = float(wish)
        nn.init.normal_(s.throat.weight, 0, .1); nn.init.normal_(s.own.weight, 0, .02); nn.init.zeros_(s.own.bias); nn.init.constant_(s.gate.bias, -1.); nn.init.constant_(s.when[2].bias, -1.5); s.lnoise = nn.Parameter(torch.tensor(math.log(.25)))
    noise = property(lambda s: s.lnoise.exp().clamp(.05, 1.))
    def born(s, n): return torch.zeros(1, n, HZ, device=DEV), torch.zeros(n, 8, PM, device=DEV)
    def sheet(s, S, z, snd, on, fl, tch, look, lg):      # one look: guess, write, ask
        k = nrm(torch.tanh(s.key(fl))) * tch[:, None]; guess = (S @ k[..., None])[..., 0]; g = s.gate(torch.cat([z, on[:, None], tch[:, None]], 1)).sigmoid() * on[:, None]; S = S * s.keep.sigmoid() + (g * (snd - guess))[..., None] * k[:, None]; kj = nrm(torch.tanh(s.key(look))); n_ = torch.einsum('nsp,nkp->nks', S, kj)
        e = s.wish * 30 * s.pull * lg[:, :3] + s.look2(torch.tanh(s.look(torch.cat([look, z[:, None].expand(-1, 3, -1)], 2))))[..., 0]; r = (e.softmax(1)[..., None] * n_).sum(1); return S, guess, r, e, n_
    def whole_life(s, z, c):
        k = nrm(torch.tanh(s.key(c['fl']))) * c['tch'][..., None]; g = s.gate(torch.cat([z, c['on'][..., None], c['tch'][..., None]], -1)).sigmoid()[..., 0] * c['on']; G, N_ = run(k, nrm(torch.tanh(s.key(c['look']))), g, c['snd'], s.keep.sigmoid())
        e = s.wish * 30 * s.pull * c['lg'][..., :3] + s.look2(torch.tanh(s.look(torch.cat([c['look'], z[:, :, None].expand(-1, -1, 3, -1)], 3))))[..., 0]; return G, (e.softmax(2)[..., None] * N_).sum(2), N_, e
    def out(s, z, r, priv, n_, j): zr = torch.cat([z, r, r.square().sum(-1, keepdim=True).add(1e-6).sqrt()], -1); return s.throat(n_.gather(-2, j[..., None, None].expand(*j.shape, 1, 8))[..., 0, :]) + s.own(z), s.when(zr)[..., 0], s.val(torch.cat([zr, priv], -1))[..., 0]
def logp(m, w, y, v, noise, e, j): return -F.softplus(-w) * v - F.softplus(w) * (1 - v) + e.log_softmax(-1).gather(-1, j[..., None])[..., 0] * v - (((y - m) ** 2).sum(-1) / (2 * noise ** 2) + 8 * noise.log()) * v
class Room:
    t1, t2, haz = 40, 56, .1; breath, held_, nobody_ = BREATH, (6, 15), .25      # breath: what a sound costs; held_: least and spread of the looks in arms; nobody_: how often nobody listens
    def __init__(s, n, g, plan='train', way='true', words=None):
        r, ri = lambda *z: torch.rand(*z, generator=g, device=DEV), lambda k, *z: torch.randint(0, k, z, generator=g, device=DEV); s.r, s.ri, s.n, s.g, s.plan, s.way, s.t = r, ri, n, g, plan, way, 0; s.i = torch.arange(n, device=DEV); c = r(n, 3, 3); s.base = eye8.look(c / c.amax(2, keepdim=True).clamp(min=1e-3)); s.words = words
        s.name = 1.4 * F.normalize(torch.randn(n, 3, 8, generator=g, device=DEV), dim=2) if words is None else None
        if words is not None: s.w = r(n, words.shape[0]).argsort(1)[:, :6]; s.name = 1.4 * F.normalize(words[s.w[:, :3]].mean(2), dim=2)
        s.meant = {'mixed': s.name.roll(1, 1), 'other': 1.4 * F.normalize(torch.randn(n, 3, 8, generator=g, device=DEV), dim=2) if words is None else 1.4 * F.normalize(words[s.w[:, 3:6]].mean(2), dim=2)}.get(way, s.name)      # what the listener understands
        s.o = r(n, 3).argsort(1); s.food = ri(3, n); s.store = .3 + .5 * r(n); s.felt = torch.zeros(n, 17, device=DEV); s.met = torch.full((n,), -1, device=DEV); s.told = torch.full((n,), -1, device=DEV); s.st = J.fresh(1, n, opts=OP); s.held = torch.zeros(n, dtype=torch.bool, device=DEV); s.left = 16 + ri(13, n); s.mob = r(n) < .9; s.list = r(n) < .75; s.says = r(n) < .5; s.y0, s.v0 = torch.zeros(n, 8, device=DEV), torch.zeros(n, device=DEV)
        if plan == 'exam': s.mob[:] = way != 'unnamed'; s.says[:] = False; s.list[:] = way != 'nobody'; s.o0 = None
    def say(s, k, heard=True):      # the sound of thing k's name as the ear gives it
        if s.words is None or not heard: x = (s.name if heard else s.meant)[s.i, k.clamp(min=0)] + .1 * torch.randn(s.n, 8, generator=s.g, device=DEV)
        else: x = s.words[s.w[s.i, k.clamp(min=0)], s.ri(s.words.shape[1], s.n)]
        return 1.4 * F.normalize(x, dim=1) * (k >= 0)[:, None]
    def sense(s):
        n, t = s.n, s.t
        if s.plan == 'train':
            s.left = s.left - 1; sw = s.left <= 0; s.held = s.held ^ sw; s.left = torch.where(sw, torch.where(s.held, s.held_[0] + s.ri(s.held_[1], n), 6 + s.ri(11, n)), s.left); s.mob = torch.where(sw, s.r(n) < .7, s.mob); s.list = torch.where(sw, s.r(n) < 1 - s.nobody_, s.list); ch = sw & (s.r(n) < .5); s.o = torch.where(ch[:, None], s.r(n, 3).argsort(1), s.o); drift = s.held & (s.r(n) < .04)
        else:      # exam: 40 looks named and moving | the food moves once, unnamed | 16 looks to find it in silence | held for 24
            s.held = torch.full_like(s.held, t >= s.t2); s.mob = s.mob & (t < s.t1); drift = torch.full_like(s.held, t == s.t1)
            if t == s.t1: s.old = s.food.clone()
            if t == s.t2: s.at_new = s.met == s.food; s.o = s.r(n, 3).argsort(1)
        s.food = torch.where(drift, (s.food + 1 + s.ri(2, n)) % 3, s.food); s.look = s.base[s.i[:, None], s.o]; s.snd = torch.where((s.told >= 0)[:, None], s.say(s.told, False), torch.where((s.mob & ~s.held)[:, None], s.say(s.met), torch.zeros(n, 8, device=DEV))); s.own = ((s.snd.abs().sum(1) == 0) & (s.v0 > 0)).float() * WHO; s.snd = s.snd + s.own[:, None] * 1.4 * F.normalize(s.y0, dim=1); s.lg, s.st = think(u1(s.look), u1(s.store), u1(torch.zeros(n, device=DEV)), u1(s.snd), u1(s.felt), s.st); s.lg = s.lg[0]; on = (s.snd.abs().sum(1) > 0).float(); s.wasfelt = s.felt
        s.x = torch.cat([s.snd, s.felt, on[:, None], s.store[:, None], s.v0[:, None], s.y0 / 2, s.lg.softmax(1), s.felt[:, 11:12] * 0 + (s.felt.abs().sum(1) == 0).float()[:, None], torch.zeros(n, 1, device=DEV)], 1); s.priv = torch.cat([s.store[:, None], s.held.float()[:, None], (s.held & s.list).float()[:, None], s.left[:, None] / 24., s.lg.softmax(1), F.one_hot(s.food, 3).float().gather(1, s.o)], 1)
        return on
    def step(s, v, y):      # v: voiced, y: the sound
        n = s.n; c = torch.einsum('nd,nkd->nk', F.normalize(y, dim=1), s.meant / 1.4); best, j = c.max(1); s.heard_as = torch.where((v > 0) & (best > NEAR), j, -1); give = torch.where(s.held & s.list, s.heard_as, -1); a = s.lg.argmax(1); pos = torch.where(s.held, torch.where(give >= 0, (s.o == give[:, None]).long().argmax(1), 3), a); thing = torch.where(pos < 3, s.o[s.i, pos.clamp(max=2)], -1); d = (thing - s.food) % 3; dv = torch.where(thing >= 0, PAY[d], 0.)
        w0 = whole(s.store); s.store = (s.store + dv - .05).clamp(.02, 1.); rw = whole(s.store) - w0 - s.breath * v; one = F.one_hot(pos, 4).float(); did = F.one_hot(torch.where(s.held, 3, pos), 4).float() if WHO else one; acted = (~s.held | (give >= 0)).float().clamp(min=WHO); s.felt = torch.cat([torch.where((pos < 3)[:, None], s.look[s.i, pos.clamp(max=2)], torch.zeros(n, 8, device=DEV)), one, did, dv[:, None] * 10], 1) * acted[:, None]; s.met = torch.where(s.held, -1, thing); s.told = torch.where(s.says, give, -1); s.v0, s.y0 = v, torch.where(v[:, None] > 0, y, torch.zeros_like(y)); s.got = thing
        if s.plan == 'train' or s.t < s.t1: turn = (s.r(n) < s.haz) & (thing >= 0); s.food = torch.where(turn, (s.food + 1 + s.ri(2, n)) % 3, s.food)
        s.t += 1; return rw
@torch.no_grad()
def live(net, n, g, T=80, mute=False, speaker=None, room=None, **k):
    w = (room or Room)(n, g, **k); z, S = net.born(n); Z = {q: [] for q in 'x look snd on fl tch lg priv v y lp val rw held heard food list store thing j'.split()}
    for t in range(T):
        on = w.sense(); fl = w.felt[:, :8]; tch = (fl.abs().sum(1) > 0).float()
        if w.way == 'wiped' and t == w.t2: z, S = net.born(n)
        _, z = net.cell(w.x[None], z); S, _, r, e, n_ = net.sheet(S, z[0], w.snd, on, fl, tch, w.look, w.lg); j = torch.multinomial(e.softmax(1), 1, generator=g)[:, 0]; m, wh, val = net.out(z[0], r, w.priv, n_, j); v = (torch.rand(n, generator=g, device=DEV) < wh.sigmoid()).float() * (not mute); y = m + net.noise * torch.randn(n, 8, generator=g, device=DEV); v, y = speaker(w, t, v, y) if speaker else (v, y); held, food, lis, store = w.held.clone(), w.food.clone(), w.list.clone(), w.store.clone(); rw = w.step(v, y)
        for q, a in zip(Z, (w.x, w.look, w.snd, on, fl, tch, w.lg, w.priv, v, y, logp(m, wh, y, v, net.noise, e, j), val, rw, held, w.heard_as, food, lis, store, w.got, j)): Z[q].append(a)
    return {q: torch.stack(a) for q, a in Z.items()}, w
def learn(net, opt, Z, g, guess, epochs=2, parts=4, gam=.9, lam=.95):
    T, n = Z['v'].shape; adv = torch.zeros(T, n, device=DEV); last = nv = torch.zeros(n, device=DEV); R = Z['rw'] * 10
    for t in reversed(range(T)): d = R[t] + gam * nv - Z['val'][t]; last = d + gam * lam * last; adv[t] = last; nv = Z['val'][t]
    ret = adv + Z['val']; adv = (adv - adv.mean()) / (adv.std() + 1e-6); L = [0., 0.]
    for _ in range(epochs):
        for q in torch.randperm(n, generator=g, device=DEV).chunk(parts):
            c = {k: a[:, q] for k, a in Z.items()}; z, _ = net.cell(c['x'], torch.zeros(1, len(q), HZ, device=DEV)); G, Rr, N_, e = net.whole_life(z, c)
            m, wh, val = net.out(z, Rr, c['priv'], N_, c['j']); lp = logp(m, wh, c['y'], c['v'], net.noise, e, c['j']); k = (lp - c['lp']).clamp(-5, 5).exp(); ad = adv[:, q]; pl = -torch.min(k * ad, k.clamp(.8, 1.2) * ad).mean(); vl = .5 * F.mse_loss(val, ret[:, q]); ok = c['on'] * c['tch']; gl = (((net.throat(G) - c['snd']) ** 2).sum(-1) * ok).sum() / ok.sum().clamp(min=1); loss = pl + vl + guess * gl; opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(net.parameters(), 1.); opt.step(); L[0] += float(vl) / epochs / parts; L[1] += float(gl) / epochs / parts
    return L
def listen(net, g, n=2048, batches=2, steps=200):
    t0 = time.time(); keep = ('x', 'look', 'snd', 'on', 'fl', 'tch', 'lg'); Zs = [{k: a for k, a in live(net, n, g, mute=True)[0].items() if k in keep} for _ in range(batches)]; opt = torch.optim.Adam(net.parameters(), 3e-3); print('lived to listen', round(time.time() - t0), 's', flush=True)
    for u in range(1, steps + 1):
        Z = Zs[u % batches]; q = torch.randint(0, n, (512,), generator=g, device=DEV); c = {k: a[:, q] for k, a in Z.items()}; z, _ = net.cell(c['x'], torch.zeros(1, 512, HZ, device=DEV)); G, _, N_, _ = net.whole_life(z, c); ok = c['on'] * c['tch']; loss = (((net.throat(G) - c['snd']) ** 2).sum(-1) * ok).sum() / ok.sum(); opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(net.parameters(), 1.); opt.step()
        if u % 50 == 0 or u == 1: late = ok.clone(); late[:24] = 0; near = F.cosine_similarity(net.throat(G), c['snd'], dim=2); print('listening', u, f'{time.time() - t0:.0f}s', 'error', round(float(loss), 3), '| after the first 24 looks: the word guessed near enough (cos > .6)', round(float(((near > NEAR) * late).sum() / late.sum()), 3), 'keep', round(float(net.keep.sigmoid()), 3), flush=True)
def words():      # twelve words of the second voice, nine recordings each, through the ear (what all words share taken off, as at home)
    import glob, re, numpy as np, ear as Ea; D = [(int(re.search(r'_w(\d+)_', f)[1]), Ea.shape(Ea.load(f))) for f in sorted(glob.glob('body/ear/v2_w*_p*.wav'))]; V = torch.tensor(np.stack([np.stack([x for w, x in D if w == k]) @ Ea.MIX[:, :8] for k in range(12)]), dtype=torch.float32, device=DEV); return 1.4 * F.normalize(V - V.mean((0, 1)), dim=2)
@torch.no_grad()
def exam(net, n=2048, seed=88, way='true', w=None, speaker=None, room=None):
    C = room or Room; b = C.t2; g = torch.Generator(device=DEV).manual_seed(seed); Z, r = live(net, n, g, T=b + 24, plan='exam', way=way, words=w, speaker=speaker, room=room); sel = r.at_new; h = Z['heard'][b:]; v = Z['v'][b:]; food = Z['food'][b:]; at = torch.arange(24, device=DEV)[:, None].expand(24, n); first = torch.where(v > 0, at, 99).amin(0); any_ = first < 99; f = first.clamp(max=23); fh = h[f, r.i]; new, old = food[0], r.old
    q = lambda m: round(float(m[sel].float().mean()), 3); st = Z['store'][b:]; hung = lambda m: round(float(v[m].mean()), 3) if m.any() else None
    return dict(found=round(float(sel.float().mean()), 3), called=q(any_), first_call=dict(new_food=q(any_ & (fh == new)), old_food=q(any_ & (fh == old)), third=q(any_ & (fh >= 0) & (fh != new) & (fh != old)), not_understood=q(any_ & (fh < 0))), first_at=round(float(f[sel & any_].float().mean()), 1) if (sel & any_).any() else None, calls_held=round(float(v[:, sel].mean()), 3), calls_first6_last6=[round(float(v[a:b][:, sel].mean()), 3) for a, b in ((0, 6), (18, 24))], calls_in_reach=round(float(Z['v'][8:b].mean()), 3), belly_end=round(float(Z['store'][-1][sel].mean()), 3), calls_hungry_mid_full=[hung(st < .4), hung((st >= .4) & (st < .7)), hung(st >= .7)])
def grow(tag, seed, ups, guess, wish, n=2048, first=1, start=None, lr=1e-3):
    torch.manual_seed(seed); g = torch.Generator(device=DEV).manual_seed(seed); net = Mouth(wish).to(DEV); opt = torch.optim.Adam(net.parameters(), lr); f0 = start or os.path.join(HERE, f'heard_{seed}.pt'); (net.load_state_dict(torch.load(f0, map_location=DEV)) if os.path.exists(f0) else (listen(net, g), torch.save(net.state_dict(), f0))) if first else None; t0 = time.time(); H = []; print(tag, 'new wires', sum(p.numel() for p in net.parameters()), flush=True)
    for u in range(1, ups + 1):
        Z, w = live(net, n, g); L = learn(net, opt, Z, g, guess)
        if u % 10 == 0 or u == 1:
            hl = Z['held'] & Z['list']; hn = Z['held'] & ~Z['list']; c = lambda m: round(float(Z['v'][m].mean()), 3); vh = (Z['v'] > 0) & hl; right = round(float((Z['heard'] == Z['food'])[vh].float().mean()), 3); und = round(float((Z['heard'] >= 0)[vh].float().mean()), 3); print(u, f'{time.time() - t0:.0f}s', 'calls: listened', c(hl), 'nobody', c(hn), 'within reach', c(~Z['held']), '| of calls understood', und, 'for the food', right, '| belly held', round(float(Z['store'][hl].mean()), 3), '| pull', round(30 * float(net.pull), 2), 'keep', round(float(net.keep.sigmoid()), 3), 'guess err', round(L[1], 3), 'noise', round(float(net.noise), 2), '| GB', round(torch.cuda.max_memory_allocated() / 2 ** 30, 2) if DEV == 'cuda' else '', flush=True)
        if u % 25 == 0 or u == ups: e = {k: exam(net, way=k) for k in ('true', 'mixed')}; H.append(dict(u=u, **e)); print('   exam true', e['true']['first_call'], 'mixed', e['mixed']['first_call'], flush=True); torch.save(net.state_dict(), os.path.join(HERE, f'mouth_{tag}.pt'))
    json.dump(H, open(os.path.join(HERE, f'mouth_{tag}.json'), 'w'), indent=1)
if __name__ == '__main__':
    if ARG[0] == 'more': Room.breath, Room.held_, Room.nobody_ = float(ARG[5]), (8, 30), .4; grow(ARG[2], int(ARG[3]), int(ARG[4]), .3, 1, start=os.path.join(HERE, f'mouth_{ARG[1]}.pt'), lr=5e-4)      # more OLD NEW SEED UPDATES BREATH: longer in arms, nobody more often, a dearer breath
    elif ARG[0] == 'grow': grow(ARG[1], int(ARG[2]), int(ARG[3]), float(ARG[4]) if len(ARG) > 4 else 0., int(ARG[5]) if len(ARG) > 5 else 1, first=int(ARG[6]) if len(ARG) > 6 else 1)
    else:
        net = Mouth().to(DEV); net.load_state_dict(torch.load(os.path.join(HERE, f'mouth_{ARG[1]}.pt'), map_location=DEV)); net.wish = float(ARG[2]) if len(ARG) > 2 else 1.; W_ = words(); R = {}
        for k in ('true', 'mixed', 'other', 'unnamed', 'wiped', 'nobody'): R[k] = exam(net, 4096, 99, k); print(f'{k:8s}', R[k], flush=True)
        for k in ('true', 'mixed'): R['recorded ' + k] = exam(net, 4096, 99, k, W_); print('recorded voices', k, R['recorded ' + k], flush=True)
        json.dump(R, open(os.path.join(HERE, f'exam_{ARG[1]}.json'), 'w'), indent=1)
