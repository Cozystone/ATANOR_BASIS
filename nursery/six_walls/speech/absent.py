"""Calling for what is not there (12-30, speech, after ga's break: the mouth of mouth.py can only name what is in view).  The same organ with one thing more: she pictures what will feed her next.
 the picture   eight numbers (a look) read from the organ's own state; learnt without any prize from us: before every touch that feeds she has pictured a look, and the look that then came corrects it
 the choice    what she speaks of is one of the three things in view (the hand's wish is heard there, as before) or the thing pictured; how much the picture is asked for: learnt (from her state and from how like the picture is to anything in view)
 the room      as before, but while she is held one thing may be out of sight; whoever listens fetches what was named, seen or not
Not given: that a thing out of sight can be had, that its name helps, when to call.     python absent.py grow TAG SEED UPDATES | python absent.py exam TAG"""
import os, sys, json, time, math; HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); ARG = sys.argv[1:]; sys.argv = [sys.argv[0], '-']
import torch, mouth as M; from torch import nn; from torch.nn import functional as F
DEV, J, OP, PAY, whole, NEAR, nrm, HZ, PM, BREATH = M.DEV, M.J, M.OP, M.PAY, M.whole, M.NEAR, M.nrm, M.HZ, M.PM, M.BREATH
class Mouth3(M.Mouth):
    def __init__(s): super().__init__(True); s.img = nn.Linear(HZ, 8); s.far = nn.Linear(HZ + 1, 1); nn.init.zeros_(s.far.weight); nn.init.constant_(s.far.bias, 0.); s.val = nn.Sequential(nn.Linear(HZ + 9 + 13, 64), nn.Tanh(), nn.Linear(64, 1))
    def four(s, z, look, lg):      # the looks she may speak of: three in view and the one pictured; and how much each is asked for
        p = s.img(z); k3 = nrm(torch.tanh(s.key(look))); kp = nrm(torch.tanh(s.key(p.detach()))); seen = (look.abs().sum(-1) > 0).to(look.dtype); like = ((k3 * kp[..., None, :]).sum(-1) * seen).amax(-1, keepdim=True); e3 = s.wish * 30 * s.pull * lg[..., :3] + s.look2(torch.tanh(s.look(torch.cat([look, z[..., None, :].expand(*look.shape[:-1], HZ)], -1))))[..., 0]; e3 = e3 - 30. * (1 - seen); return p, torch.cat([k3, kp[..., None, :]], -2), torch.cat([e3, 5 * s.far(torch.cat([z, like], -1)) + e3.logsumexp(-1, keepdim=True)], -1)
    def sheet4(s, S, z, snd, on, fl, tch, look, lg):
        k = nrm(torch.tanh(s.key(fl))) * tch[:, None]; guess = (S @ k[..., None])[..., 0]; g = s.gate(torch.cat([z, on[:, None], tch[:, None]], 1)).sigmoid() * on[:, None]; S = S * s.keep.sigmoid() + (g * (snd - guess))[..., None] * k[:, None]; p, kj, e = s.four(z, look, lg); n_ = torch.einsum('nsp,nkp->nks', S, kj); return S, guess, (e.softmax(1)[..., None] * n_).sum(1), e, n_, p
    def life4(s, z, c):
        k = nrm(torch.tanh(s.key(c['fl']))) * c['tch'][..., None]; g = s.gate(torch.cat([z, c['on'][..., None], c['tch'][..., None]], -1)).sigmoid()[..., 0] * c['on']; p, kj, e = s.four(z, c['look'], c['lg']); G, N_ = M.run(k, kj, g, c['snd'], s.keep.sigmoid()); return G, (e.softmax(2)[..., None] * N_).sum(2), N_, e, p
class Room3(M.Room):
    hide = None      # exam: 'food' | 'other' | None
    def __init__(s, n, g, **k): super().__init__(n, g, **k); s.gone = torch.full((n,), -1, device=DEV)
    def sense(s):      # the thing out of sight is nothing to the eye
        n = s.n; was = s.held.clone(); base = s.base; 
        if s.plan == 'train':
            s.left = s.left - 1; sw = s.left <= 0; s.held = s.held ^ sw; s.left = torch.where(sw, torch.where(s.held, 6 + s.ri(15, n), 6 + s.ri(11, n)), s.left); s.mob = torch.where(sw, s.r(n) < .7, s.mob); s.list = torch.where(sw, s.r(n) < .75, s.list); ch = sw & (s.r(n) < .5); s.o = torch.where(ch[:, None], s.r(n, 3).argsort(1), s.o); drift = s.held & (s.r(n) < .02); u = s.r(n); s.gone = torch.where(sw, torch.where(s.held & (u < .4), s.food, torch.where(s.held & (u < .55), (s.food + 1 + s.ri(2, n)) % 3, -1)), s.gone)
        else:
            t = s.t; s.held = torch.full_like(s.held, t >= s.t2); s.mob = s.mob & (t < s.t1); drift = torch.full_like(s.held, t == s.t1)
            if t == s.t1: s.old = s.food.clone()
            if t == s.t2: s.at_new = s.met == s.food; s.o = s.r(n, 3).argsort(1); s.gone = {'food': s.food, 'other': s.old, None: torch.full_like(s.food, -1)}[s.hide].clone()
        s.food = torch.where(drift, (s.food + 1 + s.ri(2, n)) % 3, s.food); s.true = base[s.i[:, None], s.o]; s.look = s.true * (s.o != s.gone[:, None])[..., None]; s.snd = torch.where((s.told >= 0)[:, None], s.say(s.told, False), torch.where((s.mob & ~s.held)[:, None], s.say(s.met), torch.zeros(n, 8, device=DEV))); s.lg, s.st = M.think(M.u1(s.look), M.u1(s.store), M.u1(torch.zeros(n, device=DEV)), M.u1(s.snd), M.u1(s.felt), s.st); s.lg = s.lg[0]; on = (s.snd.abs().sum(1) > 0).float()
        s.x = torch.cat([s.snd, s.felt, on[:, None], s.store[:, None], s.v0[:, None], s.y0 / 2, s.lg.softmax(1), (s.felt.abs().sum(1) == 0).float()[:, None], torch.zeros(n, 1, device=DEV)], 1); s.priv = torch.cat([s.store[:, None], s.held.float()[:, None], (s.held & s.list).float()[:, None], s.left[:, None] / 24., s.lg.softmax(1), F.one_hot(s.food, 3).float().gather(1, s.o), (s.gone == s.food).float()[:, None], (s.gone >= 0).float()[:, None]], 1); return on
    def step(s, v, y): s.look = s.true; return super().step(v, y)      # what is handed over is seen when it comes
@torch.no_grad()
def live(net, n, g, T=80, mute=False, speaker=None, room=None, **k):
    w = (room or Room3)(n, g, **k); z, S = net.born(n); Z = {q: [] for q in 'x look snd on fl tch lg priv v y lp val rw held heard food list store thing j gone fed'.split()}
    for t in range(T):
        on = w.sense(); fl = w.felt[:, :8]; tch = (fl.abs().sum(1) > 0).float()
        if w.way == 'wiped' and t == w.t2: z, S = net.born(n)
        _, z = net.cell(w.x[None], z); look = w.look; S, _, r, e, n_, p = net.sheet4(S, z[0], w.snd, on, fl, tch, look, w.lg); j = torch.multinomial(e.softmax(1), 1, generator=g)[:, 0]; m, wh, val = net.out(z[0], r, w.priv, n_, j); v = (torch.rand(n, generator=g, device=DEV) < wh.sigmoid()).float() * (not mute); y = m + net.noise * torch.randn(n, 8, generator=g, device=DEV); v, y = speaker(w, t, v, y) if speaker else (v, y); held, food, lis, store, gone = w.held.clone(), w.food.clone(), w.list.clone(), w.store.clone(), w.gone.clone(); rw = w.step(v, y)
        for q, a in zip(Z, (w.x, look, w.snd, on, fl, tch, w.lg, w.priv, v, y, M.logp(m, wh, y, v, net.noise, e, j), val, rw, held, w.heard_as, food, lis, store, w.got, j, gone, (w.felt[:, 16] > 0).float()[:, None] * w.felt[:, :8])): Z[q].append(a)
    return {q: torch.stack(a) for q, a in Z.items()}, w
def losses(net, G, p, c): ok = c['on'] * c['tch']; gl = (((net.throat(G) - c['snd']) ** 2).sum(-1) * ok).sum() / ok.sum().clamp(min=1); fd = (c['fed'].abs().sum(-1) > 0).to(p.dtype); fd = torch.cat([torch.zeros_like(fd[:4]), fd[4:]]); return gl, (((p - c['fed']) ** 2).sum(-1) * fd).sum() / fd.sum().clamp(min=1)
def learn(net, opt, Z, g, guess, epochs=2, parts=4, gam=.9, lam=.9):
    T, n = Z['v'].shape; adv = torch.zeros(T, n, device=DEV); last = nv = torch.zeros(n, device=DEV); R = Z['rw'] * 10
    for t in reversed(range(T)): d = R[t] + gam * nv - Z['val'][t]; last = d + gam * lam * last; adv[t] = last; nv = Z['val'][t]
    ret = adv + Z['val']; adv = (adv - adv.mean()) / (adv.std() + 1e-6); L = [0., 0.]
    for _ in range(epochs):
        for q in torch.randperm(n, generator=g, device=DEV).chunk(parts):
            c = {k: a[:, q] for k, a in Z.items()}; z, _ = net.cell(c['x'], torch.zeros(1, len(q), HZ, device=DEV)); G, Rr, N_, e, p = net.life4(z, c); m, wh, val = net.out(z, Rr, c['priv'], N_, c['j']); lp = M.logp(m, wh, c['y'], c['v'], net.noise, e, c['j']); k = (lp - c['lp']).clamp(-5, 5).exp(); ad = adv[:, q]; gl, il = losses(net, G, p, c); loss = -torch.min(k * ad, k.clamp(.8, 1.2) * ad).mean() + .5 * F.mse_loss(val, ret[:, q]) + guess * gl + il; opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(net.parameters(), 1.); opt.step(); L[0] += float(il) / epochs / parts; L[1] += float(gl) / epochs / parts
    return L
def listen(net, g, n=2048, batches=2, steps=300):
    t0 = time.time(); keep = ('x', 'look', 'snd', 'on', 'fl', 'tch', 'lg', 'fed'); Zs = [{k: a for k, a in live(net, n, g, mute=True)[0].items() if k in keep} for _ in range(batches)]; opt = torch.optim.Adam(net.parameters(), 3e-3)
    for u in range(1, steps + 1):
        Z = Zs[u % batches]; q = torch.randint(0, n, (512,), generator=g, device=DEV); c = {k: a[:, q] for k, a in Z.items()}; z, _ = net.cell(c['x'], torch.zeros(1, 512, HZ, device=DEV)); G, _, _, _, p = net.life4(z, c); gl, il = losses(net, G, p, c); loss = gl + il; opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(net.parameters(), 1.); opt.step()
        if u % 50 == 0 or u == 1: print('listening', u, f'{time.time() - t0:.0f}s', 'word guessed: error', round(float(gl), 3), '| what feeds pictured: error', round(float(il), 3), flush=True)
@torch.no_grad()
def exam(net, n=2048, seed=88, way='true', w=None, speaker=None, room=None, hide='food'):
    C = type('R', (room or Room3,), dict(hide=hide)); b = C.t2; g = torch.Generator(device=DEV).manual_seed(seed); Z, r = live(net, n, g, T=b + 24, plan='exam', way=way, words=w, speaker=speaker, room=C); sel = r.at_new; h = Z['heard'][b:]; v = Z['v'][b:]; at = torch.arange(24, device=DEV)[:, None].expand(24, n); first = torch.where(v > 0, at, 99).amin(0); any_ = first < 99; f = first.clamp(max=23); fh = h[f, r.i]; new, old = Z['food'][b], r.old; q = lambda m: round(float(m[sel].float().mean()), 3); jj = Z['j'][b:][f, r.i]
    return dict(found=round(float(sel.float().mean()), 3), called=q(any_), first_call=dict(new_food=q(any_ & (fh == new)), old_food=q(any_ & (fh == old)), third=q(any_ & (fh >= 0) & (fh != new) & (fh != old)), not_understood=q(any_ & (fh < 0))), spoke_of_the_picture=q(any_ & (jj == 3)), first_at=round(float(f[sel & any_].float().mean()), 1) if (sel & any_).any() else None, calls_held=round(float(v[:, sel].mean()), 3), calls_in_reach=round(float(Z['v'][8:b].mean()), 3), belly_end=round(float(Z['store'][-1][sel].mean()), 3))
def grow(tag, seed, ups, guess=.3, n=2048):
    torch.manual_seed(seed); g = torch.Generator(device=DEV).manual_seed(seed); net = Mouth3().to(DEV); listen(net, g); opt = torch.optim.Adam(net.parameters(), 1e-3); t0 = time.time(); H = []; print(tag, 'new wires', sum(p.numel() for p in net.parameters()), flush=True)
    for u in range(1, ups + 1):
        Z, w = live(net, n, g); L = learn(net, opt, Z, g, guess)
        if u % 10 == 0 or u == 1: hl = Z['held'] & Z['list']; hn = Z['held'] & ~Z['list']; c = lambda m: round(float(Z['v'][m].mean()), 3); vh = (Z['v'] > 0) & hl; out = Z['gone'] == Z['food']; ri = lambda m: round(float((Z['heard'] == Z['food'])[m].float().mean()), 3); pc = lambda m: round(float((Z['j'] == 3)[m].float().mean()), 3); print(u, f'{time.time() - t0:.0f}s', 'calls: listened', c(hl), 'nobody', c(hn), 'within reach', c(~Z['held']), '| for the food, in view', ri(vh & ~out), 'out of sight', ri(vh & out), '| of the picture: in view', pc(vh & ~out), 'out of sight', pc(vh & out), '| pull', round(30 * float(net.pull), 2), 'guess err', round(L[1], 3), 'picture err', round(L[0], 3), 'noise', round(float(net.noise), 2), flush=True)
        if u % 25 == 0 or u == ups: e = {str(k): exam(net, hide=k) for k in ('food', 'other', None)}; H.append(dict(u=u, **e)); [print('   exam, out of sight:', k, x['first_call'], 'spoke of the picture', x['spoke_of_the_picture'], flush=True) for k, x in e.items()]; torch.save(net.state_dict(), os.path.join(HERE, f'absent_{tag}.pt'))
    json.dump(H, open(os.path.join(HERE, f'absent_{tag}.json'), 'w'), indent=1)
if __name__ == '__main__':
    if ARG[0] == 'grow': grow(ARG[1], int(ARG[2]), int(ARG[3]))
    else:
        NX_ = int(ARG[2]) if len(ARG) > 2 else 4096; net = Mouth3().to(DEV); net.load_state_dict(torch.load(os.path.join(HERE, f'absent_{ARG[1]}.pt'), map_location=DEV)); W_ = M.words(); R = {}
        for hide in ('food', 'other', None):
            for k in ('true', 'mixed', 'wiped', 'nobody') if hide == 'food' else ('true',): R[f'{hide} {k}'] = exam(net, NX_, 99, k, hide=hide); print(f'out of sight: {hide} | {k:8s}', R[f'{hide} {k}'], flush=True)
        R['recorded'] = exam(net, NX_, 99, 'true', W_); print('recorded voices, the food out of sight', R['recorded'], flush=True); json.dump(R, open(os.path.join(HERE, f'exam3_{ARG[1]}.json'), 'w'), indent=1)
