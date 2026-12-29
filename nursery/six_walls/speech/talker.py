"""A simpler mouth (12-30, speech; after ga: what was too much is taken away).  Gone: the wire from the hand's wish, the choice among the things in view, and the inborn reckoning of how alike the names in view are.
Left:  the sound sheet (what is heard with a touch, laid under the look touched) | a picture of what will feed her next: a look kept in mind as it was touched; WHEN to take a new look in (one gate) is learnt, only from what then feeds her | how to turn it into sound and when to say nothing, one word, the other word or both: learnt from her own wholeness less a breath for each word.
She has no way to reckon beforehand whether one word will do.  What she has: the sound she just made, and that nothing came.
Room and listener: pairs.py (things are a colour and a shape, words come in an order new in every life; a listener for whom a word fits two things does nothing).   python talker.py grow TAG SEED UPDATES [BREATH] | python talker.py exam TAG [N]"""
import os, sys, json, time, math; HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); ARG = sys.argv[1:]; sys.argv = [sys.argv[0], '-']
import torch, pairs as Q, mouth as M; from torch import nn; from torch.nn import functional as F
DEV, HZ, PM, NX, nrm = Q.DEV, Q.HZ, Q.PM, Q.NX, Q.nrm; two = lambda x: x.view(*x.shape[:-1], 2, 8); BR = .02
class Talker(nn.Module):
    span = 2
    def __init__(s):
        super().__init__(); s.cell = nn.GRU(NX, HZ); s.img = nn.Linear(HZ, 8); s.key = nn.Linear(8, PM); s.gate = nn.Linear(HZ + 2, 1); s.keep = nn.Parameter(torch.tensor(4.)); s.hold = nn.Linear(HZ + 17, 1); s.throat = nn.Linear(8, 8, bias=False); s.own = nn.Linear(HZ, 16); s.when = nn.Sequential(nn.Linear(HZ + 18, 64), nn.Tanh(), nn.Linear(64, 4)); s.val = nn.Sequential(nn.Linear(HZ + 18 + 13, 64), nn.Tanh(), nn.Linear(64, 1)); s.lnoise = nn.Parameter(torch.tensor(math.log(.25)))
        nn.init.normal_(s.throat.weight, 0, .1); nn.init.normal_(s.own.weight, 0, .02); nn.init.zeros_(s.own.bias); nn.init.constant_(s.gate.bias, -1.); nn.init.zeros_(s.img.weight); nn.init.zeros_(s.img.bias); nn.init.zeros_(s.hold.weight); nn.init.constant_(s.hold.bias, -1.); nn.init.zeros_(s.when[2].bias); s.when[2].bias.data[0] = -1.
    noise = property(lambda s: s.lnoise.exp().clamp(.05, 1.))
    def born(s, n): return torch.zeros(1, n, HZ, device=DEV), (torch.zeros(n, 16, PM, device=DEV), torch.zeros(n, 8, device=DEV))
    def take(s, z, c): return s.hold(torch.cat([z, c['x'][..., 16:33]], -1)).sigmoid()[..., 0] * c['tch']      # how much of what is touched now she takes into mind
    def firm(s, z, on, tch): return s.gate(torch.cat([z, on[..., None], tch[..., None]], -1)).sigmoid()[..., 0] * on
    def look(s, S, z, c): S, P = S; q = s.take(z, c)[:, None]; P = P + q * (c['fl'] - P); k = nrm(torch.tanh(s.key(c['fl']))) * c['tch'][:, None]; G = (S @ k[..., None])[..., 0]; S = S * s.keep.sigmoid() + (s.firm(z, c['on'], c['tch'])[:, None] * (c['snd'] - G))[..., None] * k[:, None]; p = P + s.img(z); return (S, P), G, p, (S @ nrm(torch.tanh(s.key(p.detach())))[..., None])[..., 0]
    def life(s, z, c): p = kept(s.take(z, c), c['fl']) + s.img(z); k = nrm(torch.tanh(s.key(c['fl']))) * c['tch'][..., None]; G, N_ = Q.run16(k, nrm(torch.tanh(s.key(p.detach())))[:, :, None], s.firm(z, c['on'], c['tch']), c['snd'], s.keep.sigmoid()); return G, p, N_[:, :, 0]
    def out(s, z, m, priv): f = torch.cat([z, m, two(m).square().sum(-1).add(1e-6).sqrt()], -1); wh = s.when(f); wh = wh if s.span == 2 else torch.cat([wh[..., :3], wh[..., 3:] - 30.], -1); return s.throat(two(m)).flatten(-2) + s.own(z), wh, s.val(torch.cat([f, priv], -1))[..., 0]
def kept(q, fl):      # looks, lives: the look held in mind at every look
    P, out = torch.zeros_like(fl[0]), []
    for t in range(len(fl)): P = P + q[t][:, None] * (fl[t] - P); out.append(P)
    return torch.stack(out)
def sight(x): x = x.clone(); x[..., 53:57] = 0.; return x      # x holds the hand's leaning at 53..56: taken out, the mouth has no wire from the old brain at all
zero = lambda e: torch.zeros(*e.shape, 1, device=DEV)
@torch.no_grad()
def live(net, n, g, T=72, mute=False, speaker=None, twin=None, room=None, **k):
    w = (room or Q.Room2)(n, g, **k); z, S = net.born(n); w.meant = torch.cat([w.name[:, :3].roll(1, 1), w.name[:, 3:].roll(1, 1)], 1) if twin == 'mixed' else w.name; Z = {q: [] for q in 'x snd on fl tch priv v y lp val rw held heard food list said need fed pic'.split()}
    for t in range(T):
        if twin == 'wiped' and t == 48: z, S = net.born(n)
        on = w.sense(); fl = w.felt[:, :8]; c = dict(x=sight(w.x), snd=w.snd, on=on, fl=fl, tch=(fl.abs().sum(1) > 0).float(), priv=w.priv); _, z = net.cell(c['x'][None], z); S, _, p, m0 = net.look(S, z[0], c); m, wh, val = net.out(z[0], m0, w.priv); v = Q.speak(wh, g) * (not mute); y = m + net.noise * torch.randn(n, 16, generator=g, device=DEV); v, y = speaker(w, t, v, y) if speaker else (v, y); held, food, lis = w.held.clone(), w.food.clone(), w.list.clone(); rw = w.step(v, y); j0 = torch.zeros(n, dtype=torch.long, device=DEV)
        c.update(v=v, y=y, lp=Q.logp(m, wh, y, v, net.noise, zero(j0), j0), val=val, rw=rw, held=held, heard=w.heard_as, food=food, list=lis, said=w.said_w, need=w.need, fed=(w.felt[:, 16] > 0).float()[:, None] * w.felt[:, :8], pic=p); [Z[q].append(c[q]) for q in Z]
    return {q: torch.stack(a) for q, a in Z.items()}, w
def losses(net, G, p, c): ok = c['on'] * c['tch']; fd = (c['fed'].abs().sum(-1) > 0).to(p.dtype); fd = torch.cat([torch.zeros_like(fd[:4]), fd[4:]]); return (((net.throat(two(G)) - two(c['snd'])) ** 2).sum((-1, -2)) * ok).sum() / ok.sum().clamp(min=1), (((p - c['fed']) ** 2).sum(-1) * fd).sum() / fd.sum().clamp(min=1)
def learn(net, opt, Z, g, guess=.3, epochs=2, parts=4, gam=.9, lam=.8):
    T, n = Z['val'].shape; adv = torch.zeros(T, n, device=DEV); last = nv = torch.zeros(n, device=DEV); R = Z['rw'] * 10
    for t in reversed(range(T)): d = R[t] + gam * nv - Z['val'][t]; last = d + gam * lam * last; adv[t] = last; nv = Z['val'][t]
    ret = adv + Z['val']; adv = (adv - adv.mean()) / (adv.std() + 1e-6); L = [0., 0.]
    for _ in range(epochs):
        for q in torch.randperm(n, generator=g, device=DEV).chunk(parts): c = {k: a[:, q] for k, a in Z.items()}; z, _ = net.cell(c['x'], torch.zeros(1, len(q), HZ, device=DEV)); G, p, m0 = net.life(z, c); m, wh, val = net.out(z, m0, c['priv']); j0 = torch.zeros(c['v'].shape[:2], dtype=torch.long, device=DEV); lp = Q.logp(m, wh, c['y'], c['v'], net.noise, zero(j0), j0); k = (lp - c['lp']).clamp(-5, 5).exp(); ad = adv[:, q]; gl, il = losses(net, G, p, c); loss = -torch.min(k * ad, k.clamp(.8, 1.2) * ad).mean() + .5 * F.mse_loss(val, ret[:, q]) + guess * gl + il; opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(net.parameters(), 1.); opt.step(); L[0] += float(gl) / epochs / parts; L[1] += float(il) / epochs / parts
    return L
def listen(net, g, n=2048, batches=2, steps=250):
    t0 = time.time(); keep = ('x', 'snd', 'on', 'fl', 'tch', 'fed'); Zs = [{k: a for k, a in live(net, n, g, mute=True)[0].items() if k in keep} for _ in range(batches)]; opt = torch.optim.Adam(net.parameters(), 3e-3)
    for u in range(1, steps + 1):
        Z = Zs[u % batches]; q = torch.randint(0, n, (512,), generator=g, device=DEV); c = {k: a[:, q] for k, a in Z.items()}; z, _ = net.cell(c['x'], torch.zeros(1, 512, HZ, device=DEV)); G, p, _ = net.life(z, c); gl, il = losses(net, G, p, c); loss = gl + 4 * il; opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(net.parameters(), 1.); opt.step()
        if u % 100 == 0 or u == 1: print('listening', u, f'{time.time() - t0:.0f}s', 'two words guessed: error', round(float(gl), 3), '| what feeds pictured: error', round(float(il), 3), '(size of a look', round(float((c['fed'] ** 2).sum(-1)[c['fed'].abs().sum(-1) > 0].mean()), 2), ')', flush=True)
@torch.no_grad()
def exam(net, n=2048, seed=88, way='new', words=None, speaker=None, twin=None, mute=False):
    g = torch.Generator(device=DEV).manual_seed(seed); Z, r = live(net, n, g, T=60, plan='exam', way=way, words=words, speaker=speaker, twin=twin, mute=mute); sel = r.at_new & (r.heardw >= 1).all(1); h, v, sd = Z['heard'][48:], Z['v'][48:], Z['said'][48:]; at = torch.arange(12, device=DEV)[:, None].expand(12, n); a, b = r.kinds[:, 0, 0], r.kinds[:, 0, 1]; q = lambda m, s_=None: round(float(m[sel if s_ is None else s_].float().mean()), 3) if (sel if s_ is None else s_).any() else None
    if mute: true = torch.cat([r.sh[r.i, b], r.co[r.i, a]], 1); m = net.throat(two((r_ := net_say(net, Z, 50)))); c = torch.einsum('nsd,nkd->nsk', F.normalize(m, dim=2), r.name / 1.4); bst, k = c.max(2); A, Bb = torch.where(r.flip, 3 + b, a), torch.where(r.flip, a, 3 + b); o1, o2 = (k[:, 0] == A) & (bst[:, 0] > .6), (k[:, 1] == Bb) & (bst[:, 1] > .6); return dict(picture_likeness=round(float(F.cosine_similarity(Z['pic'][50], true)[sel].mean()), 3), would_say=dict(both=q(o1 & o2), one=q(o1 ^ o2), none=q(~o1 & ~o2)))
    any_ = v.sum(2) > 0; n_words = v.sum(2); f = torch.where(any_, at, 99).amin(0); did = f < 99; f = f.clamp(max=11); s1 = sd[f, r.i]; rc = (s1 == a[:, None]).any(1); rs = (s1 == 3 + b[:, None]).any(1); hf = h[f, r.i]; fed = ((h == r.food[None]) & any_).any(0); amb = did & (hf == -2); nxt = torch.where(any_ & (at > f[None]), at, 99).amin(0); again = amb & (nxt < 99) & sel; nx = nxt.clamp(max=11); got2 = h[nx, r.i] == r.food
    return dict(counted=round(float(sel.float().mean()), 3), called=q(did), first=dict(food=q(did & (hf == r.food)), other=q(did & (hf >= 0) & (hf != r.food)), which_one=q(amb), not_understood=q(did & (hf == -1))), first_words=dict(both=q(did & rc & rs), one=q(did & (rc ^ rs)), neither=q(did & ~rc & ~rs)), words_in_first=q(n_words[f, r.i], sel & did), handed_the_food_within_12=q(fed), after_which_one=dict(lives=int(again.sum()), words_before=q(n_words[f, r.i], again), words_next=q(n_words[nx, r.i], again), next_brings_the_food=q(got2, again)))
def net_say(net, Z, t):      # what she would say at look t, were she to speak (the sheet is lived through again)
    c = {k: Z[k][:t + 1] for k in ('x', 'snd', 'on', 'fl', 'tch')}; z, _ = net.cell(c['x'], torch.zeros(1, c['x'].shape[1], HZ, device=DEV)); return net.life(z, c)[2][t]
def grow(tag, seed, ups, breath=BR, n=2048):
    torch.manual_seed(seed); g = torch.Generator(device=DEV).manual_seed(seed); net = Talker().to(DEV); f0 = os.path.join(HERE, f'heard6_{seed}.pt'); f5 = os.path.join(HERE, f'heard5_{seed}.pt')
    if os.path.exists(f0): net.load_state_dict(torch.load(f0, map_location=DEV))
    else:
        if os.path.exists(f5): net.load_state_dict({k: v for k, v in torch.load(f5, map_location=DEV).items() if not k.startswith('img')}, strict=False)
        listen(net, g, steps=250 if os.path.exists(f5) else 700); torch.save(net.state_dict(), f0)
    [print('would say, never having spoken:', k, exam(net, way=k, mute=True), flush=True) for k in ('new', 'old')]; opt = torch.optim.Adam(net.parameters(), 1e-3); t0 = time.time(); H = []; print(tag, 'new wires', sum(p.numel() for p in net.parameters()), flush=True)
    for u in range(1, ups + 1):
        one_ = u <= 30; net.span = 1 if one_ else 2; Q.Room2.breath = .01 if one_ else breath; Q.Room2.kin = 0. if one_ else .75; Q.Room2.mobs = .6; Z, w = live(net, n, g); L = learn(net, opt, Z, g); net.span, Q.Room2.breath, Q.Room2.kin = 2, breath, .75
        if u % 10 == 0 or u == 1: hl, hn = Z['held'] & Z['list'], Z['held'] & ~Z['list']; W = Z['v'].sum(2); c = lambda m: round(float(W[m].mean()), 3); vh = (W > 0) & hl; print(u, f'{time.time() - t0:.0f}s', 'words a look: listened', c(hl), 'nobody', c(hn), 'within reach', c(~Z['held']), '| words in a call', round(float(W[vh].mean()), 2), '| understood', round(float((Z['heard'] >= 0)[vh].float().mean()), 3), 'which one?', round(float((Z['heard'] == -2)[vh].float().mean()), 3), 'the food', round(float((Z['heard'] == Z['food'])[vh].float().mean()), 3), '| guess err', round(L[0], 3), 'picture err', round(L[1], 3), 'noise', round(float(net.noise), 2), flush=True)
        if u % 25 == 0 or u == ups: e = {k: exam(net, way=k) for k in ('new', 'old', 'apart')}; H.append(dict(u=u, **e)); [print('   exam', k, x['first'], 'words', x['words_in_first'], 'within 12', x['handed_the_food_within_12'], 'after which one', x['after_which_one'], flush=True) for k, x in e.items()]; torch.save(net.state_dict(), os.path.join(HERE, f'talker_{tag}.pt'))
    json.dump(H, open(os.path.join(HERE, f'talker_{tag}.json'), 'w'), indent=1)
if __name__ == '__main__':
    if ARG[0] == 'grow': grow(ARG[1], int(ARG[2]), int(ARG[3]), float(ARG[4]) if len(ARG) > 4 else BR)
    else:
        n = int(ARG[2]) if len(ARG) > 2 else 4096; Q.Room2.breath = BR; net = Talker().to(DEV); net.load_state_dict(torch.load(os.path.join(HERE, f'talker_{ARG[1]}.pt'), map_location=DEV)); W_ = M.words(); R = {}
        for k in ('new', 'old', 'apart'): R[k] = exam(net, n, 99, k); print(k, R[k], flush=True); R['recorded ' + k] = exam(net, n, 99, k, words=W_); print('recorded', k, R['recorded ' + k], flush=True)
        for tw in ('mixed', 'wiped'): R[tw] = exam(net, n, 99, 'new', twin=tw); print(tw, R[tw], flush=True)
        for k in ('whole', 'one', 'parts'): R['speaker ' + k] = exam(net, n, 99, 'new', speaker=Q.Speaker(k)); print('without a mind:', k, R['speaker ' + k]['first'], flush=True)
        json.dump(R, open(os.path.join(HERE, f'exam5_{ARG[1]}.json'), 'w'), indent=1)
