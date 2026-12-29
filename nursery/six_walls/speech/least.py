"""The least mouth (12-30, speech; the lead asked whether the mouth needs a sheet of its own: it does not).
WHAT to call:  the thing her own hand wants most among what she sees.  When her hand would rather rest, she has nothing to say.   (her old brain; nothing learnt here)
ITS NAME:      the board that links the senses, read backwards: the sound heard together with the touch of such a look.  Laid by the board's own law: raw look x raw sound, its own surprise, the two old gates of her own brain.   (this life; nothing learnt here)
WHEN:          one small gate: her thinking core, her belly, whether something is in her hand, how loud the name sounds in her, how much she called and was touched lately.   (all that is learnt here)
What it is learnt from: the change of her own wholeness (her belly) at every look, less a breath for each word.  Nothing else: that somebody listens, understands or is pleased is no gain in itself.
Not in it: calling for what is out of sight (it does not know how).
   python least.py grow TAG SEED UPDATES | exam TAG [N] | home TAG [COPIES] | read [N]"""
import os, sys, json, time; HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); ARG_ = sys.argv[1:]; HOME = bool(ARG_) and ARG_[0] == 'home'
if HOME: sys.argv = ['x', 'c', ARG_[2] if len(ARG_) > 2 else '192']; import home_mouth as H
sys.argv = ['x']; import one as O, torch, talker as A, pairs as Q, mouth as M; from torch import nn; from torch.nn import functional as F
DEV, One, Two, two = O.DEV, O.One, O.Two, A.two; GW = [M.P[k][0].float() for k in M.P if k.startswith('gate')][:2]; HC = GW[0].shape[1]; PACE = (.5, 3.); BR = .02; NOISE = .15; LAW = os.environ.get('LAW', 'B'); unit = lambda x: x / (x.square().sum(-1, keepdim=True) + .01).sqrt()
class Board:      # only the part of na's board that is needed: the look touched x the sound heard with it.  B: one number of content, "this happened"; C: the sound itself as content of the patch of looks
    def __init__(s, n): s.S = torch.zeros(n, 2, 8, 8, device=DEV) if LAW == 'B' else torch.zeros(n, 16, 8, device=DEV)
    def lay(s, h, felt, snd):
        fl = felt[:, :8]; u = unit(fl); g = h @ GW[0].T + GW[1]; keep = (g[:, 1] + PACE[1]).sigmoid(); firm = 2 * (g[:, 0] + PACE[0]).sigmoid()
        if LAW == 'B': tp = u[:, None, :, None] * unit(two(snd))[:, :, None]; s.S = s.S * keep[:, None, None, None] + (firm[:, None] * (1 - (s.S * tp).sum((2, 3))) * (two(snd).abs().sum(2) > 0))[..., None, None] * tp
        else: s.S = s.S * keep[:, None, None] + ((snd - (s.S @ u[..., None])[..., 0]) * (firm * (snd.abs().sum(1) > 0))[:, None])[..., None] * u[:, None]
    def name(s, look): u = unit(look); return torch.einsum('nwls,nl->nws', s.S, u).flatten(1) * (1.4 if LAW == 'B' else 1.) if look.dim() == 2 else torch.stack([s.name(look[:, k]) for k in range(look.shape[1])], 1)
    if LAW == 'C': name = lambda s, look: torch.einsum('nsl,n...l->n...s', s.S, unit(look))
class Least(nn.Module):
    def __init__(s): super().__init__(); s.when = nn.Sequential(nn.Linear(HC + 6, 16), nn.Tanh(), nn.Linear(16, 4)); s.val = nn.Sequential(nn.Linear(HC + 6 + 14, 64), nn.Tanh(), nn.Linear(64, 1)); nn.init.zeros_(s.when[2].bias); s.when[2].bias.data[0] = -1.
def lpv(wh, v): c = v.sum(-1) > 0; lw = wh[..., 1:].log_softmax(-1); k = torch.where(v[..., 0] > 0, torch.where(v[..., 1] > 0, 2, 0), 1); return torch.where(c, F.logsigmoid(wh[..., 0]) + lw.gather(-1, k[..., None])[..., 0], F.logsigmoid(-wh[..., 0]))      # to call at all, then the first word, the second or both (as Q.speak draws it)
@torch.no_grad()
def live(net, n, g, T=80, mute=False, speaker=None, twin=None, room=None, **k):
    w = (room or One)(n, g, **k); B = Board(n); tr = torch.zeros(n, 2, device=DEV); Z = {q: [] for q in 'x priv v lp can val rw held heard food list said need store'.split()}; i = torch.arange(n, device=DEV); w.board = B
    if isinstance(w, Q.Room2): w.meant = torch.cat([w.name[:, :3].roll(1, 1), w.name[:, 3:].roll(1, 1)], 1) if twin == 'mixed' else w.name
    for t in range(T):
        if twin == 'wiped' and t == w.arms: B, tr = Board(n), tr * 0
        w.sense(); h = w.st[0][0].float(); tch = (w.felt[:, :8].abs().sum(1) > 0).float()
        if t == w.arms and w.plan == 'exam': w.ok = w.fedk == w.food
        B.lay(h, w.felt, w.snd); j = w.lg.argmax(1); can = (j < 3).float(); m = B.name(w.look[i, j.clamp(max=2)]) * can[:, None]; loud = two(m).square().sum(-1).add(1e-6).sqrt(); tr = torch.stack([tr[:, 0], .9 * tr[:, 1] + tch], 1); x = torch.cat([h, 4 * (w.store[:, None] - .5), 1 - tch[:, None], 4 * (loud - .7), tr[:, :1] - 1, tr[:, 1:] / 4 - 1], 1)
        wh = net.when(x); val = net.val(torch.cat([x, w.priv], 1))[:, 0]; v = Q.speak(wh, g) * can[:, None] * (not mute); y = (1.4 * F.normalize(two(m), dim=2)).flatten(1) + NOISE * torch.randn(n, 16, generator=g, device=DEV); v, y = speaker(w, t, v, y) if speaker else (v, y); held, food, lis, store = w.held.clone(), w.food.clone(), w.list.clone(), w.store.clone(); rw = w.step(v, y); tr[:, 0] = .9 * tr[:, 0] + (v.sum(1) > 0)
        c = dict(x=x, priv=w.priv, v=v, lp=lpv(wh, v), can=can, val=val, rw=rw, held=held, heard=w.heard_as, food=food, list=lis, said=w.said_w, need=w.need, store=store); [Z[q].append(c[q]) for q in Z]
    if w.ok is not None: w.at_new = w.ok
    return {q: torch.stack(a) for q, a in Z.items()}, w
def learn(net, opt, Z, g, epochs=3, parts=8, gam=.9, lam=.8):
    T, n = Z['val'].shape; adv = torch.zeros(T, n, device=DEV); last = nv = torch.zeros(n, device=DEV); R = Z['rw'] * 10
    for t in reversed(range(T)): d = R[t] + gam * nv - Z['val'][t]; last = d + gam * lam * last; adv[t] = last; nv = Z['val'][t]
    ret = adv + Z['val']; c = Z['can'] > 0; adv = (adv - adv[c].mean()) / (adv[c].std() + 1e-6); fl = {k: Z[k].flatten(0, 1) for k in ('x', 'priv', 'v', 'lp', 'can')}; ad, rt = adv.flatten(), ret.flatten()
    for _ in range(epochs):
        for q in torch.randperm(T * n, generator=g, device=DEV).chunk(parts): lp = lpv(net.when(fl['x'][q]), fl['v'][q]); k = (lp - fl['lp'][q]).clamp(-5, 5).exp(); val = net.val(torch.cat([fl['x'][q], fl['priv'][q]], 1))[:, 0]; loss = -(torch.min(k * ad[q], k.clamp(.8, 1.2) * ad[q]) * fl['can'][q]).sum() / fl['can'][q].sum().clamp(min=1) + .5 * F.mse_loss(val, rt[q]); opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(net.parameters(), 1.); opt.step()
O.live = live; A.live = lambda *a, **k: live(*a, **{'room': Two, **k})
@torch.no_grad()
def reading(n=1024, room=None, seed=5, **k):      # no mouth at all: is the name of each of the three things right, read backwards, at the moment she is taken in arms
    g = torch.Generator(device=DEV).manual_seed(seed); w = (room or One)(n, g, plan='exam', **k); B = Board(n); O_ = torch.zeros(n, 2, device=DEV), torch.zeros(n, 16, device=DEV)
    for t in range(w.arms + 1): w.sense(); B.lay(w.st[0][0].float(), w.felt, w.snd); w.step(*O_)
    if isinstance(w, Q.Room2): lk = torch.stack([torch.cat([w.sh[w.i, w.kinds[:, k, 1]], w.co[w.i, w.kinds[:, k, 0]]], 1) for k in range(3)], 1); r = B.name(lk).view(n, 3, 2, 8); c = torch.einsum('nkwd,njd->nkwj', F.normalize(r, dim=3), F.normalize(w.name, dim=2)); ix = torch.stack([w.kinds[:, :, 0], 3 + w.kinds[:, :, 1]], 2); ix = torch.where(w.flip[:, None, None], ix.flip(2), ix); ok = (c.argmax(3) == ix) & (c.amax(3) > .6); return dict(the_called_kind_both_words=round(float(ok[:, 0].all(1).float().mean()), 3), one_of_them=round(float((ok[:, 0].sum(1) == 1).float().mean()), 3), loud=round(float(r.norm(dim=3).mean()), 2))
    r = B.name(w.base)[..., :8]; c = torch.einsum('nks,njs->nkj', F.normalize(r, dim=2), F.normalize(w.meant, dim=2)); I3 = torch.arange(3, device=DEV); return dict(all_three=round(float(((c.argmax(2) == I3) & (c.amax(2) > .6)).float().mean()), 3), nearest=round(float((c.argmax(2) == I3).float().mean()), 3), the_food=round(float(((c.argmax(2) == I3) & (c.amax(2) > .6))[w.i, w.food].float().mean()), 3), loud=round(float(r.norm(dim=2).mean()), 2))
def grow(tag, seed, ups, n=2048):
    torch.manual_seed(seed); g = torch.Generator(device=DEV).manual_seed(seed); net = Least().to(DEV); opt = torch.optim.Adam(net.parameters(), 2e-3); t0 = time.time(); H_ = []; print(tag, 'law', LAW, 'wires learnt in the mouth', sum(p.numel() for p in net.when.parameters()), 'core', HC, flush=True)
    for u in range(1, ups + 1):
        R = (One, Two)[u % 2]; One.breath = Two.breath = min(BR, .005 + (BR - .005) * max(0, u - 20) / 30); Z, w = live(net, n, g, room=R); learn(net, opt, Z, g); One.breath = Two.breath = BR
        if u % 9 in (0, 1): hl, hn = Z['held'] & Z['list'], Z['held'] & ~Z['list']; W = Z['v'].sum(2); c = lambda m: round(float(W[m].mean()), 3); vh = (W > 0) & hl; q = lambda m: round(float(m[vh].float().mean()), 3); print(u, f'{time.time() - t0:.0f}s', R.__name__, 'words a look: listened', c(hl), 'nobody', c(hn), 'reach', c(~Z['held']), '| words in a call', round(float(W[vh].mean()), 2), '| the food', q(Z['heard'] == Z['food']), 'another', q((Z['heard'] >= 0) & (Z['heard'] != Z['food'])), 'which one?', q(Z['heard'] == -2), 'nothing', q(Z['heard'] == -1), '| looks in arms at which her hand would rest', round(1 - float(Z['can'][Z['held']].mean()), 3), flush=True)
        if u % 25 == 0 or u == ups:
            e = dict(u=u, seen=O.exam1(net, hide=None), hand=O.exam1(net, hand=True, hide=None), nobody=O.exam1(net, way='nobody', more=48, hide=None), new=O.exam2(net, way='new'), old=O.exam2(net, way='old')); H_.append(e); torch.save(net.state_dict(), os.path.join(HERE, f'least_{tag}.pt')); [print('   ', k, O.short1(e[k]), flush=True) for k in ('seen', 'hand', 'nobody')]; [print('   ', k, O.short2(e[k]), flush=True) for k in ('new', 'old')]
    json.dump(H_, open(os.path.join(HERE, f'least_{tag}.json'), 'w'), indent=1)
if __name__ == '__main__':
    One.breath = Two.breath = BR; One.hide = None
    if ARG_[0] == 'grow': grow(ARG_[1], int(ARG_[2]), int(ARG_[3])); sys.exit()
    if ARG_[0] == 'read': n = int(ARG_[1]) if len(ARG_) > 1 else 1024; W_ = M.words(); [print('law', LAW, k, f(), flush=True) for k, f in (('one word', lambda: reading(n)), ('one word, recorded', lambda: reading(n, words=W_)), ('two words, never named', lambda: reading(n, Two, way='new')), ('two words, named before', lambda: reading(n, Two, way='old')), ('two words, never named, recorded', lambda: reading(n, Two, way='new', words=W_)))]; sys.exit()
    net = Least().to(DEV); net.load_state_dict(torch.load(os.path.join(HERE, f'least_{ARG_[1]}.pt'), map_location=DEV)); n = int(ARG_[2]) if len(ARG_) > 2 else (192 if HOME else 2048); R = {}
    if HOME:
        class HomeOne(One, H.Home): pass
        room, name = HomeOne, f'home_least_{ARG_[1]}.json'; torch.set_num_threads(4); print('reading without a mouth', reading(n, HomeOne), flush=True)
    else: room, name = One, f'exam_least_{ARG_[1]}.json'
    for k, a in dict(seen=dict(), names_mixed=dict(way='mixed'), another_thing_in_hand_last=dict(hand=True), mouth_stopped_40=dict(wait=40), nobody_listens=dict(way='nobody', more=48), listened_as_long=dict(more=48), memory_wiped=dict(twin='wiped'), food_out_of_sight=dict(hide='food')).items(): R[k] = O.exam1(net, n, 99, room=room, **{'hide': None, **a}); print(f'{k:27s}', O.short1(R[k]), 'belly', R[k]['belly_end'], flush=True)
    if not HOME:
        W_ = M.words(); R['recorded'] = O.exam1(net, n, 99, words=W_, hide=None); print('recorded voices            ', O.short1(R['recorded']), flush=True)
        for k in ('new', 'old', 'apart'): R[k] = O.exam2(net, n, 99, k); print('two words:', f'{k:6s}', O.short2(R[k]), flush=True)
        for t_, a in dict(recorded=dict(words=W_), mixed=dict(twin='mixed'), wiped=dict(twin='wiped')).items(): R['new ' + t_] = O.exam2(net, n, 99, 'new', **a); print('two words, never named:', f'{t_:15s}', O.short2(R['new ' + t_]), flush=True)
    json.dump(R, open(os.path.join(HERE, name), 'w'), indent=1)
