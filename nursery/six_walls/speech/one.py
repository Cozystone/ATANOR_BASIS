"""One mouth for all of it (12-30, speech).  No wire from the old brain, nothing told about the things in view, no reckoning of likeness.
Inborn: a sheet of sounds laid under looks (overlaid, 16 x 32) | one look held in mind, with one gate that opens or not | two places for words in a breath, in the order they are heard | a throat | a breath costs.
Learnt: under which key a look is laid, how firmly, WHEN the gate opens (only from what then feeds her), how the sheet sounds, and when to say nothing, the first word, the second, or both.
Two kinds of days, by turns: 'One' things of one colour with one name (absent.Room3: in arms the food or another thing may be under a cloth), 'Two' things of a colour and a shape with two words (pairs.Room2).
New in both: now and then somebody puts another thing into her hand (it does not feed), so that the last thing touched is not the last thing that fed; arms may last long; in a third of the days nobody listens.
   python one.py grow TAG SEED UPDATES      python one.py exam TAG [N]      python one.py home TAG [COPIES]"""
import os, sys, json, time; HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); ARG = sys.argv[1:]; HOME = bool(ARG) and ARG[0] == 'home'
if HOME: sys.argv = ['x', 'c', ARG[2] if len(ARG) > 2 else '192']; import home_mouth as H
sys.argv = ['x', 'none']; import torch, talker as A, pairs as Q, mouth as M, absent as Ab; from torch import nn; from torch.nn import functional as F
DEV, HZ, PAY, two = A.DEV, A.HZ, A.Q.PAY, A.two; BR = .02
class Voice(A.Talker):
    def __init__(s): super().__init__(); s.val = nn.Sequential(nn.Linear(HZ + 18 + 14, 64), nn.Tanh(), nn.Linear(64, 1)); s.when = nn.Sequential(nn.Linear(HZ + 19, 64), nn.Tanh(), nn.Linear(64, 4)); nn.init.zeros_(s.when[2].bias); s.when[2].bias.data[0] = -1.
    def out(s, z, m, priv): size = two(m).square().sum(-1).add(1e-6).sqrt(); wh = s.when(torch.cat([z, m, 4 * (size - .5), 4 * (priv[..., :1] - .5)], -1)); return s.throat(two(m)).flatten(-2) + s.own(z), wh, s.val(torch.cat([z, m, size, priv], -1))[..., 0]      # when to speak hears: her state, the two words as they sound in her mind and how loud each is, her belly
    def older(s, w):      # wires of the version before (no belly, loudness unscaled): the same mouth in the new form
        a = w['when.0.weight']
        if a.shape[1] == HZ + 18: n = torch.zeros(64, HZ + 19, device=a.device); n[:, :HZ + 16] = a[:, :HZ + 16]; n[:, HZ + 16:HZ + 18] = a[:, HZ + 16:] / 4; w = {**w, 'when.0.weight': n, 'when.0.bias': w['when.0.bias'] + a[:, HZ + 16:].sum(1) * .5}
        s.load_state_dict(w); return s
    def take(s, z, c): return (5 * s.hold(torch.cat([z, c['x'][..., 16:33]], -1))).sigmoid()[..., 0] * c['tch']
def put(s, k):      # somebody puts thing k into the hand of the lives sel: it is seen, felt and named like anything touched
    pos = (s.o == k[:, None]).long().argmax(1); one = F.one_hot(pos, 4).float(); return torch.cat([s.true[s.i, pos], one, one, PAY[(k - s.food) % 3][:, None] * 10], 1)
class Hands:      # what both kinds of days share
    hand, wait, p_hand, handy, fedk, ok = False, 0, .15, None, None, None
    def hands(s):
        s.fedk = torch.where((s.got == s.food_) & ~s.held, s.got, torch.full_like(s.got, -1) if s.fedk is None else s.fedk)      # the last thing that fed her within reach (for the examiner)
        k = (s.food + 1 + s.ri(2, s.n)) % 3
        if s.plan == 'train': s.handy = s.r(s.n) < .4 if s.handy is None else torch.where(s.r(s.n) < .05, s.r(s.n) < .4, s.handy); sel = ~s.held & s.handy & ((s.r(s.n) < s.p_hand) | (s.left <= 3)) & (s.t > 3)
        else: sel = torch.full((s.n,), bool(s.hand) and s.arms - 3 <= s.t - 1 < s.arms, device=DEV)
        s.felt = torch.where(sel[:, None], put(s, k), s.felt); s.met = torch.where(sel, k, s.met); return sel, k
class One(Hands, Ab.Room3):
    arms = property(lambda s: s.t2); breath = .01
    def __init__(s, n, g, **k): super().__init__(n, g, **k); s.vv, s.yy = torch.zeros(n, 2, device=DEV), torch.zeros(n, 16, device=DEV); s.said_w = torch.full((n, 2), -1, device=DEV); s.need = torch.zeros(n, dtype=torch.bool, device=DEV)
    def sense(s):
        n = s.n; z8 = torch.zeros(n, 8, device=DEV)
        if s.plan != 'train': on = super().sense()
        else:
            s.left = s.left - 1; sw = s.left <= 0; s.held = s.held ^ sw; s.left = torch.where(sw, torch.where(s.held, 5 + s.ri(8, n) + (s.r(n) < .35) * s.ri(34, n), 5 + s.ri(9, n)), s.left); s.mob = torch.where(sw, s.r(n) < .7, s.mob); s.list = torch.where(sw, s.r(n) < .67, s.list); ch = sw & (s.r(n) < .5); s.o = torch.where(ch[:, None], s.r(n, 3).argsort(1), s.o); u = s.r(n); s.food = torch.where(s.held & (s.r(n) < .004), (s.food + 1 + s.ri(2, n)) % 3, s.food); s.gone = torch.where(sw, torch.where(s.held & (u < .4), s.food, torch.where(s.held & (u < .55), (s.food + 1 + s.ri(2, n)) % 3, -1)), s.gone)
            s.true = s.base[s.i[:, None], s.o]; s.look = s.true * (s.o != s.gone[:, None])[..., None]; s.snd = torch.where((s.mob & ~s.held)[:, None], s.say(s.met), z8); s.lg, s.st = M.think(M.u1(s.look), M.u1(s.store), M.u1(torch.zeros(n, device=DEV)), M.u1(s.snd), M.u1(s.felt), s.st); s.lg = s.lg[0]; on = (s.snd.abs().sum(1) > 0).float()
            s.priv = torch.cat([s.store[:, None], s.held.float()[:, None], (s.held & s.list).float()[:, None], s.left[:, None] / 24., s.lg.softmax(1), F.one_hot(s.food, 3).float().gather(1, s.o), (s.gone == s.food).float()[:, None], (s.gone >= 0).float()[:, None]], 1)
        s.snd = torch.cat([s.snd, z8], 1); s.x = torch.cat([s.snd, s.felt, on[:, None], s.store[:, None], s.vv, s.yy / 2, torch.zeros(n, 4, device=DEV), (s.felt.abs().sum(1) == 0).float()[:, None]], 1); s.priv = torch.cat([s.priv, torch.zeros(n, 1, device=DEV)], 1); return on
    def step(s, v, y):
        if s.wait: v = v * (not s.arms <= s.t < s.arms + s.wait)
        s.food_ = s.food.clone(); a = (v.sum(1) > 0).float(); rw = super().step(a, torch.where(v[:, :1] > 0, y[:, :8], y[:, 8:])) - s.breath * (v.sum(1) - a); s.vv, s.yy = v, y * v.repeat_interleave(8, 1); s.hands(); return rw
class Two(Hands, Q.Room2):
    arms, hide = 48, None
    look = property(lambda s: s._look); true = property(lambda s: s._true)
    @look.setter
    def look(s, v): now = s.held & ~s.was; s.gone = torch.where(s.held, torch.where(now, {'food': s.food, 'other': (s.food + 1) % 3}.get(s.hide, torch.full_like(s.food, -1)), s.gone), -1); s.was = s.held.clone(); s._true = v; s._look = v * (s.o != s.gone[:, None])[..., None]
    def __init__(s, n, g, **k): s.was = torch.zeros(n, dtype=torch.bool, device=DEV); s.gone = torch.full((n,), -1, device=DEV); super().__init__(n, g, **k)
    def sense(s):
        was = s.held.clone(); on = super().sense(); s.priv = torch.cat([s.priv, torch.ones(s.n, 1, device=DEV)], 1)
        if s.plan == 'train': s.haz = s.haz.clamp(max=.12); s.left = torch.where(s.held & ~was, 6 + s.ri(10, s.n) + (s.r(s.n) < .35) * s.ri(30, s.n), s.left)      # arms last as long as on the other days: else she is put down before she is hungry and no call is worth its breath
        return on
    def step(s, v, y):
        if s.wait: v = v * (not s.arms <= s.t < s.arms + s.wait)
        s.food_ = s.food.clone(); s._look = s._true; rw = super().step(v, y); sel, k = s.hands(); s.was_kind = torch.where(sel[:, None], s.kinds[s.i, k], s.was_kind); return rw
@torch.no_grad()
def live(net, n, g, T=80, mute=False, speaker=None, twin=None, room=None, **k):
    w = (room or One)(n, g, **k); z, S = net.born(n); keys = 'x snd on fl tch priv v y lp val rw held heard food list said need fed pic store gone'.split(); Z = {q: [] for q in keys}
    if isinstance(w, Q.Room2): w.meant = torch.cat([w.name[:, :3].roll(1, 1), w.name[:, 3:].roll(1, 1)], 1) if twin == 'mixed' else w.name
    for t in range(T):
        if twin == 'wiped' and t == w.arms: z, S = net.born(n)
        on = w.sense(); fl = w.felt[:, :8]
        if t == w.arms and w.plan == 'exam': w.ok = w.fedk == w.food
        c = dict(x=A.sight(w.x), snd=w.snd, on=on, fl=fl, tch=(fl.abs().sum(1) > 0).float(), priv=w.priv); _, z = net.cell(c['x'][None], z); S, _, p, m0 = net.look(S, z[0], c); m, wh, val = net.out(z[0], m0, w.priv); v = Q.speak(wh, g) * (not mute); y = m + net.noise * torch.randn(n, 16, generator=g, device=DEV); v, y = speaker(w, t, v, y) if speaker else (v, y); held, food, lis, store, gone = w.held.clone(), w.food.clone(), w.list.clone(), w.store.clone(), w.gone.clone(); rw = w.step(v, y); j0 = torch.zeros(n, dtype=torch.long, device=DEV)
        c.update(v=v, y=y, lp=Q.logp(m, wh, y, v, net.noise, A.zero(j0), j0), val=val, rw=rw, held=held, heard=w.heard_as, food=food, list=lis, said=w.said_w, need=w.need, fed=(w.felt[:, 16] > 0).float()[:, None] * w.felt[:, :8], pic=p, store=store, gone=gone); [Z[q].append(c[q]) for q in Z]
    if w.ok is not None: w.at_new = w.ok
    return {q: torch.stack(a) for q, a in Z.items()}, w
A.live = lambda *a, **k: live(*a, **{'room': Two, **k}); Q.Room2, TwoRoom = Two, Two; LK = 'x snd on fl tch priv v y lp val rw fed'.split()
def exam1(net, n=2048, seed=88, way='true', words=None, room=None, hide='food', hand=False, wait=0, twin=None, more=24):      # one name
    C = type('R', (room or One,), dict(hide=hide, hand=hand, wait=wait)); b = C.t2; g = torch.Generator(device=DEV).manual_seed(seed); Z, r = live(net, n, g, T=b + wait + more, plan='exam', way=way, words=words, room=C, twin=twin); sel = r.at_new; h, v = Z['heard'][b + wait:], Z['v'][b + wait:].sum(2); at = torch.arange(more, device=DEV)[:, None].expand(more, n); f = torch.where(v > 0, at, 999).amin(0); did = f < 999; f = f.clamp(max=more - 1); hh = h[f, r.i]; new, old = Z['food'][b], r.old; q = lambda m: round(float(m[sel].float().mean()), 3)
    return dict(found=round(float(sel.float().mean()), 2), called=q(did), new_food=q(did & (hh == new)), old_food=q(did & (hh == old)), third=q(did & (hh >= 0) & (hh != new) & (hh != old)), not_understood=q(did & (hh < 0)), words=round(float(v[f, r.i][did & sel].mean()), 2) if (did & sel).any() else None, first_at=round(float(f[did & sel].float().mean()), 1) if (did & sel).any() else None, calls_by_six=[round(float((x > 0)[:, sel].float().mean()), 2) for x in v.split(6)], in_reach=round(float((Z['v'][8:b].sum(2) > 0).float().mean()), 3), belly_end=round(float(Z['store'][-1][sel].mean()), 2))
def exam2(net, n=2048, seed=88, way='new', **k): keep = {q: getattr(Two, q) for q in ('hand', 'wait', 'hide')}; [setattr(Two, q, k.pop(q)) for q in list(k) if q in keep]; e = A.exam(net, n, seed, way, **k); [setattr(Two, q, x) for q, x in keep.items()]; return e
def short2(e): return dict(food=e['first']['food'], both=e['first_words']['both'], words=e['words_in_first'], within12=e['handed_the_food_within_12'], after=e['after_which_one']['words_before'], then=e['after_which_one']['words_next'], brings=e['after_which_one']['next_brings_the_food'])
def short1(e): return {k: e[k] for k in ('new_food', 'old_food', 'third', 'not_understood', 'called', 'words', 'calls_by_six')}
def listen(net, g, n=2048, steps=450):
    t0 = time.time(); keep = ('x', 'snd', 'on', 'fl', 'tch', 'fed'); Zs = [{k: a for k, a in live(net, n, g, mute=True, room=R)[0].items() if k in keep} for R in (One, Two)]; opt = torch.optim.Adam(net.parameters(), 3e-3)
    for u in range(1, steps + 1):
        Z = Zs[u % 2]; q = torch.randint(0, n, (512,), generator=g, device=DEV); c = {k: a[:, q] for k, a in Z.items()}; z, _ = net.cell(c['x'], torch.zeros(1, 512, HZ, device=DEV)); G, p, _ = net.life(z, c); gl, il = A.losses(net, G, p, c); loss = gl + 4 * il; opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(net.parameters(), 1.); opt.step()
        if u % 100 < 2 or u == steps: tk = net.take(z, c); fd = c['x'][..., 32] > 0; print('listening', u, f'{time.time() - t0:.0f}s', ('one ', 'two ')[u % 2], 'words guessed: error', round(float(gl), 3), '| what feeds pictured: error', round(float(il), 3), '| the gate: fed', round(float(tk[fd & (c['tch'] > 0)].mean()), 2), 'touched, not fed', round(float(tk[~fd & (c['tch'] > 0)].mean()), 2), flush=True)
def grow(tag, seed, ups, frm=None, n=2048):
    torch.manual_seed(seed); g = torch.Generator(device=DEV).manual_seed(seed); net = Voice().to(DEV); f0, f6 = os.path.join(HERE, f'heard7_{seed}.pt'), os.path.join(HERE, f'heard6_{seed}.pt'); mine = net.state_dict()
    if frm: net.older(torch.load(os.path.join(HERE, frm), map_location=DEV))
    elif os.path.exists(f0): net.older(torch.load(f0, map_location=DEV))
    else:
        if os.path.exists(f6): net.load_state_dict({k: v for k, v in torch.load(f6, map_location=DEV).items() if v.shape == mine[k].shape and k.split('.')[0] in ('cell', 'key', 'gate', 'keep', 'throat')}, strict=False)
        listen(net, g); torch.save(net.state_dict(), f0)
    [print('never having spoken, two words would be:', k, exam2(net, way=k, mute=True), flush=True) for k in ('new', 'old')]; opt = torch.optim.Adam(net.parameters(), 1e-3); t0 = time.time(); H = []; print(tag, 'wires', sum(p.numel() for p in net.parameters()), flush=True)
    for u in range(1, ups + 1):
        R = (One, Two)[u % 3 > 0]; One.breath = Two.breath = min(BR, .008 + (BR - .008) * max(0, u - 30) / 40); Two.mobs, Two.kin = .6, .75; Z, w = live(net, n, g, room=R); L = A.learn(net, opt, {k: Z[k] for k in LK}, g); One.breath = Two.breath = BR
        if u % 9 in (0, 1): hl, hn = Z['held'] & Z['list'], Z['held'] & ~Z['list']; W = Z['v'].sum(2); c = lambda m: round(float(W[m].mean()), 3); vh = (W > 0) & hl; q = lambda m: round(float(m[vh].float().mean()), 3); print(u, f'{time.time() - t0:.0f}s', R.__name__, 'words a look: listened', c(hl), 'nobody', c(hn), 'reach', c(~Z['held']), '| words in a call', round(float(W[vh].mean()), 2), '| the food', q(Z['heard'] == Z['food']), 'another', q((Z['heard'] >= 0) & (Z['heard'] != Z['food'])), 'which one?', q(Z['heard'] == -2), 'nothing', q(Z['heard'] == -1), '| guess', round(L[0], 3), 'picture', round(L[1], 3), 'noise', round(float(net.noise), 2), flush=True)
        if u % 25 == 0 or u == ups:
            e = dict(u=u, hidden=exam1(net), hand=exam1(net, hand=True), nobody=exam1(net, way='nobody', more=48), new=exam2(net, way='new'), old=exam2(net, way='old'), apart=exam2(net, way='apart')); H.append(e); torch.save(net.state_dict(), os.path.join(HERE, f'one_{tag}.pt')); [print('   ', k, short1(e[k]), flush=True) for k in ('hidden', 'hand', 'nobody')]; [print('   ', k, short2(e[k]), flush=True) for k in ('new', 'old', 'apart')]
    json.dump(H, open(os.path.join(HERE, f'one_{tag}.json'), 'w'), indent=1)
if __name__ == '__main__':
    net = Voice().to(DEV); One.breath = Two.breath = BR
    if ARG[0] == 'grow': grow(ARG[1], int(ARG[2]), int(ARG[3]), ARG[4] if len(ARG) > 4 else None); sys.exit()
    net.older(torch.load(ARG[1] if ARG[1].endswith('.pt') else os.path.join(HERE, f'one_{ARG[1]}.pt'), map_location=DEV)); n = int(ARG[2]) if len(ARG) > 2 else (192 if HOME else 2048); R = {}
    if HOME:
        class HomeOne(One, H.Home): pass
        room, name = HomeOne, f'home_one_{ARG[1]}.json'; torch.set_num_threads(4)
    else: room, name = One, f'exam7_{ARG[1]}.json'
    for k, a in dict(seen=dict(hide=None), hidden=dict(), hidden_names_mixed=dict(way='mixed'), another_thing_in_hand_last=dict(hand=True), mouth_stopped_15=dict(wait=15), mouth_stopped_40=dict(wait=40), nobody_listens=dict(way='nobody', more=48), listened_as_long=dict(more=48), memory_wiped=dict(twin='wiped')).items(): R[k] = exam1(net, n, 99, room=room, **a); print(f'{k:27s}', short1(R[k]), 'belly', R[k]['belly_end'], flush=True)
    if not HOME:
        W_ = M.words(); R['recorded'] = exam1(net, n, 99, words=W_); print('hidden, recorded voices    ', short1(R['recorded']), flush=True)
        for k in ('new', 'old', 'apart'): R[k] = exam2(net, n, 99, k); print('two words:', f'{k:6s}', short2(R[k]), flush=True)
        for t_, a in dict(recorded=dict(words=W_), mixed=dict(twin='mixed'), wiped=dict(twin='wiped'), hidden=dict(hide='food'), hand=dict(hand=True), whole_table=dict(speaker=Q.Speaker('whole')), one_word_table=dict(speaker=Q.Speaker('one')), two_tables=dict(speaker=Q.Speaker('parts'))).items(): R['new ' + t_] = exam2(net, n, 99, 'new', **a); print('two words, never named:', f'{t_:15s}', short2(R['new ' + t_]), flush=True)
    json.dump(R, open(os.path.join(HERE, name), 'w'), indent=1)
