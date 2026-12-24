"""Rooms whose LAW is drawn, not picked from a list (12-24 evening, the one-life main line).
A life's law:  which moment counts (nothing | lamp | sound | ..)  x  for each state of that moment an independent simple rule (a look | a place | one signed measure ..)  x  change (never | once | often)  x  hands (straight | crossed).
OPEN draws from nothing/lamp/sound/lamp-and-sound and look/place/measure: tens of thousands of laws. SIXTEEN is the old nursery (the lived pairings of drawrooms). Lamp and sound flicker in every life whether they matter or not.
Kinds never in either rearing (exam only): the moment is my own hunger | a slow clock | what I last ate well; the rule is two measures together | the odd one out."""
import torch, infant2 as I
from infant2 import DEV, K, D, W, GAIN, PERMS, Base
from torch.nn import functional as F
NONE, LAMP, SOUND, BOTH, HUNGER, CLOCK, AFTER = range(7); LOOK, PLACE, MEAS, TWO, ODD = range(5)
class WL(Base):
    """law: dict of per-life tensors, or None to draw from s.nursery"""
    nursery, fixed = 'open', None
    def start(s):
        n = s.n; f = s.fixed or {}; pick = lambda p: torch.multinomial(torch.tensor(p, device=DEV).expand(n, -1), 1, generator=s.g)[:, 0]; full = lambda x: torch.full((n,), x, device=DEV)
        if s.nursery != 'sixteen' or f:
            s.when = pick(dict(nosound=[.4, .6, 0., 0.], nolamp=[.4, 0., .6, 0.]).get(s.nursery, [.25, .3, .3, .15])); att = lambda: pick(dict(noplace=[.5, 0., .5], nomeasure=[.5, .5, 0.]).get(s.nursery, [.34, .33, .33])); s.att = torch.stack([att() for _ in range(4)], 1); s.idx = s.ri(3, n, 4); s.ax = s.ri(2 * D, n, 4); s.turn, s.cross = pick([.4, .3, .3]), s.r(n) < .5
        else:      # the sixteen lived pairings: look | place | lamp with look | one measure; what changes and how the hands are wired as they were lived
            import drawrooms as R; c = torch.tensor(R.LIVED, device=DEV)[s.ri(len(R.LIVED), n)]; w = c // 6; s.when = torch.where(w == 2, LAMP, NONE); a = torch.tensor([LOOK, PLACE, LOOK, MEAS], device=DEV)[w]; s.att = a[:, None].expand(-1, 4).clone(); g = s.ri(3, n); st = s.ri(2, n) + 1; s.idx = torch.stack([g, (g + st) % 3, g, g], 1); s.ax = s.ri(2 * D, n, 4); s.turn, s.cross = c // 2 % 3, c % 2 == 1
        if f:
            if 'when' in f: s.when = full(f['when'])
            if 'att' in f: s.att = full(f['att'])[:, None].expand(-1, 4).clone()
            if 'turn' in f: s.turn = full(f['turn'])
            if 'cross' in f: s.cross = full(f['cross']).bool()
            st = s.ri(2, n) + 1; s.idx = torch.stack([s.idx[:, 0], (s.idx[:, 0] + st) % 3, s.idx[:, 2], s.idx[:, 3]], 1)      # the two states must differ, else the moment would not count
        s.ax2 = (s.ax + 2 * (1 + s.ri(D - 1, n, 4)) + s.ri(2, n, 4)) % (2 * D); s.wire = torch.where(s.cross[:, None], PERMS[s.ri(24, n)], torch.arange(K + 1, device=DEV)[None])
        s.base = s.looks(K); s.lampnow, s.bell = s.r(n) < .5, s.r(n) < .5; s.tone = F.normalize(torch.randn(n, 2, W, generator=s.g, device=DEV), dim=-1); s.hop = torch.zeros(n, dtype=torch.long, device=DEV); s.hopby = s.ri(2, n) + 1; s.turnat = s.ri(24, n) + 20; s.fresh = s.oddat = None; s.quiet = s.r(n) < .3
    def sense(s):
        n = s.n; new = ((s.turn == 1) & (s.t == s.turnat)) | ((s.turn == 2) & (s.r(n) < 1 / 16)); sh = 1 + s.ri(K - 1, n); s.idx = torch.where(new[:, None], (s.idx + sh[:, None]) % K, s.idx); s.ax = torch.where(new[:, None], (s.ax + 1 + s.ri(2 * D - 1, n)[:, None]) % (2 * D), s.ax)
        s.lampnow ^= s.r(n) < .15; s.bell ^= s.r(n) < .15; s.lamp = s.lampnow.float(); s.sound = s.tone[s.i, s.bell.long()] * (~(s.quiet & (s.when != SOUND) & (s.when != BOTH)))[:, None]; s.o = s.order(); x = s.base[s.i[:, None], s.o]
        if s.t % 4 == 0 or s.fresh is None: s.fresh = (s.r(n, K, D) * 2 - 1) * .6; tw = s.looks(2); s.oddat = s.ri(K, n); s.pair = torch.where((torch.arange(K, device=DEV)[None] == s.oddat[:, None])[:, :, None], tw[:, :1], tw[:, 1:]) + .05 * torch.randn(n, K, D, generator=s.g, device=DEV)
        c = torch.where(s.when == LAMP, s.lampnow, torch.where(s.when == SOUND, s.bell, torch.where(s.when == HUNGER, s.store < .5, torch.where(s.when == CLOCK, torch.full_like(s.bell, s.t // 8 % 2 == 1), torch.zeros_like(s.bell))))).long() + (s.when == BOTH) * (s.lampnow.long() + 2 * s.bell.long()); s.c = c
        s.anow = s.att[s.i, c]; ns = torch.where(s.when == NONE, 1, torch.where(s.when == BOTH, 4, torch.where(s.when == AFTER, 1, 2))); free = ((s.att >= MEAS) | (torch.arange(4, device=DEV)[None] >= ns[:, None])).all(1)      # things are new every fourth beat only if no state of this life goes by looks or places (fixed 12-24 17:31)
        s.look = torch.where((s.anow == ODD)[:, None, None], s.pair, torch.where(free[:, None, None], s.fresh, x)); s.v = s.worth(s.idx, s.ax, s.ax2); s.best = s.v.argmax(1); s.probe = torch.full((n,), s.t >= 24, device=DEV)
    def worth(s, idx, ax, ax2):
        i, c, a = s.i, s.c, s.anow; k = (idx[i, c] + s.hop * (s.when == AFTER)) % K; one = lambda q: s.look[i, :, q[i, c] // 2] * (1 - 2. * (q[i, c] % 2))[:, None]; z = one(ax); z = torch.where((a == TWO)[:, None], z + one(ax2), z); ar = torch.arange(K, device=DEV)[None]
        hit = torch.where((a == LOOK)[:, None], s.o == k[:, None], torch.where((a == PLACE)[:, None], ar == k[:, None], torch.where((a == ODD)[:, None], ar == s.oddat[:, None], z == z.amax(1, keepdim=True)))); return torch.where(hit, GAIN, -GAIN / 2)
    def eff(s, a): return s.wire[s.i, a]
    def step(s, a): good = (s.eff(a) == s.best) & (s.when == AFTER); out = super().step(a); s.hop = s.hop + good * s.hopby; return out
def room(name, **f): return type('L_' + name, (WL,), dict(fixed=f))
NEW = dict(clock_look=dict(when=CLOCK, att=LOOK, turn=0, cross=0), after_look=dict(when=AFTER, att=LOOK, turn=0, cross=0), after_place=dict(when=AFTER, att=PLACE, turn=0, cross=0), two_measures=dict(when=NONE, att=TWO, turn=0, cross=0), odd_one=dict(when=NONE, att=ODD, turn=0, cross=0), two_measures_X=dict(when=NONE, att=TWO, turn=0, cross=1))
OLD = dict(look=dict(when=NONE, att=LOOK, turn=0, cross=0), place_once_X=dict(when=NONE, att=PLACE, turn=1, cross=1), lamp_look_X=dict(when=LAMP, att=LOOK, turn=0, cross=1), measure_X=dict(when=NONE, att=MEAS, turn=0, cross=1), lamp_look_often=dict(when=LAMP, att=LOOK, turn=2, cross=0))
SOUNDS = dict(sound_look=dict(when=SOUND, att=LOOK, turn=0, cross=0), sound_place=dict(when=SOUND, att=PLACE, turn=0, cross=0), sound_measure=dict(when=SOUND, att=MEAS, turn=0, cross=0), sound_look_X=dict(when=SOUND, att=LOOK, turn=0, cross=1), sound_place_X=dict(when=SOUND, att=PLACE, turn=0, cross=1))
LAMPS = dict(lamp_look=dict(when=LAMP, att=LOOK, turn=0, cross=0), lamp_place=dict(when=LAMP, att=PLACE, turn=0, cross=0), lamp_measure=dict(when=LAMP, att=MEAS, turn=0, cross=0), lamp_place_X=dict(when=LAMP, att=PLACE, turn=0, cross=1))
@torch.no_grad()
def knower(f, n=512, seed=3):
    """one who knows this law's form and finds only its particulars: the ceiling"""
    g = torch.Generator(device=DEV).manual_seed(seed); I.Base.floor = .2; w = room('k', **f)(n, g, True); a_, wh = f['att'], f['when']; two = wh not in (NONE, AFTER)
    if a_ in (LOOK, PLACE): H = [((g0, (g0 + st) % 3), (0, 0), 0) for g0 in range(3) for st in ((1, 2) if two else (0,))]
    elif a_ == MEAS: H = [((0, 0), (x, y), 0) for x in range(2 * D) for y in (range(2 * D) if two else (0,))]
    elif a_ == TWO: H = [((0, 0), (x, x), y) for x in range(2 * D) for y in range(2 * D) if y // 2 > x // 2]
    else: H = [((0, 0), (0, 0), 0)]
    m = len(H); I_ = torch.tensor([[*h[0], 0, 0] for h in H], device=DEV); X_ = torch.tensor([[*h[1], 0, 0] for h in H], device=DEV); Y_ = torch.tensor([[h[2]] * 4 for h in H], device=DEV); P = torch.full((n, m), 1. / m, device=DEV); Q = torch.full((n, 24), 1. / 24, device=DEV) if f['cross'] else (PERMS == torch.arange(K + 1, device=DEV)).all(1).float().expand(n, -1).clone(); dr = (0., .02, .06)[f['turn']]; ok = []
    for t in range(I.L):
        w.sense(); U = torch.stack([w.worth(I_[h][None].expand(n, -1), X_[h][None].expand(n, -1), Y_[h][None].expand(n, -1)) for h in range(m)], 1); e_ = (P[:, :, None] * F.pad(U, (0, 1))).sum(1); q = (Q[:, :, None] * e_[:, PERMS]).sum(1); a = (q + 1e-5 * torch.rand(n, K + 1, generator=g, device=DEV)).argmax(1); vv = w.v.clone(); ok.append(w.eff(a) == w.best); r, e, _, _, _ = w.step(a); j = e.clamp(max=K - 1)
        lik = torch.where(U[w.i, :, j] == vv[w.i, j][:, None], 1., .02); P = torch.where((e < K)[:, None], P * lik, P); P = P / P.sum(1, keepdim=True); P = (1 - dr) * P + dr / m; Q = Q * (PERMS[:, a].T == e[:, None]).float().clamp(min=1e-4); Q = Q / Q.sum(1, keepdim=True)
    I.Base.floor = 0.; return torch.stack(ok)[24:].float().mean().item()
GROUPS = dict(OLD=OLD, LAMP=LAMPS, SOUND=SOUNDS, NEW=NEW)
if __name__ == '__main__':
    for grp, d in GROUPS.items():
        for k, f in d.items(): print(f'{grp} {k:18s} knower {knower(f):.2f}', flush=True)
