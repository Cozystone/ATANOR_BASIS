"""kinds_room.py (12-30 10:05, speech; the lead's order of 09:47, step 2): THE HOMES WHERE ONLY HALF OF WHAT IS SEEN MATTERS, as rooms for I.WORLDS (same home as mouth/kinds_np.py, which is numpy).
Six kinds, three in view for 2 to 6 looks.  A look (8 numbers) has two halves of four ; in the rooms of her childhood the first four were a thing's shape, the last four its colour.  One half is the kind: names and food go by it.  The other half says nothing: every view deals its six values anew over the six kinds, so with names and food hidden both halves look just the same.
One kind feeds (+.3).  At one meal in 1/HAZ the food moves to a kind that is not in view, and somebody says its name once, with the lamp.  Every touch is named.  Nothing hurts.  Belly .05 a look, as at home.
Every visit is another home: new values, new names.  Values near HELD (four directions at right angles in either half) are never lived with: the exams are made of those.
    letters   빛  the colour is the kind, names are true      꼴  the shape is the kind, names are true (must grow the other way)
              막  colour is the kind for food ; just as many words, but any of the six by lot      귀  colour is the kind for food ; no word at all, no lamp
              맘 먹  the same two where the shape is the kind       섞  names true, which half by lot in every home (the links cannot know it ; only how to find it out)"""
import torch, infant2 as I
from torch.nn import functional as F
from infant2 import DEV, K, D, W
KT = 6; HELD = torch.linalg.qr(torch.randn(2, 4, 4, generator=torch.Generator().manual_seed(7)))[0].transpose(1, 2).to(DEV)      # half, direction, 4
unit = lambda x: F.normalize(x, dim=-1)
class Kinds(I.Base):
    HALF, SAYS, HAZ, TALK, MEAL, BELLY, VMIN, VMAX, WIDE = 1, 'kind', 1 / 8, 0., .3, .05, 2, 6, .7      # HALF: which half is the kind (0 the first four, shape ; 1 the last four, colour ; None by lot) ; SAYS: kind | any | none ; TALK: how often somebody says a name by the way ; WIDE: how near a value lived with may come to one kept for the exams
    def rn(s, *z): return torch.randn(*z, generator=s.g, device=DEV)
    def apart(s, h):      # six values of a half for every life: none nearer than .5 to another, none near those kept for the exams
        c = unit(s.rn(s.n, 240, 4)); ok = torch.einsum('nki,ndi->nkd', c, HELD[h]).amax(2) < s.WIDE; out = []
        for _ in range(KT): j = ok.float().argmax(1); v = c[s.i, j]; out.append(v); ok = ok & (torch.einsum('nki,ni->nk', c, v) < .5)
        return torch.stack(out, 1)
    def start(s):
        n = s.n; z = lambda v=0: torch.full((n,), v, dtype=torch.long, device=DEV); s.drain = torch.full((n,), float(s.BELLY), device=DEV); s.half = s.ri(2, n) if s.HALF is None else z(s.HALF); s.kinds, s.others = s.apart(s.half), s.apart(1 - s.half); c = unit(s.rn(n, KT + 6, W)); s.words = c; s.food, s.tell, s.met = s.ri(KT, n), z(-1), z(-1); s.left = z(); s.tab = torch.zeros(n, 3, dtype=torch.long, device=DEV); s.seen = torch.zeros(n, 3, D, device=DEV); s.named, s.meals, s.moves = z(), z(), z(); s.deal(torch.ones(n, dtype=torch.bool, device=DEV))
    def paint(s, k, o):      # n m 4 twice -> n m 8: size one, a little shaken ; the kind lies in the half that is the kind in this home
        x = torch.where(s.half.view(-1, 1, 1) == 0, torch.cat([k, o], 2), torch.cat([o, k], 2)); return unit(unit(x) + .15 * s.rn(*x.shape) / 8 ** .5)
    def deal(s, m):      # another view for the lives in m
        o = s.others.gather(1, s.r(s.n, KT).argsort(1)[..., None].expand(-1, -1, 4)); tab = s.r(s.n, KT).argsort(1)[:, :3]; look = s.paint(s.kinds, o).gather(1, tab[..., None].expand(-1, -1, D)); s.tab = torch.where(m[:, None], tab, s.tab); s.seen = torch.where(m[:, None, None], look, s.seen); s.left = torch.where(m, s.VMIN + s.ri(s.VMAX - s.VMIN + 1, s.n), s.left)
    def tone(s, w): return 1.4 * unit(s.words[s.i, w.clamp(min=0)] + .3 * s.rn(s.n, W) / 8 ** .5) * (w >= 0).float()[:, None]
    def sense(s):
        s.look = s.seen; lamp = s.tell >= 0; w = torch.where(lamp, s.tell, s.met); lot = s.ri(KT, s.n)
        if s.TALK: w = torch.where(~lamp & (s.r(s.n) < s.TALK), s.ri(KT, s.n), w)
        w = torch.where(w >= 0, lot, w) if s.SAYS == 'any' else w; deaf = s.SAYS == 'none'; s.sound = s.tone(torch.full_like(w, -1) if deaf else w); s.lamp = lamp.float() * (0. if deaf else 1.); s.v = (s.tab == s.food[:, None]).float() * s.MEAL; there = s.v.amax(1) > 0; s.best = torch.where(there, s.v.argmax(1), -1); s.probe = there & (s.t >= 8)
    def step(s, a):
        e = a; at = s.tab[s.i, e.clamp(max=K - 1)]; out = super().step(a); s.met = torch.where(e < K, at, -1); fed = s.met == s.food; s.named = s.named + (s.met >= 0); s.meals = s.meals + fed; go = fed & (s.r(s.n) < s.HAZ); r = s.r(s.n, KT).scatter(1, s.tab, -1.); s.food = torch.where(go, r.argmax(1), s.food); s.tell = torch.where(go, s.food, -1); s.moves = s.moves + go; s.left = s.left - 1; s.deal(s.left <= 0); return out
    # ---- the exams are made of the values kept for them
    def strangers(s):      # three values of either half out of the four kept ones, in an order by lot, a little beside them: of the half that is the kind here, and of the other
        q = lambda h: unit(HELD[h].gather(1, s.r(s.n, 4).argsort(1)[:, :3, None].expand(-1, -1, 4)) + .1 * s.rn(s.n, 3, 4) / 2); return q(s.half), q(1 - s.half)
for k_, kw in (('빛', dict(HALF=1)), ('꼴', dict(HALF=0)), ('막', dict(HALF=1, SAYS='any')), ('귀', dict(HALF=1, SAYS='none')), ('맘', dict(HALF=0, SAYS='any')), ('먹', dict(HALF=0, SAYS='none')), ('섞', dict(HALF=None))): assert k_ not in I.WORLDS, k_; I.WORLDS[k_] = type('Kinds_' + '_'.join(f'{a}{b}' for a, b in kw.items()), (Kinds,), kw); I.FLOOR[k_] = 1 / 3
import os
for x_ in os.environ.get('KINDSET', '').split(): setattr(Kinds, x_.split('=')[0], type(getattr(Kinds, x_.split('=')[0]))(float(x_.split('=')[1])))      # KINDSET='HAZ=.25 TALK=.1'
