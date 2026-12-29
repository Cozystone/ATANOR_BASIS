"""How a home's child learns (home3.py, RULE=rule_turn_bed): by day as in rule_turn.py; by night, before the evening is judged, what it did today and what its memory knows goes into its links.  Seat life, 05:05.
The night is ga's (the founder's proposal of 12-29), walked along the turned axes by the seat of memory (night/live/nights.py, used as it is).  Lying down, the child dreams ASKS times MANY rooms; in every one it wakes with an EMPTY memory, and the links learn to do there
  half    what it was inclined to do at a moment of this day at home, drawn by lot (KEPT moments a day are held until the night and then forgotten); nothing heard, nothing felt
  half    what it would do now, with the memory of this evening, when it is called by one of the names of its home: its own three things in any order, any belly.  Nobody says what is right: a home whose things bear other names teaches those (bed_names.py)
Seven nights with one evening's memory (bed_rule.py): called with an empty memory it goes to the thing that bears the name at home .34 -> .52 (that memory itself: .53), childhood +.001.
NIGHT (rate, told as Adam's: 1e-4), ASKS (60; 0: no night), MANY (32), KEPT (4096), NAMES=0 / MOMENTS=0: without that half"""
import os, torch, rule_turn, talk, nights; from torch.nn import functional as F
E, J, DEV, OP = rule_turn.E, rule_turn.learner.J, rule_turn.DEV, rule_turn.OP; NIGHT, ASKS, MANY, KEPT, NAMES, MOMENTS = float(os.environ.get('NIGHT', 1e-4)), int(os.environ.get('ASKS', 60)), int(os.environ.get('MANY', 32)), int(os.environ.get('KEPT', 4096)), os.environ.get('NAMES', '1') == '1', os.environ.get('MOMENTS', '1') == '1'; WID = [0, 1, 3]
class Learner(rule_turn.Learner):
    def __init__(s, *a): super().__init__(*a); s.day_, s.seen, s.walk, s.told_ = torch.zeros(KEPT, 55, device=DEV), 0, None, None
    def moment(s, x, chances):      # a look at home: 51 numbers and what it was inclined to do; every moment of the day is as likely as any other to be held at night
        k = s.seen if s.seen < KEPT else int(torch.randint(0, s.seen + 1, (1,), generator=s.g, device=DEV))
        if k < KEPT: s.day_[k] = torch.cat([x.flatten(), chances.flatten()])
        s.seen += 1
    def keep(s): return {**super().keep(), 'day': s.day_[:min(s.seen, KEPT)], 'seen': s.seen, 'walk': None if s.walk is None or s.walk.n == 0 else (s.walk.n, s.walk.m, s.walk.v)}
    def back(s, z):
        super().back(z)
        if 'day' in z: s.day_[:len(z['day'])] = z['day']; s.seen = z['seen']; s.walk = nights.Walk(s.T); z['walk'] and [setattr(s.walk, k, v) for k, v in zip(('n', 'm', 'v'), z['walk'])]
    def bed(s, life):
        n, g = min(s.seen, KEPT), s.g; words = [w for w in range(3) if life['heard'][w]] if NAMES else []; day = MOMENTS and n >= MANY; s.walk = s.walk or nights.Walk(s.T)
        if not ASKS or not (words or day): return
        k_ = min(sum(life['heard']), 60); off = (20 * torch.load('body/ear/mean0.pt', map_location=DEV) + k_ * (life['mean'][[w for w in range(3) if life['heard'][w]]].mean(0) if k_ else 0)) / (20 + k_); V = talk.voices()[1].to(DEV); things = life['base'].reshape(-1, 8)[:3].float(); own = {k: v.clone() for k, v in E.named(s.th).items()}; h = MANY // 2 if words and day else MANY; full = tuple(x.expand(1, h, *x.shape[2:]) for x in life['st'])
        def dream(k):
            X, W = [], []
            if day: q = s.day_[torch.randint(0, n, (h,), generator=g, device=DEV)]; x = q[:, :51].clone(); x[:, 24:32] = 0.; x[:, 33:51] = 0.; X.append(x); W.append(q[:, 51:55])
            if words:
                x = torch.zeros(h, 51, device=DEV); w = torch.tensor([WID[i] for i in words], device=DEV)[torch.randint(0, len(words), (h,), generator=g, device=DEV)]; x[:, :24] = things[torch.rand(h, 3, generator=g, device=DEV).argsort(1)].flatten(1); x[:, 32] = torch.rand(h, generator=g, device=DEV) * .8 + .2; x[:, 33] = 1.; x[:, 24:32] = 1.4 * F.normalize(V[w, torch.randint(0, V.shape[1], (h,), generator=g, device=DEV)] - off, dim=1); X.append(x)
                with torch.no_grad(): W.append(nights.beats(J, OP, own, x[None, None], full)[0, 0].softmax(1))
            return torch.cat(X)[None, None], torch.cat(W)[None, None]
        a, b = nights.night(J, OP, E.named, s.th, s.T, dream, steps=ASKS, rate=NIGHT, walk=s.walk); s.told_ = (float(a[0]), float(b[0])); s.p = E.named(s.th)
    def night(s, good): super().night(good); s.seen = 0; good or setattr(s, 'walk', nights.Walk(s.T))      # what was dreamt of is let go; after an evening that went wrong the nights begin anew too
