"""A child's world of a few places that stay (12-30 05:45, seat life; the lead's decision of 05:36: 'make the world true').  Until now an outing threw her for a minute into a universe of its own: things never seen, words never heard, never to be met again; with links untouched that alone wiped the names of home (.75 -> .30, ten minutes to mend: doorway.py C).
  'ㅈ'  home: red, blue, yellow = moloo, keeto, bola        'ㅁ'  the yard        'ㅇ'  the house next door
Each has three things and three names of its own, that never change; one name means one thing everywhere; whoever comes back finds the place as it was left (which thing feeds, where they stand), for nothing happens there while nobody is there.  Food moves as at home, one touch in thirty, by lot; what is touched is named; nobody calls (TELL).
One ear for all places: every word is heard against the running mean of all the words known so far, as the home hears (home_room.Home.ear), so with new words the old ones shift a little.
Words 0 1 3 and the colours of home are the child's; the other six words and colours were picked so that no two of the nine are alike (the farthest first): a parent does not call two things nearly the same.
A walker says  w.enter(who)  after every making (copies' own numbers); FIRST: what home is like for a copy that has never been in any of them (role, o, mean, heard of a saved life)."""
import torch, home_room as H, infant2 as I, eye8
from infant2 import DEV
from torch.nn import functional as F
def nine():      # -> words (numbers of the recordings), their sounds 9 x 9 x 8, colours 9 x 3
    if H.Home.V is None: H.Home(1, torch.Generator(device=DEV).manual_seed(0), True)
    import sys; old = list(sys.path); sys.path.insert(0, 'body'); import talk; sys.path[:] = old; V = talk.voices()[1].to(DEV); M = V.mean(1); hear = lambda ks: F.normalize(M[ks] - M[ks].mean(0), dim=1); W = [0, 1, 3]
    while len(W) < 9: W.append(max((k for k in range(12) if k not in W), key=lambda k: -float((hear(W + [k]) @ hear(W + [k]).T - 2 * torch.eye(len(W) + 1, device=DEV)).max())))
    pot = [[.1, 1., .2], [.1, 1., 1.], [1., .1, 1.], [1., 1., 1.], [1., .45, .05], [.5, .1, 1.], [.5, 1., .1], [1., .4, .6], [.1, .55, 1.], [.1, 1., .6], [1., .1, .5], [.6, .6, 1.]]; C = [list(c) for c in H.COL]; see = lambda c: eye8.look(torch.tensor(c, device=DEV))
    while len(C) < 9: C.append(max((c for c in pot if c not in C), key=lambda c: -float((see(C) @ see([c])[0]).max())))
    return W, V[W], torch.tensor(C, device=DEV)
class Spot(H.Home):
    N, NINE, EAR, FIRST = 0, None, {}, None
    came = property(lambda s: getattr(None, 'only the home of home_room has this'))      # so that hasattr(w, 'came') says no
    def start(s):
        super().start()
        if Spot.NINE is None: Spot.NINE = nine()
        s.base = eye8.look(Spot.NINE[2][3 * s.N:3 * s.N + 3].expand(s.n, 3, 3).clone()); s.mean9, s.heard9 = torch.zeros(s.n, 9, 8, device=DEV), torch.zeros(s.n, 9, dtype=torch.long, device=DEV)
    def ear(s, said, which):
        on = said >= 0; k = 3 * s.N + said.clamp(min=0); x = Spot.NINE[1][k, which]; s.heard9[s.i, k] += on.long(); s.mean9[s.i, k] += ((x - s.mean9[s.i, k]) / s.heard9[s.i, k].clamp(1, 20)[:, None]) * on[:, None]; kn = (s.heard9 > 0).float(); c = s.heard9.sum(1).clamp(max=60).float()[:, None]; a = 3 * s.N; s.mean, s.heard = s.mean9[:, a:a + 3].clone(), s.heard9[:, a:a + 3].clone()
        return 1.4 * F.normalize(x - (20 * H.Home.M0 + c * (s.mean9 * kn[..., None]).sum(1) / kn.sum(1, keepdim=True).clamp(min=1)) / (20 + c), dim=1) * on[:, None]
    def enter(s, who):
        for row, j in enumerate(who.tolist()):
            old, ear = s.HERE.get(j), Spot.EAR.get(j)
            if old: s.settle(row, *old)
            elif s.N == 0 and Spot.FIRST: f_ = Spot.FIRST; s.role[row], s.o[row] = f_['role'], f_['o']
            if ear: s.mean9[row], s.heard9[row] = ear[0].mean9[ear[1]], ear[0].heard9[ear[1]]
            elif Spot.FIRST: s.mean9[row, :3], s.heard9[row, :3] = Spot.FIRST['mean'], torch.as_tensor(Spot.FIRST['heard'], device=DEV)
            s.HERE[j] = Spot.EAR[j] = (s, row)
        return s
    @staticmethod
    def forget(): [k.HERE.clear() for k in (Hut, Yard, Next)]; Spot.EAR.clear()
class Hut(Spot): N, HERE = 0, {}
class Yard(Spot): N, HERE = 1, {}
class Next(Spot): N, HERE = 2, {}
for k_, c_ in (('ㅈ', Hut), ('ㅁ', Yard), ('ㅇ', Next)): assert k_ not in I.WORLDS, k_; I.WORLDS[k_] = c_; I.FLOOR[k_] = .5
