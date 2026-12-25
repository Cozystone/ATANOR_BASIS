"""What can be won in a life of many rooms (gate 5, second half): one who reasons perfectly, with and without what earlier rooms taught.
The land (drawn at birth, the same for the whole life): hands (which act leads to which place), the sign that counts (none | lamp | sound), what worth follows (this very thing | this very place | a kind: most of one hidden measure).
The room (a new one every S seconds): three things never seen, which thing or place is good here, how the sign turns it.   python price.py N ROOMS S"""
import sys, torch, itertools
N, R, S = (int(x) for x in (sys.argv[1:4] + ['1500', '8', '16'][len(sys.argv) - 1:])); torch.set_num_threads(8)
PERMS = torch.tensor([p for p in itertools.permutations(range(4))])      # act -> place, 3 = nothing
class Land:
    def __init__(s, n, seed, cross=None, sign=None, read=None):
        s.g = torch.Generator().manual_seed(seed); s.n = n; ri = lambda k, *z: torch.randint(k, (n, *z), generator=s.g); s.i = torch.arange(n)
        s.cross = ri(2) if cross is None else torch.full((n,), cross); s.sign = ri(3) if sign is None else torch.full((n,), sign); s.read = ri(3) if read is None else torch.full((n,), read)
        s.wire = torch.where((s.cross == 1)[:, None], PERMS[ri(24)], torch.arange(4)[None]); s.ax = ri(16); s.lamp, s.bell = ri(2), ri(2)
    def door(s):
        ri = lambda k, *z: torch.randint(k, (s.n, *z), generator=s.g); s.base = torch.nn.functional.normalize(torch.randn(s.n, 3, 8, generator=s.g), dim=-1); s.good, s.shift = ri(3), 1 + ri(2)
    def sense(s):
        s.lamp ^= torch.rand(s.n, generator=s.g) < .15; s.bell ^= torch.rand(s.n, generator=s.g) < .15; s.o = torch.rand(s.n, 3, generator=s.g).argsort(1); s.look = s.base[s.i[:, None], s.o]
        s.best = pays(s.look, s.o, s.lamp, s.bell, s.sign, s.read, s.good, s.shift, s.ax).float().argmax(1)
def pays(look, o, lamp, bell, sign, read, good, shift, ax):      # is the thing at each place the good one, under this rule?
    c = torch.where(sign == 1, lamp, torch.where(sign == 2, bell, 0)); g = (good + c * shift) % 3; z = look.gather(2, (ax // 2)[:, None, None].expand(-1, 3, 1))[..., 0] * (1 - 2 * ((ax % 2 + c) % 2))[:, None]
    return torch.where((read == 0)[:, None], o == g[:, None], torch.where((read == 1)[:, None], torch.arange(3)[None] == g[:, None], z == z.amax(1, keepdim=True)))
HY = [(sg, rd, g, sh, 0) for sg in range(3) for rd in (0, 1) for g in range(3) for sh in ((1, 2) if sg else (1,))] + [(sg, 2, 0, 1, a) for sg in range(3) for a in range(16)]
NAT = {}; at = torch.tensor([NAT.setdefault((h[0], h[1], h[4]), len(NAT)) for h in HY]); nn = len(NAT); per = torch.zeros(nn).index_add_(0, at, torch.ones(len(HY)))      # the land a hypothesis belongs to, how many rooms are possible in it
natp = torch.tensor([1 / 9 / (16 if k[1] == 2 else 1) for k in NAT]); HT = torch.tensor(HY)
def sage(w, n, keep_rule=True, keep_hands=True, told=False, rooms=R):
    """wrong beats in every room"""
    P0 = natp.expand(n, -1); Q0 = (.5 * (PERMS == torch.arange(4)).all(1).float() + .5 / 24).expand(n, -1); m = len(HY); wrong = torch.zeros(rooms, S)
    if told: P0 = torch.stack([torch.tensor(1. * ((k[0] == w.sign) & (k[1] == w.read) & ((k[1] != 2) | (k[2] == w.ax))).numpy()) if False else ((k[0] == w.sign) & (k[1] == w.read) & (torch.tensor(k[1] != 2) | (k[2] == w.ax))).float() for k in NAT], 1); Q0 = (PERMS[None] == w.wire[:, None]).all(2).float()
    nat, Q = P0.clone(), Q0.clone()
    for r in range(rooms):
        w.door(); P = (nat / per)[:, at]
        for t in range(S):
            w.sense(); ex = lambda v: v[:, None].expand(-1, m).reshape(-1); f = lambda v: v[:, None].expand(-1, m, *v.shape[1:]).reshape(-1, *v.shape[1:]); hh = lambda j: HT[:, j][None].expand(n, -1).reshape(-1)
            pay = pays(f(w.look), f(w.o), ex(w.lamp), ex(w.bell), hh(0), hh(1), hh(2), hh(3), hh(4)).view(n, m, 3); e = torch.cat([(P[:, :, None] * pay).sum(1) * 1.5 - .5, torch.zeros(n, 1)], 1); q = (Q[:, :, None] * e[:, PERMS]).sum(1); a = (q + 1e-4 * torch.rand(n, 4, generator=w.g)).argmax(1)
            p = w.wire[w.i, a]; ok = p == w.best; wrong[r, t] = (~ok).float().mean(); Q = Q * (PERMS[:, a].T == p[:, None]); Q = Q / Q.sum(1, keepdim=True).clamp(min=1e-9); tch = p < 3
            lik = torch.where(pay[w.i, :, p.clamp(max=2)] == ok[:, None], 1., 1e-6); P = torch.where(tch[:, None], P * lik, P); P = P / P.sum(1, keepdim=True)
        nat = torch.zeros(n, nn).index_add_(1, at, P) if keep_rule else P0.clone(); Q = Q if keep_hands else Q0.clone()
    return wrong
if __name__ == '__main__':
    f = lambda w: ' '.join('%.2f' % float(x) for x in w.sum(1)); print(f'wrong beats of {S} in each of {R} rooms, {N} lives')
    for nm, kw in (('told the land at birth', dict(told=True)), ('learns the land', {}), ('forgets all but the hands', dict(keep_rule=False)), ('forgets all but the rule', dict(keep_hands=False)), ('forgets all at every door', dict(keep_rule=False, keep_hands=False))): print(f'{nm:28s}', f(sage(Land(N, 1), N, **kw)), flush=True)
    print('by land, one who learns it (forgetful one in brackets, mean of all rooms)')
    for sg, rd in itertools.product(range(3), range(3)): a, b = (sage(Land(600, 2, sign=sg, read=rd), 600, **kw) for kw in ({}, dict(keep_rule=False, keep_hands=False))); print(f"  sign {('none', 'lamp', 'sound')[sg]:5s} worth by {('thing', 'place', 'kind')[rd]:5s}", f(a), '(%.2f)' % float(b.sum(1).mean()), flush=True)
