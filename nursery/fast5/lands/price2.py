"""Second price: the kind is a hidden direction in the space of looks (a taste), which no single room can tell; short rooms, many of them.
The land: hands, the sign that counts (none | lamp | sound), what worth follows (this thing | this place | a taste: the thing that lies farthest along a hidden direction; under the sign the farthest the other way).   python price2.py N ROOMS S DIRECTIONS"""
import sys, torch, itertools
a_ = sys.argv[1:] + ['400', '16', '8', '1500'][len(sys.argv) - 1:]; N, R, S, B = (int(x) for x in a_[:4]); torch.set_num_threads(10); PERMS = torch.tensor([p for p in itertools.permutations(range(4))]); nz = torch.nn.functional.normalize
g0 = torch.Generator().manual_seed(77); DIR = nz(torch.randn(B, 8, generator=g0), dim=-1)      # the directions one who reasons keeps in mind
HP = torch.tensor([(sg, rd, g, sh) for sg in range(3) for rd in (0, 1) for g in range(3) for sh in ((1, 2) if sg else (1,))]); nP = len(HP); NP = HP[:, 0] * 2 + HP[:, 1]; per = torch.zeros(6).index_add_(0, NP, torch.ones(nP))
class Land:
    def __init__(s, n, seed, cross=None, sign=None, read=None):
        s.g = torch.Generator().manual_seed(seed); s.n = n; s.i = torch.arange(n); ri = s.ri; c = lambda v, k: ri(k) if v is None else torch.full((n,), v)
        s.cross, s.sign, s.read = c(cross, 2), c(sign, 3), c(read, 3); s.wire = torch.where((s.cross == 1)[:, None], PERMS[ri(24)], torch.arange(4)[None]); s.dir = nz(torch.randn(n, 8, generator=s.g), dim=-1); s.lamp, s.bell = ri(2), ri(2)
    def ri(s, k): return torch.randint(k, (s.n,), generator=s.g)
    def door(s): s.base = nz(torch.randn(s.n, 3, 8, generator=s.g), dim=-1); s.good, s.shift = s.ri(3), 1 + s.ri(2)
    def sense(s):
        s.lamp ^= torch.rand(s.n, generator=s.g) < .15; s.bell ^= torch.rand(s.n, generator=s.g) < .15; s.o = torch.rand(s.n, 3, generator=s.g).argsort(1); s.look = s.base[s.i[:, None], s.o]; c = s.state(s.sign); gd = (s.good + c * s.shift) % 3; z = (s.look * s.dir[:, None]).sum(2) * (1 - 2 * c)[:, None]
        s.best = torch.where(s.read == 0, (s.o == gd[:, None]).float().argmax(1), torch.where(s.read == 1, gd, z.argmax(1)))
    def state(s, sign): return torch.where(sign == 1, s.lamp, torch.where(sign == 2, s.bell, 0))
def sage(w, n, rule=True, hands=True, told=False, rooms=R):
    """wrong acts at every beat of every room, for one who keeps every possible land in mind"""
    q0 = (.5 * (PERMS == torch.arange(4)).all(1).float() + .5 / 24).expand(n, -1); a0 = torch.full((n, 6), 1 / 9.); d0 = torch.full((n, 3, B), 1 / 9 / B)
    if told: q0 = (PERMS[None] == w.wire[:, None]).all(2).float() + 1e-9; k = w.sign * 2 + w.read; a0 = (torch.arange(6)[None] == k[:, None]).float() * (w.read < 2)[:, None]; d0 = ((torch.arange(3)[None] == w.sign[:, None]) & (w.read == 2)[:, None]).float()[:, :, None] * torch.softmax(60 * (w.dir @ DIR.T), 1)[:, None]
    Q, na, nd = q0.clone(), a0.clone(), d0.clone(); wrong = torch.zeros(rooms, S)
    for r in range(rooms):
        w.door(); P = (na / per)[:, NP]; Dn = nd
        for t in range(S):
            w.sense(); c3 = torch.stack([w.state(torch.full((n,), sg)) for sg in range(3)], 1); gd = (HP[None, :, 2] + c3[:, HP[:, 0]] * HP[None, :, 3]) % 3; at = torch.where((HP[:, 1] == 0)[None, :, None], w.o[:, None] == gd[:, :, None], torch.arange(3)[None, None] == gd[:, :, None])      # n x hypotheses x places
            z = w.look @ DIR.T; hi, lo = z.argmax(1), z.argmin(1); bd = torch.where((c3 == 1)[:, :, None], lo[:, None], hi[:, None])      # n x sign x directions: the place this taste points to
            pay = (P[:, :, None] * at).sum(1) + torch.zeros(n, 3).scatter_add_(1, bd.reshape(n, -1), Dn.reshape(n, -1)); e = torch.cat([pay * 1.5 - .5, torch.zeros(n, 1)], 1); a = ((Q[:, :, None] * e[:, PERMS]).sum(1) + 1e-4 * torch.rand(n, 4, generator=w.g)).argmax(1)
            p = w.wire[w.i, a]; ok = p == w.best; wrong[r, t] = (~ok).float().mean(); Q = Q * ((PERMS[:, a].T == p[:, None]) + 1e-9); Q = Q / Q.sum(1, keepdim=True); tch = (p < 3)[:, None]; pp = p.clamp(max=2)
            P = torch.where(tch, P * torch.where(at[w.i, :, pp] == ok[:, None], 1., 1e-5), P); Dn = torch.where(tch[:, :, None], Dn * torch.where((bd == pp[:, None, None]) == ok[:, None, None], 1., .02), Dn); m = P.sum(1) + Dn.sum((1, 2)); P = P / m[:, None]; Dn = Dn / m[:, None, None]
        na, nd = (torch.zeros(n, 6).index_add_(1, NP, P), Dn) if rule else (a0, d0); Q = Q if hands else q0
    return wrong
if __name__ == '__main__':
    f = lambda w: ' '.join('%.2f' % float(x) for x in w.sum(1)); print(f'wrong beats of {S} in each of {R} rooms, {N} lives')
    for nm, kw in (('told the land at birth', dict(told=True)), ('learns the land', {}), ('forgets all but the hands', dict(rule=False)), ('forgets all at every door', dict(rule=False, hands=False))): w = sage(Land(N, 1), N, **kw); print(f'{nm:28s}', f(w), '| wrong at the first beat', ' '.join('%.2f' % float(x) for x in w[:, 0]), flush=True)
    for sg, rd in itertools.product(range(3), range(3)): a, b = (sage(Land(N // 2, 2, sign=sg, read=rd), N // 2, **kw) for kw in ({}, dict(rule=False, hands=False))); print(f"  sign {('none', 'lamp', 'sound')[sg]:5s} worth by {('thing', 'place', 'taste')[rd]:5s}", f(a), '(%.2f)' % float(b.sum(1).mean()), flush=True)
