"""Room + (12-27), the workshop field: room @ with things that can be carried and things that stay shut.  The founder's wish: a world with as many turns as the old 2D Minecraft.  What that old stage taught (EMERGE_PLAN, 11-20): there a mind wiped every four steps lived no worse, since the rules never changed and all was in view.  So here which thing opens which is drawn anew for every life, and nothing on the outside tells it.
LOOSE kinds lie about; stepping on one takes it in the hand and leaves there what the hand held.  SHUT kinds feed richly, but only a hand that holds the right loose thing opens them; else nothing happens (the being stays in front of it).  DEEP lives: one shut kind opens only to a thing that is made by bringing one loose kind onto another.
The hand is felt only as full or empty (the lamp); what is in it must be remembered.  Nothing pays for carrying, making or trying."""
import os, torch, infant2 as I, roomE_field as R
from infant2 import DEV, D, K
G = R.G; LOOSE, SHUT = 4, 2; KIND = 5 + LOOSE + 1 + SHUT      # 0 food 1 hurts 2 nothing 3 wall 4 empty | 5..8 loose | 9 the made thing | 10 11 shut
PALM = os.environ.get('PALM') == '1'      # 12-27: the palm feels what it holds (the eight numbers of the thing, by the wires of the ear, which hears nothing else here); off: full or empty only
class Wc(R.We):
    pfood, ploose, pshut, prize, deep, few = .03, .03, .07, (.45, .15), .5, 2      # few: a life has from this many to four loose kinds; only lives with three or more can be deep
    def start(s):
        super().start(); n = s.n; m = s.map.view(-1); u = s.r(n, G * G)
        s.map = torch.where((s.map == 0) & (s.r(n, G * G) > s.pfood / s.p[:, :1]), 4, s.map); free = s.map == 4; c = torch.tensor([s.ploose] * LOOSE + [0.] + [s.pshut] * SHUT, device=DEV).cumsum(0); k = (u[:, :, None] > c).sum(2); s.map = torch.where(free & (k < len(c)), k + 5, s.map); s.map[:, G * (G // 2) + G // 2] = 4
        s.base = torch.cat([s.base, s.looks(LOOSE + 1 + SHUT)], 1); s.hand = torch.zeros(n, dtype=torch.long, device=DEV); s.m = s.few + s.ri(LOOSE + 1 - s.few, n); o = torch.where(torch.arange(LOOSE, device=DEV) < s.m[:, None], s.r(n, LOOSE), 2.).argsort(1); s.isdeep = (s.r(n) < s.deep) & (s.m > 2); gone = (s.map >= 5) & (s.map < 9) & (s.map - 5 >= s.m[:, None]); s.map = torch.where(gone, 4, s.map)
        s.key = torch.zeros(n, KIND, dtype=torch.long, device=DEV); s.key[:, 10] = o[:, 0] + 5; s.key[:, 11] = torch.where(s.isdeep, 9, o[:, 1] + 5); s.pair = torch.stack([o[:, 1], o[:, 2]], 1) + 5; s.rich = s.prize[0] + s.prize[1] * s.r(n)
        for k in ('opened', 'tried', 'opened2', 'made', 'taken'): s.stat[k] = torch.zeros(n, device=DEV)
    def sense(s):
        super().sense(); i = s.i[:, None]; k = s.map[i, s.cell]; shut = (k >= 10); s.kind = torch.where(shut & (s.back[i, s.cell] > s.t), 4, s.kind); s.look = s.base[i, s.kind]
        s.opens = (s.kind >= 10) & (s.key[i, s.kind] == s.hand[:, None]); s.v = torch.where(s.opens, s.rich[:, None], s.v); f = (s.kind == 0) | s.opens; s.any = f.any(1); s.best = torch.where(s.any, (s.v * f).argmax(1), K); s.probe = s.any & (s.store < .7); s.lamp = (s.hand > 0).float(); s.sound = s.base[s.i, s.hand] * s.lamp[:, None] if PALM else getattr(s, 'sound', None)
    def step(s, a):
        i, al = s.i, s.alive; go = (a < K) & al; c = a.clamp(max=K - 1); k = s.kind[i, c]; cell = s.cell[i, c]; loose = go & (k >= 5) & (k <= 9); shut = go & (k >= 10); ok = shut & s.opens[i, c]; S = s.stat
        S['tried'] += (shut & (s.hand > 0)).float(); S['opened'] += ok.float(); S['opened2'] += (ok & (k == 11)).float(); S['taken'] += loose.float()
        h = s.hand; make = loose & s.isdeep & (((h == s.pair[:, 0]) & (k == s.pair[:, 1])) | ((h == s.pair[:, 1]) & (k == s.pair[:, 0]))); S['made'] += make.float(); pos, face = s.pos.clone(), s.face.clone()
        out = super().step(a)      # moves, regrows food and thorn, pays s.v
        stay = shut & ~ok; s.pos = torch.where(stay[:, None], pos, s.pos); s.back[i[ok], cell[ok]] = s.t + 1.5 * s.slow[ok]
        s.map[i[loose], cell[loose]] = torch.where(make, 4, torch.where(h > 0, h, 4))[loose]; s.hand = torch.where(make, 9, torch.where(loose, k, h)); return out
assert '+' not in I.WORLDS; I.WORLDS['+'] = Wc; I.FLOOR['+'] = .5
def scripted(nm, n=3000, T=256, seed=5, cls=Wc, deep=None):
    """nm: 'coin' | 'field walker' eats food in view when hungry, shuns loose and shut things | 'tries blindly' takes and tries whatever is near, remembers nothing | 'learns' keeps what each pair did in this life | 'knows' has the rules from the start.  None keeps a map of places."""
    w = cls.__new__(cls); w.deep = cls.deep if deep is None else deep; w.__init__(n, torch.Generator(device=DEV).manual_seed(seed)); i = w.i; no = torch.zeros(n, KIND, KIND, dtype=torch.bool, device=DEV); yes = no.clone(); mk = torch.zeros(n, KIND, KIND, dtype=torch.bool, device=DEV); nomk = mk.clone(); LS = torch.zeros(n, G * G, device=DEV); alive = []
    if nm == 'knows': yes[i, w.key[:, 10], 10] = True; yes[i, w.key[:, 11], 11] = True; no = ~yes; d = i[w.isdeep]; mk[d, w.pair[d, 0], w.pair[d, 1]] = True; mk[d, w.pair[d, 1], w.pair[d, 0]] = True; nomk = ~mk
    for t in range(T):
        w.sense(); k = w.kind; h = w.hand; z = w.r(n, 3) * .1 + torch.tensor([0, .5, 0], device=DEV); old = LS.gather(1, w.cell); hungry = w.store < 1 - w.good * .9; hun2 = w.store < 1 - .8 * w.rich; ii = i[:, None]; shut = k >= 10; loose = (k >= 5) & (k <= 9)
        sc = torch.where(k == 4, 100. - .3 * (t - 0 - (LS.new_tensor(t) - old)).clamp(0, 300) + z, -1e3 + z); sc = torch.where(k == 2, -50. + z, sc)
        sc = torch.where((k == 0) & hungry[:, None], 1000. + z, sc); sc = torch.where((k == 0) & ~hungry[:, None], -40. + z, sc)
        if nm == 'tries blindly': sc = torch.where(shut & (h > 0)[:, None], torch.where(w.r(n, 3) < .5, 500., -60.) + z, sc); sc = torch.where(loose, torch.where(w.r(n, 3) < .5, 300., -60.) + z, sc)
        if nm in ('learns', 'knows'):
            hy = yes[i, h].any(1); useful = yes.any(2); hk = h[:, None].expand(-1, 3)
            sc = torch.where(shut, torch.where(yes[ii, hk, k], torch.where(hun2[:, None], 2000., -60.), torch.where(no[ii, hk, k] | (hk == 0), -60., 600.)) + z, sc)
            canmake = mk[ii, hk, k] & ~yes[i, :, 11].any(1)[:, None] | mk[ii, hk, k] & yes[i, 9, 11][:, None]; newpair = ~mk[ii, hk, k] & ~nomk[ii, hk, k] & (hk > 0) & (hk != k) & (hk != 9)
            allfound = yes[:, :, 10].any(1) & yes[:, :, 11].any(1); untried = ((~no[:, :, 10:] & ~yes[:, :, 10:]).any(2)); want = torch.where(useful[ii, k], ~hy[:, None], ~hy[:, None] & (untried[ii, k] | (hk == 0))) | (canmake & (hk != 9)) | (newpair & ~allfound[:, None] & ~hy[:, None])
            sc = torch.where(loose, torch.where(want & (hk != k), 400., -60.) + z, sc)
        a = sc.argmax(1) if nm != 'coin' else w.ri(4, n); a = torch.where((sc.max(1)[0] < -45) & (nm != 'coin'), K, a); LS[ii, w.cell] = t + 1.
        if nm == 'learns':
            c = a.clamp(max=K - 1); kk = k[i, c]; g = a < K; s1 = g & (kk >= 10); ok = w.opens[i, c]; yes[i[s1 & ok], h[s1 & ok], kk[s1 & ok]] = True; no[i[s1 & ~ok], h[s1 & ~ok], kk[s1 & ~ok]] = True; l1 = g & (kk >= 5) & (kk <= 9) & (h > 0)
        w.step(a)
        if nm == 'learns': m9 = l1 & (w.hand == 9) & (h != 9); mk[i[m9], h[m9], kk[m9]] = True; mk[i[m9], kk[m9], h[m9]] = True; q = l1 & ~m9; nomk[i[q], h[q], kk[q]] = True; nomk[i[q], kk[q], h[q]] = True
        alive.append(w.alive.float().mean().item())
    S = w.stat; f = lambda k: S[k].mean().item(); return f"{nm:14s} alive 64 {alive[63]:.2f} 128 {alive[127]:.2f} 256 {alive[-1]:.2f} | belly {f('store') / T:.2f} | opened a life {f('opened'):.1f} (second kind {f('opened2'):.1f}) of tries {S['opened'].sum().item() / max(1, S['tried'].sum().item()):.2f} | made {f('made'):.2f} | taken {f('taken'):.1f}"
if __name__ == '__main__':
    for few, dp in ((2, .5), (4, 0.), (4, 1.)):
        Q = type('Q', (Wc,), dict(few=few)); print('two to four loose kinds, half of the wider lives deep (rearing)' if few == 2 else 'four loose kinds, all deep' if dp else 'four loose kinds, none deep')
        for nm in ('coin', 'field walker', 'tries blindly', 'learns', 'knows'): print('  ', scripted(nm, cls=Q, deep=dp), flush=True)
