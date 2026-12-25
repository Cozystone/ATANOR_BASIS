"""Room y (gate 9, second room, 12-25): words that cannot be done without.  As room z, but another sort of things comes every eight looks, and only words tell which of them feed.
Looks 0..7: one thing at a time, touchable, its word said (some feed, some harm): here the two words get their meaning.
Then blocks of eight looks: the feature that tells the two families apart is drawn anew; six things are shown one by one behind glass (a touch gives nothing), each with its word; then two silent questions of two things, one of which feeds (two, not three: of three the odd one out could be picked by sight alone).
Only the first question of a block is counted (the second can be answered from what the first tasted like).  In rearing three lives in ten are mute, and in half of the lives there is no glass."""
import torch, infant2 as I, roomsS as S
from infant2 import DEV, D, K, W, GAIN
class Wy(S.Wn):
    drain, clear = .025, .9
    def sense(s):
        t = s.t; b = t % 8; q = t >= 8 and b >= 6; s.is_q = q
        if t == 0: s.open = s.r(s.n) < (0. if s.hid else .5)      # in half of the lives of rearing there is no glass: what is shown can be touched too
        if t >= 8 and b == 0: s.v_ = S.unit(torch.randn(s.n, D, generator=s.g, device=DEV)); s.half = s.r(s.n, 6).argsort(1) % 2
        s.sound = torch.zeros(s.n, W, device=DEV); s.v = torch.zeros(s.n, K, device=DEV); s.look = torch.zeros(s.n, K, D, device=DEV)
        if q: o = s.order(); s.look = s.thing((o == 0).long()) * (o < 2)[..., None]; s.v = torch.tensor([1.5 * GAIN, -1.5 * GAIN, 0.], device=DEV)[o]; s.best = s.v.argmax(1)
        else:
            fam = s.ri(2, s.n) if t < 8 else s.half[:, b]; at = s.ri(K, s.n); s.look[s.i, at] = s.thing(fam); w = s.ri(2, s.n) if s.say == 'shuffled' else fam; s.sound = s.words[s.i, w] * (~s.mute)[:, None]
            if t < 8: s.v[s.i, at] = torch.where(fam == 1, GAIN / 2, -GAIN / 3); s.best = torch.where(fam == 1, at, K)
            else: s.v[s.i, at] = torch.where(fam == 1, GAIN / 2, -GAIN / 2) * s.open; s.best = torch.where(s.open & (fam == 1), at, K)
        s.probe = torch.full((s.n,), q and b == 6, device=DEV) if s.hid else torch.full((s.n,), t >= 8 and (not q or b == 6), device=DEV) & (s.open | q)
I.WORLDS.update(y=Wy); I.FLOOR.update(y=.5)
if __name__ == '__main__':
    n = 4000
    for clear in (.7, .9, 1.2):
        Wy.clear = clear
        for say in ('true', 'silent', 'shuffled'):
            Wy.say = say; w = Wy(n, torch.Generator(device=DEV).manual_seed(3), True); m = torch.zeros(n, D, device=DEV); wd = torch.zeros(n, W, device=DEV); R = [[], []]
            for t in range(I.L):
                w.sense(); at = (w.look.abs().sum(2) > 0).float().argmax(1); x = w.look[w.i, at]; m = m * (t % 8 != 0 or t < 8)
                if w.is_q: a = ((w.look @ m[:, :, None])[..., 0] - 9 * (w.look.abs().sum(2) == 0)).argmax(1); R[t % 8 - 6].append((a == w.best).float().mean().item())
                elif t < 8: a = at
                else: a = torch.full((n,), K, device=DEV); m = m + x * (w.sound * wd).sum(1).sign()[:, None]
                v = w.v[w.i, a.clamp(max=K - 1)].sign() * (a < K); wd = wd + (w.sound * v[:, None] if t < 8 else 0); m = m + w.look[w.i, a.clamp(max=K - 1)] * v[:, None] * w.is_q; w.step(a)
            print(f'clear {clear} {say:9s} first question of a block %.2f, second %.2f | alive %.2f' % (sum(R[0]) / 7, sum(R[1]) / 7, w.alive.float().mean().item()))
