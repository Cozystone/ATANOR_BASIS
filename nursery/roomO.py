"""Room o (12-26): the rule itself is drawn for every life.  A life draws one or two CLUES and a table that says, for what they show together, which of the three kinds is good (or that none is).  Nobody says which clues count.
Clues: 0 the lamp  1 odd or even  2 a slow turn (every 2 to 4 looks)  3 the PLACE last touched  4 whether the last touch fed  5 long without touching  6 the sound now  7 how often fed  8 where a certain kind stands now
Never a clue here: WHICH KIND was touched last, and what stood somewhere a look ago; so 'key' and 'before' of room f stay shapes never met.  The pairs in HELD are never lived either."""
import torch, infant2 as I
from torch.nn import functional as F
from infant2 import DEV, K, W
C = 9; NAMES = ['lamp', 'odd-even', 'slow', 'place', 'fed', 'long', 'sound', 'count', 'where']; SIZE = [2, 2, 2, 3, 2, 2, 3, 3, 3]
HELD = [(0, 3), (1, 4), (5, 8), (2, 6)]; ALL = [(a, b) for a in range(C) for b in range(a + 1, C)]; LIVED = [p for p in ALL if p not in HELD]
class Wo(I.Base):
    one = 1 / 3; only = None      # one: share of lives with a single clue
    def start(s):
        n = s.n; P = torch.tensor([s.only] if s.only else HELD if s.hid else LIVED, device=DEV)[s.ri(1 if s.only else len(HELD) if s.hid else len(LIVED), n)]; s.pair = torch.where((s.r(n) < .5)[:, None], P, P.flip(1)); s.solo = (s.r(n) < s.one) & (not s.hid) & (s.only is None)
        s.base = s.looks(K); s.codes = 1.2 * F.normalize(torch.randn(n, 3, W, generator=s.g, device=DEV), dim=-1); s.good = .2 + .15 * s.r(n); s.bad = .08 + .17 * s.r(n); s.drain = .03 + .025 * s.r(n); s.fix = s.r(n) < .3; s.fixo = s.order()
        k = s.r(n, 9, 3).argsort(2)[:, :, 0]; s.tab = torch.where(s.r(n, 9) < .12, K, k); a = s.r(n, 3).argsort(1); s.tab[:, 0] = a[:, 0]; s.tab[:, 4] = a[:, 1]; s.tab[:, 3] = torch.where(s.solo, a[:, 1], s.tab[:, 3])   # at least two different answers
        s.slow = 2 + s.ri(3, n); s.need = 1 + s.ri(2, n); s.uses = 1 + s.ri(4, n); s.mark = s.ri(3, n); z = lambda: torch.zeros(n, dtype=torch.long, device=DEV); s.place, s.did, s.idle, s.fed = s.ri(3, n), z(), z(), z()
        need = (s.pair == 6).any(1); s.quiet = (s.r(n) < .4) & ~need; s.dark = (s.r(n) < .3) & ~(s.pair == 0).any(1); s.lamp_ = s.ri(2, n)
    def sense(s):
        n, t, i = s.n, s.t, s.i; o = torch.where((s.fix & ~(s.pair == 8).any(1))[:, None], s.fixo, s.order()); s.o = o; lamp = torch.where(s.dark, s.lamp_, s.ri(2, n)); s.lamp = lamp.float(); snd = s.ri(3, n); s.sound = s.codes[i, snd] * (~s.quiet)[:, None]; s.look = s.base[i[:, None], o]
        c = torch.stack([lamp, torch.full((n,), t % 2, device=DEV), t // s.slow % 2, s.place, s.did, (s.idle >= s.need).long(), snd, s.fed // s.uses % 3, (o == s.mark[:, None]).long().argmax(1)], 1); s.clue = c
        k = s.tab[i, c[i, s.pair[:, 0]] * 3 + torch.where(s.solo, 0, c[i, s.pair[:, 1]])]; s.kind = k; ok = o == k[:, None]; s.v = torch.where(ok, s.good[:, None], -s.bad[:, None]); s.best = torch.where(k < K, ok.long().argmax(1), K); s.ok_ = ok; s.probe = torch.full((n,), t >= 32, device=DEV)
    def step(s, a):
        i, al = s.i, s.alive; t = (a < K) & al; c = a.clamp(max=K - 1); hit = s.ok_[i, c] & t; out = super().step(a); s.place = torch.where(t, c, s.place); s.did = torch.where(t, hit.long(), s.did); s.idle = torch.where(t, 0, s.idle + 1); s.fed = s.fed + hit; return out
I.WORLDS['o'] = Wo; I.FLOOR['o'] = .4
if __name__ == '__main__':
    n = 4000
    for hid in (False, True):
        for nm in ('knows', 'any', 'one kind (its best)', 'stays with what fed', 'first clue only'):
            w = Wo(n, torch.Generator(device=DEV).manual_seed(5), hid); ok = torch.zeros(n, device=DEV); fav = w.ri(3, n); cnt = torch.zeros(n, 3, device=DEV); al = 0; seen = torch.zeros(n, 3, 4, device=DEV)
            for t in range(128):
                w.sense(); o = w.o; pick = lambda k: (o == k[:, None]).float().argmax(1); cnt[w.i[w.kind < 3], w.kind[w.kind < 3]] += 1; c0 = w.clue[w.i, w.pair[:, 0]]; bk = seen[w.i, c0].argmax(1); seen[w.i, c0, w.kind] += 1
                a = w.best if nm == 'knows' else w.ri(3, n) if nm == 'any' else pick(cnt.argmax(1)) if nm[0] == 'o' else torch.where(bk == 3, 3, pick(bk.clamp(max=2))) if nm[0] == 'f' else pick(fav); sv = w.v[w.i, a.clamp(max=2)]; k = o[w.i, a.clamp(max=2)]; r = w.step(a); al = w.alive.float().mean() if nm == 'knows' and t < 127 and w.alive.any() else al
                if nm != 'knows': w.store = w.store.clamp(min=.2); w.alive[:] = True
                ok += r[2].float() / 128; fav = torch.where(sv <= 0, (k + 1 + w.ri(2, n)) % 3, k)
            print('HELD ' if hid else 'lived', nm, '%.2f' % ok.mean(), ('alive %.2f' % al) if nm == 'knows' else '', '| solo %.2f two %.2f' % (ok[w.solo].mean() if w.solo.any() else 0, ok[~w.solo].mean()), flush=True)
