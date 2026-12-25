"""Room 2 (12-25): a much wider lot of rules than room x, and a wider lot of surfaces.  In every life a table is drawn: for each value of a sign, which of the three things is good (or none).
WHAT tells the things apart (7): 0 kind, 1 place, 2 amount of a hidden quality, 3 place seen from the last touched, 4 kind seen from the last touched (same, next, next but one), 5 how long since this kind was touched, 6 likeness to what the sound resembles (each kind has its own sound, the sound names one).
WHAT the sign is (9): 0 none, 1 lamp, 2 sound, 3-5 time in twos, threes, fours, 6 was the last touch good, 7 the lamp one look ago, 8 the sound one look ago.  And in a third of the lives the table is drawn afresh once.
SURFACES drawn per life: lamp still or moving, sound there or not (if it does not matter), places shuffled or still, gain, harm, hunger, how plain the hidden quality is.  HELD pairs are never lived in rearing.  Written without having read the sealed rooms."""
import torch, infant2 as I
from torch.nn import functional as F
from infant2 import DEV, D, K, W
NW, NS = 7, 9; HELD = [(0, 5), (1, 7), (2, 2), (3, 1), (4, 3), (5, 6), (6, 4), (0, 8), (2, 6), (3, 0), (4, 1), (1, 2)]; BAD = [(6, 2)]; ALL = [(a, b) for a in range(NW) for b in range(NS) if (a, b) not in BAD]; LIVED = [q for q in ALL if q not in HELD]; M_ = torch.tensor([1, 2, 3, 2, 3, 4, 2, 2, 3], device=DEV); PLAIN = 0.
import os; SOFT = int(os.environ.get('SOFT', 0)); MORE = [tuple(map(int, q.split(','))) for q in os.environ.get('MORE', '').split(';') if q]; MOREP = float(os.environ.get('MOREP', .5)); assert not set(MORE) & set(HELD)      # pairs lived more often than the rest in rearing; never a held one
class Wr(I.Base):
    only = None
    def draw(s): t = s.ri(3, s.n, 4); lone = s.r(s.n, 4); c = s.r(s.n) < .25; t = torch.where((lone < .3) & c[:, None], 3, t); same = (t[:, 0] == t[:, 1]) & (M_[s.when] > 1); t[:, 1] = torch.where(same, (t[:, 1] + 1 + s.ri(2, s.n)) % 3, t[:, 1]); t[:, 0] = torch.where(t[:, 0] == 3, s.ri(3, s.n), t[:, 0]); return t      # 3: nothing is good now
    def start(s):
        P = torch.tensor([s.only] if s.only else (HELD if s.hid else LIVED), device=DEV); s.kind = P[s.ri(len(P), s.n)] if s.only or s.hid or not MORE else torch.where((s.r(s.n) < MOREP)[:, None], torch.tensor(MORE, device=DEV)[s.ri(len(MORE), s.n)], P[s.ri(len(P), s.n)]); s.what, s.when = s.kind.T.clone(); s.when = torch.where(s.r(s.n) < (0. if s.hid or s.only else PLAIN), 0, s.when); s.table = s.draw(); s.new = s.draw(); s.turn = torch.where(s.r(s.n) < .33, 16 + s.ri(28, s.n), 999)
        s.base = s.looks(K); s.q = s.looks(1)[:, 0]; s.codes = 1.2 * F.normalize(torch.randn(s.n, 3, W, generator=s.g, device=DEV), dim=-1); s.lastp, s.lastk = s.ri(3, s.n), s.ri(3, s.n); s.lg = torch.zeros(s.n, dtype=torch.long, device=DEV); s.l0, s.s0 = s.ri(2, s.n), s.ri(3, s.n); s.ago = s.r(s.n, 3)
        s.still = (s.r(s.n) < .3) & (s.when != 1) & (s.when != 7); s.mute = (s.r(s.n) < .4) & (s.when != 2) & (s.when != 8) & (s.what != 6); s.fix = s.r(s.n) < .3; s.o = s.order(); s.good = .2 + .15 * s.r(s.n); s.bad = .08 + .17 * s.r(s.n); s.drain = .03 + .025 * s.r(s.n); s.clear = (.7 + .6 * s.r(s.n))[:, None, None]; s.lamp_ = s.ri(2, s.n)
    def sense(s):
        t = s.t; full = lambda x: torch.full((s.n,), x, device=DEV); s.table = torch.where((s.turn == t)[:, None], s.new, s.table); lamp = torch.where(s.still, s.lamp_, s.ri(2, s.n)); snd = s.ri(3, s.n); s.lamp = lamp.float(); s.sound = s.codes[s.i, snd] * (~s.mute)[:, None]; s.o = torch.where(s.fix[:, None], s.o, s.order()); o = s.o
        c = torch.stack([full(0), lamp, snd, full(t % 2), full(t % 3), full(t % 4), s.lg, s.l0, s.s0], 1)[s.i, s.when]; g = s.table[s.i, c]
        x = s.looks(K); x = x - (x * s.q[:, None]).sum(-1, keepdim=True) * s.q[:, None]; new = F.normalize(F.normalize(x, dim=-1) + s.clear * (o[..., None] - 1.) * s.q[:, None], dim=-1); s.look = torch.where((s.what == 2)[:, None, None], new, s.base[s.i[:, None], o])
        pl = torch.arange(3, device=DEV).expand(s.n, 3); f = torch.stack([o, pl, o, (pl - s.lastp[:, None]) % 3, (o - s.lastk[:, None]) % 3, s.ago.argsort(1).argsort(1).gather(1, o), (o - snd[:, None]) % 3], 1)[s.i, s.what]; hit = f == g[:, None]; no = g == 3
        s.v = torch.where(hit, s.good[:, None], -s.bad[:, None]); s.best = torch.where(no, K, hit.float().argmax(1)); s.l0, s.s0 = lamp, snd; s.probe = full(t >= 32)
    def step(s, a):
        if SOFT and not s.hid: s.harm = 0. if s.t < SOFT else 1.      # rearing only: a sheltered childhood in every life, a wrong touch costs nothing yet (12-26)
        b, al, o = s.best, s.alive, s.o; out = super().step(a); t = (a < K) & al; k = o[s.i, a.clamp(max=K - 1)]; s.lastp = torch.where(t, a, s.lastp); s.lastk = torch.where(t, k, s.lastk); s.lg = torch.where(t, (a == b).long(), s.lg); s.ago = s.ago + 1.; s.ago[s.i[t], k[t]] = 0.; return out
I.WORLDS['2'] = Wr; I.FLOOR['2'] = .4
if __name__ == '__main__':
    n = 1500
    for hid in (False, True):
        for nm in ('knows', 'rests', 'any'):
            w = Wr(n, torch.Generator(device=DEV).manual_seed(3), hid); ok = 0
            for t in range(64): w.sense(); a = w.best if nm == 'knows' else torch.full((n,), K, device=DEV) if nm == 'rests' else w.ri(3, n); ok += ((a == w.best) & w.alive).float().mean().item() / 64; w.step(a)
            print('held' if hid else 'lived', nm, 'right %.2f alive %.2f' % (ok, w.alive.float().mean().item()))
    print(len(LIVED), 'pairs lived,', len(HELD), 'held')
