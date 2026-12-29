"""Room of lots (12-30, seat na, for the second wall: finding by oneself WHICH two of many clues belong together).
Three things lie there at every look.  Every thing has a shape S, a colour C and a place P; over all of them there is a lamp L and a sound N.  All five keep changing from look to look.
In every life a lot decides which clue counts (one, or two together) and what goes with what; nobody says so.  At every look exactly one of the three is good and feeds, the other two hurt.
With two clues neither of them alone says anything (with the lamp: only that one of the three values is never good): shape s is good when it stands at tab[place], when the sound is .., and so on.
    PAIRS   SC SP SL SN CP CL CN PL PN    each is also a kind of room of its own: the keys 1..9 in circles      ONES  S C P: circled s c p
    'Ⓐ'     the lottery: in rearing the six pairs of LIVED and single clues, in the exam form only the three pairs of HELD, never lived
told = True: every clue that does not count stands still (all things alike in it, the lamp or the sound never changes; the place cannot be taken away): somebody told it which two.
    python roomLot.py          what it is worth: who knows the rule, who weighs every rule, and the mindless counters"""
import torch, infant2 as I
from torch.nn import functional as F
from infant2 import DEV, K, W
S, C, P, L_, N_, O = range(6); LET = 'SCPLN'
PAIRS = [(S, C), (S, P), (S, L_), (S, N_), (C, P), (C, L_), (C, N_), (P, L_), (P, N_)]; ONES = [(S, O), (C, O), (P, O)]; HELD = [(C, L_), (S, N_), (C, P)]; LIVED = [p for p in PAIRS if p not in HELD]
NAME = lambda p: LET[p[0]] + ('' if p[1] == O else LET[p[1]]); PERM3 = torch.tensor([p for p in __import__('itertools').permutations(range(3))], device=DEV)
def frame(s, k, d): return torch.linalg.qr(torch.randn(s.n, d, k, generator=s.g, device=DEV))[0].transpose(1, 2)      # k codes at right angles, new in every life: reading them is not the question here
class Lot(I.Base):
    one, told, only, tries = .25, False, None, 14; bag = None      # one: share of lives with a single clue; bag: the pairs drawn from
    def start(s):
        n = s.n; P_ = torch.tensor([s.only] if s.only else HELD if s.hid else s.bag or LIVED, device=DEV); s.pair = P_[s.ri(len(P_), n)]; s.solo = torch.zeros(n, dtype=torch.bool, device=DEV)
        if not s.only and not s.hid: s.solo = s.r(n) < s.one; s.pair = torch.where(s.solo[:, None], torch.tensor(ONES, device=DEV)[s.ri(3, n)], s.pair)
        s.tab = PERM3[s.ri(6, n)]; s.shape, s.colour = frame(s, 3, 4) * .7, frame(s, 3, 4) * .7; s.codes = 1.2 * frame(s, 3, W); s.good = .16 + .1 * s.r(n); s.bad = .06 + .08 * s.r(n); s.drain = .03 + .02 * s.r(n); s.still = s.ri(3, n, 4); s.right = []
    def sense(s):
        n, i = s.n, s.i; a, b = s.pair.T; m = s.tries; cnt = lambda c: (s.pair == c).any(1); q = s.r(n, m, 2, 3).argsort(3); lamp, snd = s.ri(2, n), s.ri(3, n)      # m deals of shapes and colours over the three places; the first with exactly one good thing is laid out
        if s.told: q[:, :, 0] = torch.where(cnt(S)[:, None, None], q[:, :, 0], s.still[:, 0, None, None]); q[:, :, 1] = torch.where(cnt(C)[:, None, None], q[:, :, 1], s.still[:, 1, None, None]); lamp = torch.where(cnt(L_), lamp, s.still[:, 2] % 2); snd = torch.where(cnt(N_), snd, s.still[:, 3])
        pl = torch.arange(3, device=DEV).expand(n, m, 3); val = torch.stack([q[:, :, 0], q[:, :, 1], pl, lamp[:, None, None].expand(n, m, 3), snd[:, None, None].expand(n, m, 3), torch.zeros_like(pl)], 0); av, bv = val[a, i], val[b, i]
        ok = av == s.tab[i[:, None, None], bv]; j = (ok.sum(2) == 1).float().argmax(1); ok = ok[i, j]; s.cue = val[:5, i, j].permute(1, 2, 0)      # n, thing, clue
        s.look = torch.cat([s.shape[i[:, None], s.cue[:, :, 0]], s.colour[i[:, None], s.cue[:, :, 1]]], 2); s.lamp = lamp.float(); s.sound = s.codes[i, snd]; s.v = torch.where(ok, s.good[:, None], -s.bad[:, None]); s.best = torch.where(ok.any(1), ok.float().argmax(1), K); s.probe = torch.full((n,), s.t >= 32, device=DEV)
    def step(s, a): b = s.best; out = super().step(a); s.right.append((out[1] == b)); return out
CIRC = '①②③④⑤⑥⑦⑧⑨'; CIRC1 = 'ⓢⓒⓟ'; KEY = {}
for k_, p_ in list(zip(CIRC, PAIRS)) + list(zip(CIRC1, ONES)): I.WORLDS[k_] = type('Lot' + NAME(p_), (Lot,), dict(only=p_)); I.FLOOR[k_] = 1 / 3; KEY[NAME(p_)] = k_
I.WORLDS['Ⓐ'] = Lot; I.FLOOR['Ⓐ'] = 1 / 3
RULES = [(p, t) for p in PAIRS + ONES for t in (range(6) if p[1] not in (O,) else (0, 2, 4))]      # with the lamp only the first two entries of the table count: six different ones; a single clue: three
def says(cue, rules=RULES):      # cue n,3,5 -> n, rules, 3: which thing every rule calls good
    out = []; z = torch.zeros_like(cue[:, :, 0])
    for (a, b), t in rules: bv = z if b == O else cue[:, :, b]; out.append(cue[:, :, a] == PERM3[t][bv])
    return torch.stack(out, 1)
class Mind:      # the minds the room is priced with.  pick(w): what it would take; learn(w, a, good): what came of it
    def __init__(s, how, n): s.how, s.n = how, n; s.i = torch.arange(n, device=DEV); s.L = torch.zeros(n, len(RULES), device=DEV); s.T = torch.zeros(n, 12, 9, 2, device=DEV); s.E = torch.zeros(n, 12, device=DEV); s.own = torch.tensor([[(PAIRS + ONES).index(p) for p, _ in RULES]], device=DEV)
    def cells(s, w): c = w.cue; z = torch.zeros_like(c[:, :, 0]); return torch.stack([c[:, :, a] * 3 + (z if b == O else c[:, :, b]) for a, b in PAIRS + ONES], 1)      # n, 12 tables, 3 things
    def pick(s, w):
        n, i = s.n, s.i; me = torch.tensor([(PAIRS + ONES).index(tuple(x)) for x in w.pair.tolist()], device=DEV) if s.how in ('told, weighs', 'told, counts') else None; s.me = me
        if s.how == 'any': return w.ri(3, n)
        if s.how == 'knows': return w.best.clamp(max=2)
        if 'weighs' in s.how:
            L = s.L + (0 if me is None else torch.where(s.own == me[:, None], 0., -99.)); s.say = says(w.cue).float(); return ((L.softmax(1)[:, :, None] * s.say).sum(1) + 1e-3 * w.r(n, 3)).argmax(1)
        s.at = s.cells(w); g = s.T[i[:, None, None], torch.arange(12, device=DEV)[None, :, None], s.at]; s.p = (g[..., 0] + 1 / 3) / (g.sum(3) + 1); err = s.E.clone()      # a table for every clue and every pair: how often what lay in this cell was good
        if s.how == 'one clue': err[:, :9] = 99.
        if me is not None: err = torch.where(torch.arange(12, device=DEV)[None] == me[:, None], 0., 99.)
        return (((-1.5 * err).softmax(1)[:, :, None] * s.p).sum(1) + 1e-3 * w.r(n, 3)).argmax(1)
    def learn(s, w, a, good):
        i = s.i
        if 'weighs' in s.how: s.L += torch.where((s.say[i, :, a] > 0) == good[:, None], 0., -9.)
        elif s.how in ('one clue', 'counts all pairs', 'told, counts'): t = torch.arange(12, device=DEV); s.E += -torch.where(good[:, None], s.p[i, :, a], 1 - s.p[i, :, a]).clamp(min=.02).log(); s.T[i[:, None], t[None], s.at[i, :, a], (~good).long()[:, None]] += 1
@torch.no_grad()
def price(n=3000, T=64, seed=5, hid=True, only=None, told=False, minds=('any', 'one clue', 'counts all pairs', 'told, counts', 'weighs every rule', 'told, weighs', 'knows')):
    out = {}
    for how in minds:
        w = Lot(n, torch.Generator(device=DEV).manual_seed(seed), hid) if only is None else type('x', (Lot,), dict(only=only, told=told))(n, torch.Generator(device=DEV).manual_seed(seed), hid); w.floor = .2; m = Mind(how, n)
        for _ in range(T): w.sense(); a = m.pick(w); m.learn(w, a, a == w.best); w.step(a)
        out[how] = torch.stack(w.right).float().mean(1)
    return out
if __name__ == '__main__':
    qs = lambda x: ' '.join('%.2f' % float(v) for v in x.view(8, -1).mean(1)); print('right in every eighth of a life of 64 looks')
    for hid in (False, True):
        for k, v in price(hid=hid).items(): print('never lived pairs' if hid else 'lived lots       ', f'{k:18s}', qs(v), '| last half %.3f' % float(v[32:].mean()), flush=True)
    for p in PAIRS + ONES: r = price(1500, only=p, minds=('one clue', 'counts all pairs', 'weighs every rule', 'told, weighs')); print(NAME(p), KEY[NAME(p)], ' | '.join(f'{k} {float(v[:32].mean()):.2f} {float(v[32:].mean()):.2f}' for k, v in r.items()), flush=True)
