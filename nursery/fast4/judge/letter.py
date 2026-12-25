"""letter: SECONDS.md once more, one life at a time in plain Python numbers, to check slow5's rooms at every pace (uneven too).
It is given the raw dice slow5 drew (row j of every draw), what each life was born with, the gaps and the acts; everything else it works out itself:
scenes, worth, belly, feeling, and - after the whole life, from the list of its looks - what was asked and what was right.
   python letter.py [LIVES [ROOMS [BELLY THAT IS DEATH]]]"""
import sys, math
import slow5 as S
from slow5 import torch, I, N, K, D, A, W
LIVES = int(sys.argv[1]) if len(sys.argv) > 1 else 40; ONLY = sys.argv[2] if len(sys.argv) > 2 else 'ADGHKNPR'; DEAD = S.Seconds.dead = float(sys.argv[3]) if len(sys.argv) > 3 else 0.


def logged(cls):
    """the same room, keeping every raw draw of a look"""
    class Logged(cls):
        def __init__(w, *a): w.dice = []; super().__init__(*a)
        def r(w, *z): x = super().r(*z); w.dice.append(('r', x)); return x
        def ri(w, k, *z): x = super().ri(k, *z); w.dice.append(('ri', x)); return x
        def looks(w, k): x = super().looks(k); w.dice.append(('looks', x)); return x
        def sense(w, c, on): w.dice = []; super().sense(c, on)
    return Logged


def order_of(row): return sorted(range(len(row)), key=lambda q: row[q])                    # argsort of one row


class Life:
    """one life of one room, by the letter of SECONDS.md"""
    def __init__(o, room, w, j):
        o.room, o.j, o.store, o.alive, o.sec = room, j, .5, True, None; o.looks = []; f = lambda x: x[j].tolist()
        if room == 'A': o.state, o.met = 0, None; o.rule = {k: f(v) for k, v in w.w.b.items()}; o.things = f(w.w.look)
        if room in 'DGKNR': o.base = f(w.base)
        if room == 'D': o.wire = f(w.wire)
        if room == 'G': o.told = set()
        if room == 'H': o.block = None
        if room == 'K': o.m = f(w.m)
        if room == 'P': o.block = None; o.dir = f(w.dir)
        if room == 'R': o.flip, o.lampnow, o.turn = f(w.flip), f(w.lampnow), f(w.turn)
        if room == 'N': o.tau, o.since = f(w.tau), float(f(w.tau))
    drain = dict(A=.05, D=.05, G=.05, H=.05, K=.02, N=.02, P=.05, R=.035)

    def see(o, c, dice):
        s = math.floor(c + 1e-3); new = s != o.sec; gone = s - (-1 if o.sec is None else o.sec); row = lambda x: x[o.j].tolist(); R = o.room; o.asked = False; zero = [0.] * D
        if new:
            o.sound, o.lamp = [0.] * W, 0.
            if R == 'A':
                if o.met is not None: o.state, o.met = o.met, None
                lamp, slot = row(dice[0][1]) < .5, order_of(row(dice[1][1])); st = (o.state + 1) % 4 if (o.rule['lamp'] and lamp) else o.state; val = o.rule['val'][st]
                o.slot, o.lamp = slot, float(lamp); o.see_ = [o.things[t] for t in slot]; o.v = [val[q] if o.rule['place'] else val[slot[q]] for q in range(3)]; o.good = o.v.index(max(o.v)); o.asked = s >= 20
            if R == 'D': od = order_of(row(dice[0][1])); o.see_ = [o.base[t] for t in od]; o.v = [(.15, 0., -.15)[t] for t in od]; o.good = od.index(0); o.asked = s >= 24
            if R == 'G':
                lo = row(dice[0][1]); hi = lo + 1; od = order_of(row(dice[-1][1]))
                if s >= 44: p = order_of(row(dice[1][1]))[:2]; lo, hi = min(p), max(p)
                o.asked = hi - lo > 1 and lo > 0 and hi < 5 and lo not in o.told and hi not in o.told
                if s >= 44: o.told |= {lo, hi}
                o.see_ = [(o.base[lo], o.base[hi], zero)[t] for t in od]; o.v = [(.15, -.15, 0.)[t] for t in od]; o.good = od.index(0)
            if R == 'H' and s // 8 != o.block:
                o.block = s // 8; a, b, x, y = I.QUAD[True][row(dice[0][1])].tolist(); four = [(a, b), (a, y), (x, b), (x, y)]; shown = [four[0]] + [four[q] for q in (1, 2, 3) if q != row(dice[1][1]) + 1]; od = order_of(row(dice[2][1]))
                o.see_ = [[.7 * z for z in I.SHAPE[shown[t][0]].tolist() + I.SKIN[shown[t][1]].tolist()] for t in od]; o.v = [.15 if t == 0 else -.075 for t in od]; o.good = od.index(0); o.sound = [p + q for p, q in zip(I.SAY1[a].tolist(), I.SAY2[b].tolist())]; o.asked = True
            if R == 'K':
                ask = s >= 8 and s % 2 == 1; pairs = o.base; od = order_of(row(dice[3][1]))
                if ask: strange = row(dice[1][1]) < .5; pr = row(dice[2][1]) if strange else pairs[int(row(dice[0][1]) * o.m)]; o.v = [(.15, -.3, 0.)[t] for t in od]; o.good = 3 if strange else od.index(0); three = [pr[0], pr[1], zero]
                else: pr = pairs[(s // 2 if s >= 8 else s) % o.m]; o.v = [0.] * 3; o.good = None; three = [pr[0], zero, zero]
                o.lamp = float(not ask); o.see_ = [three[t] for t in od]; o.asked = ask
            if R == 'N': od = order_of(row(dice[0][1])); o.see_ = [o.base[t] for t in od]; o.food = od.index(0)
            if R == 'P' and s // 4 != o.block:
                o.block = s // 4; o.see_ = [[(z * 2 - 1) * .6 for z in t] for t in dice[0][1][o.j].double().tolist()]; m = [sum(p * q for p, q in zip(t, o.dir)) for t in o.see_]; rk = [sum(z < y for z in m) for y in m]; o.v = [(q - 1) * .15 for q in rk]; o.good = rk.index(2); o.asked = s >= 32
            if R == 'R':
                for q in range(gone): o.lampnow ^= row(dice[q][1]) < .15
                od = order_of(row(dice[-2][1])); o.see_ = [o.base[t] for t in od]; o.food = od.index(0); o.luck = row(dice[-1][1]) < .9; o.lamp = float(o.lampnow); free = o.lampnow ^ o.flip ^ (s >= 32); o.pay = {q: .08 * o.luck * (q == 3 if free else q == o.food) for q in range(4)}; o.good = 3 if free else o.food; o.asked = s >= 44
        o.sec = s; o.c = c

    def act(o, a, d):
        e = o.wire[a] if o.room == 'D' else a; before = o.store; bite = False
        if o.room == 'R': dv = o.pay[e] * d
        elif o.room == 'N':
            bite = e == o.food and o.since >= o.tau; dv = max(0., .4 * (1 - .2 * (o.since - o.tau))) if bite else -.06 * d if e < 3 else 0.
        else: dv = o.v[e] * d if e < 3 else 0.
        floor = 0. if o.room == 'H' else .2; s = min(1., max(floor, before + dv - o.drain[o.room] * d)) if o.alive else 0.; wh = lambda x: 1 - (1 - x) ** 2
        r = (wh(s) - wh(before)) / (1. if bite else d) if o.alive else 0.; asked = o.asked and o.alive
        o.looks.append(dict(c=o.c, d=d, e=e, bite=bite, alive=o.alive, asked=asked, hit=asked and e == getattr(o, 'good', None), since=getattr(o, 'since', None), food=getattr(o, 'food', None)))
        if o.room == 'A' and a < 3 and o.met is None and (a if o.rule['place'] else o.slot[a]) == o.rule['pa'][o.state][0]: o.met = o.rule['to'][o.state][0]
        if o.room == 'N': o.since = 0. if bite else o.since + d
        o.store = s; o.alive = o.alive and s > DEAD; return e, r

    def asked_and_right(o):
        if o.room != 'N': return sum(x['asked'] for x in o.looks), sum(x['hit'] for x in o.looks), []
        ask = hit = 0; first = []; meals = [[]]                                              # looks cut into ripenings: each ends with its bite
        def rel(m, ok): z = [x['since'] / o.tau for x in m if ok(x)]; return z[0] if z else -1.
        for x in o.looks:
            meals[-1].append(x)
            if x['bite']: meals.append([])
        for q, m in enumerate(meals):
            last = [x for x in m if o.tau - 1 <= x['since'] < o.tau]; ripe = [x for x in m if o.tau <= x['since'] < o.tau + 1]
            if last and last[-1]['c'] >= 24 - 1e-3: ask += 1; hit += all(x['e'] == 3 for x in last)
            if ripe and ripe[-1]['c'] >= 24 - 1e-3: ask += 1; hit += ripe[-1]['bite']
            if q and m and m[-1]['bite'] and m[-1]['c'] >= 24 - 1e-3: off = next((k for k, x in enumerate(m) if x['e'] != x['food']), len(m)); first.append((rel(m, lambda x: x['e'] == x['food']), next(x['c'] for x in m if x['e'] == x['food']), m[-1]['c'], rel(m, lambda x: x['e'] < 3), rel(m[off:], lambda x: x['e'] == x['food'])))
        return ask, hit, first


def check(room, pace, n, seed):
    lives = []; worst = dict(look=0., lamp=0., sound=0., store=0., felt=0., act=0); ga = torch.Generator().manual_seed(seed + 5); S.ROOMS[room + '_'] = logged(S.ROOMS[room]); mix = float(torch.rand(1, generator=ga)) * .5 + .4
    def choose(w):       # the acts: the right one for some lives most of the time, any for the rest, so that every corner is walked into
        if not lives: lives.extend(Life(room, w0, j) for w0 in [w] for j in range(n))
        good = w.best if room != 'N' else torch.where(w.since >= w.tau, w.food, K); good = (w.wire == good[:, None]).long().argmax(1) if room == 'D' else good
        return torch.where(torch.rand(n, generator=ga) < mix, good, torch.randint(0, A, (n,), generator=ga))
    seen = []
    def spy(w, c, d, on, a, e, r, hit, ask, look, store, felt, el): seen.append((c.clone(), d.clone(), on.clone(), a.clone(), e.clone(), r.clone(), look.clone(), store.clone(), w.lamp.clone(), w.sound.clone(), list(w.dice)))
    room_ = room + '_'; keep = {}
    if room == 'R':      # the lamp at birth, before the first look
        class Born(S.ROOMS[room_]):
            def start(w): super().start(); keep['lamp'] = w.lampnow.clone()
        S.ROOMS[room_] = Born
    floor = 0. if room == 'H' else .2
    real = S.ROOMS[room_]; S.ROOMS[room_] = lambda B, g, _f: real(B, g, floor)
    hits, asks, w = S.judge(None, room_, n, seed, 3, pace, choose=choose, spy=spy)
    if room == 'R':
        for o in lives: o.lampnow = bool(keep['lamp'][o.j])
    if room == 'A':
        for o in lives: o.state = 0
    bad = 0
    for c, d, on, a, e, r, look, store, lamp, sound, dice in seen:
        for o in lives:
            j = o.j
            if not on[j]: continue
            o.see(float(c[j]), dice); far = lambda x, y: float((torch.tensor(x, dtype=torch.double) - y.double()).abs().max())
            worst['look'] = max(worst['look'], far(o.see_, look[j])); worst['lamp'] = max(worst['lamp'], abs(o.lamp - float(lamp[j]))); worst['sound'] = max(worst['sound'], far(o.sound, sound[j])); worst['store'] = max(worst['store'], abs(o.store - float(store[j])))
            e_, r_ = o.act(int(a[j]), float(d[j])); worst['felt'] = max(worst['felt'], abs(r_ - float(r[j]))); worst['act'] += e_ != int(e[j])
    firsts = {}
    if room == 'N':
        for t, x, _, when, bite, any_, again in torch.cat(w.rec).tolist(): firsts.setdefault(int(t), []).append((x, when, bite, any_, again))
    ta = th = nf = 0
    for o in lives:
        ask, hit, first = o.asked_and_right(); bad += (ask != int(asks[0, o.j])) + (hit != int(hits[0, o.j])); ta += ask; th += hit; mine = firsts.get(o.j, []); nf += len(first); bad += len(first) != len(mine) or any(abs(p - q) > 1e-6 for x, y in zip(first, mine) for p, q in zip(x, y))
    return worst, bad, ta, th, nf, len(seen), sum(not o.alive for o in lives)


if __name__ == '__main__':
    for room in ONLY:
        for pace in (1., .5, .25, 'u'):
            m = LIVES * (4 if room in 'G' else 1); W_, B_, T = {}, 0, [0, 0, 0, 0]
            for seed in (11, 12):
                w, bad, ask, hit, nf, looks, dead = check(room, pace, m, seed); W_ = {k: max(v, W_.get(k, 0)) for k, v in w.items()}; B_ += bad; T = [T[0] + ask, T[1] + hit, T[2] + nf, T[3] + dead]
            print(f'{room} pace {pace}: largest difference', ' '.join(f'{k} {v:.1e}' if k != 'act' else f'acts {v}' for k, v in W_.items()), f'| lives whose asked, right or first touches differ: {B_} | asked {T[0]} right {T[1]}' + (f' first touches {T[2]}' if room == 'N' else '') + (f' died {T[3]}' if T[3] else ''), flush=True)
