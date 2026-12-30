"""A family of homes to move through (12-30 09:20, seat life; the lead's moving test: does a new home come easier to one who has lived in many?), on top of home_load.py.
What is before her is the same in every home of the family; what is to be done is not.  In every home food moves, and often it stands under a glass from then on.  How a glass opens is the law of the house: one act, or two acts in a row (09:25, for the closed houses).
  n1   somebody comes when she says the name of what she wants, and lifts it (as in home_load) ; n2: named twice, each time somebody was free to come
  p3   it gives way to a hand that pushes at the same thing three looks one after the other
  q8   it opens when it is left in peace: nothing covered touched and no word said for eight looks
  p2q4 first the one, then the other (any two of the three) ; until the first is done the second does nothing
  r2   (09:45, the lead's hand-only room night/live/how_rooms.py, here with belly, mouth and ear) it opens when she has touched nothing at all for two looks running       o2  when she has touched other, open things for two looks running       With p3 (again) these are the three things a hand can do after it has slid off: again, nothing, another.  In a family with r or o, food under a glass does not move
  Whoever is called comes in EVERY house, stays a while and tells ; he lifts a glass only where the law is a name (ga, 09:41: until then nobody came in the other houses, and the sound of his telling gave the law away ; CALLS=0: as it was)
Whatever the law: after LONG looks the glass is gone by itself (whoever finds nothing out goes hungry and does not starve).
A house is written as its law and then, if they differ from the common ones, its other numbers:   p3/o1/b4/l60/s.75/d.05/a0/e.125
  o  the order of food: 0 a true lot, 1 red yellow blue, 2 red blue yellow   b  how long whoever came is busy   l  LONG   s  how often a move ends under a glass   d  how fast the belly empties   a1  a move covers all three (then where the food went is worth knowing)   e  how often food moves (a touch)   g  how often a glass falls over the food where it stands (a meal)   c1  (10:13) whenever a glass comes off the food by the law of the house it is heard: at the next look the name of what stood under it, with the lamp, as when somebody lifts it
  MOVE='HOUSES=n1/o1,n1/o2,p3/o1,..'   every life draws one by lot (or the k-th for the k-th block of lives: BLOCK=1)        LOAD='SHARE= LONG= BUSY= ..' the common numbers        COLOURS=1  every house has things of its own colours
What is written down, a number a life:  opens (glasses opened by the law)  shuts (glasses that food stood under)  slips (looks at which her hand slid off)  first (looks lived here until she first opened one by the law, -1 not yet)  firsth (slips until then)  stood, hands, own (n x 40: how long the first, second .. glass stood ; how often her hand slid off it ; did she open it herself)
For copies that learn while they live (home_flock5.py, letter 'ㅸ'):   MOVE='PLAN=M,S0,M,S3 DWELL=1024 HOUSES=..'   one word a copy.  M moves: after DWELL looks a house of the family by lot (09:45: the same law may come twice running ; before that a hand that says 'not the last one' was right half the time at the first glass).  S3 stays: after as many looks its things are laid anew just the same (places, what feeds), the law stays that of the fourth house of the list.  R0.1.2.6 goes round these four houses.  Everything of hers goes along: memory, ear, belly, links ; the names stay the names.  What was written down in a house that is left goes into SAY_houses.pt (one row a house: copy, how many houses it had lived in, house, and the numbers above)"""
import os, re, torch, home_load as HL, home_ways, infant2 as I
from infant2 import DEV, K
from torch.nn import functional as F
ACT = dict(n=0, p=1, q=2, r=3, o=4)
def house(t):      # 'p2q4/o1/b10' -> its numbers
    law, *rest = t.split('/'); a = [(ACT[x], int(c)) for x, c in re.findall(r'([npqro])(\d+)', law)]; assert 1 <= len(a) <= 2 and ''.join(f'{"npqro"[x]}{c}' for x, c in a) == law, t; a = a + [(-1, 0)] * (2 - len(a)); q = {x[0]: float(x[1:]) for x in rest}; assert set(q) <= set('oblsdaegc'), t; L = HL.Load
    return [a[0][0], a[0][1], a[1][0], a[1][1], q.get('o', 0), q.get('b', L.BUSY), q.get('l', L.LONG), q.get('s', L.SHARE), q.get('d', L.BELLY), q.get('a', L.ALL), q.get('e', L.HAZ), q.get('g', 0), q.get('c', 0)]
def ACT_OF(t): q = house(t); return int(q[0] + 10 * (q[2] + 1))      # the law without its counts: houses of the same acts
class Move(HL.Load):
    HOUSES, BLOCK, PLAN, DWELL, BOOK, CALLS = 'n1/o1,n1/o2,p3/o1,p3/o2,q8/o1,q8/o2', False, '', 1024, [], True
    NEW = ('house', 'num', 'stage', 'did', 'pushed', 'spoke', 'opens', 'shuts', 'slips', 'first', 'firsth', 'stood', 'hands', 'own', 'moved')
    KEEP = HL.Load.KEEP + NEW
    def start(s):
        super().start(); z = lambda *k, t=torch.long: torch.zeros(s.n, *k, dtype=t, device=DEV); s.table = torch.tensor([house(x) for x in s.HOUSES.split(',')], device=DEV); m = len(s.table); s.holds, s.falls = bool((s.table[:, [0, 2]] > 2).any()), bool((s.table[:, 11] > 0).any()); s.stage, s.did, s.pushed, s.spoke, s.opens, s.shuts, s.slips, s.first, s.firsth, s.moved, s.stood, s.hands, s.own = z(), z(5), z() - 1, z(t=torch.bool), z(), z(), z(), z() - 1, z(), z(), z(40), z(40), z(40); s.click = z(t=torch.bool); s.hold = z(); s.live((torch.arange(s.n, device=DEV) * m // s.n) if s.BLOCK else s.ri(m, s.n))
    def live(s, h): s.house, s.num = h, s.table[h].clone(); s.haz = s.num[:, 10].clone(); s.drain = s.num[:, 8].clone(); return s      # which house each life is in
    def came(s, who):      # whoever walks it makes the rooms anew at every visit
        super().came(who)
        if s.PLAN:
            plan = s.PLAN.split(','); fix = torch.tensor([(lambda x, k: -1 if x[0] == 'M' else (lambda q: int(q[k % len(q)]))(x[1:].split('.')))(plan[j % len(plan)], int(s.moved[r_])) for r_, j in enumerate(who.tolist())], device=DEV); first = s.moved == 0; due = first | (s.age >= s.DWELL)
            if due.any():
                for row in (due & ~first).nonzero()[:, 0].tolist(): Move.BOOK.append(dict(copy=int(who[row]), moved=int(s.moved[row]), house=int(s.house[row]), age=int(s.age[row]), **{k: int(getattr(s, k)[row]) for k in ('opens', 'shuts', 'slips', 'first', 'firsth')}, **{k: getattr(s, k)[row].clone().cpu() for k in ('stood', 'hands', 'own')}))
                s.moves(due, torch.where(fix >= 0, fix, s.ri(len(s.table), s.n)))
                if os.environ.get('SAY'): torch.save(Move.BOOK, os.environ['SAY'] + '_houses.pt')
        s.haz, s.drain = s.num[:, 10].clone(), s.num[:, 8].clone(); return s
    def moves(s, due, h):      # those lives in `due` go to house h ; what is theirs (belly, and all that the brain holds) goes along
        role, o = s.r(s.n, 3).argsort(1), s.r(s.n, 3).argsort(1); m = lambda new, old: torch.where(due.view(-1, *[1] * (old.dim() - 1)), torch.as_tensor(new, dtype=old.dtype, device=DEV), old); s.house = m(h, s.house); s.num = m(s.table[s.house], s.num); s.role, s.o = m(role, s.role), m(o, s.o); s.moved = s.moved + due
        for k in ('stage', 'did', 'opens', 'shuts', 'slips', 'firsth', 'stood', 'hands', 'own', 'under', 'left', 'near', 'busy', 'age', 'told', 'gone', 'spoke'): setattr(s, k, m(0, getattr(s, k)))
        for k in ('pushed', 'first', 'met'): setattr(s, k, m(-1, getattr(s, k)))
        if s.LIDS: s.glassy(); c_ = s.r(s.n, 3); s.lid = m(c_ / c_.amax(1, keepdim=True).clamp(min=1e-3), s.lid)
        s.haz, s.drain = s.num[:, 10].clone(), s.num[:, 8].clone(); return s
    way = property(lambda s: s.num[:, 0].long())      # the (first) act
    def now(s): return torch.where(s.stage > 0, s.num[:, 2], s.num[:, 0]).long(), torch.where(s.stage > 0, s.num[:, 3], s.num[:, 1]).long(), (s.num[:, 2] < 0) | (s.stage > 0)      # the act that is asked for now, how often, and whether it is the last one
    def done(s, ok, thing, last):      # an act of the law is complete: on to the second, or open (thing: which one opens, 3: all).  own: which of the food's glasses she opened herself
        j = (s.shuts - 1).clamp(0, 39); fd = s.role.argmin(1); had = s.under[s.i, fd]; go, op = ok & ~last, ok & last & s.under.any(1); s.stage = torch.where(go, 1, torch.where(op, 0, s.stage)); s.did = torch.where((go | op)[:, None], 0, s.did); s.under = s.under & ~(op[:, None] & ((torch.arange(3, device=DEV)[None] == thing[:, None]) | (thing == 3)[:, None])); new = op & (s.first < 0); s.first, s.firsth, s.opens = torch.where(new, s.age, s.first), torch.where(new, s.slips, s.firsth), s.opens + op; off = op & had & ~s.under[s.i, fd]; s.click = s.click | off & (s.num[:, 12] > 0); s.own[s.i, j] = s.own[s.i, j] | (off & (s.shuts > 0)).long(); return op
    def hear(s, said, sound):      # as in home_load: the hand that goes out at this very look finds the thing open
        c = torch.einsum('nd,nkd->nk', F.normalize(sound, dim=1), s.names()); s.named = c.argmax(1); s.und = (said > 0) & (c.amax(1) > .6); s.spoke = said > 0; act, cnt, last = s.now(); serves = (s.num[:, 0] == 0) | (s.num[:, 2] == 0) | bool(s.CALLS)
        come = s.und & serves & (s.busy == 0); s.busy = torch.where(come, s.num[:, 5].long(), (s.busy - 1).clamp(min=0)); s.near = torch.where(come, s.STAY, s.near); s.came_ = s.came_ + come; here = come & (act == 0) & s.under[s.i, s.named]; s.did[:, 0] += here; s.opened = s.named; s.lift = s.done(here & (s.did[:, 0] >= cnt), s.named, last); s.lifted = s.lifted + s.lift
    def step(s, a):
        i, n3, food = s.i, torch.arange(3, device=DEV)[None], s.role.argmin(1); t_ = s.o[i, a.clamp(max=K - 1)]; slid = (a < K) & s.under[i, t_]; was, wasf = s.under.any(1), s.under[i, food]; j = (s.shuts - 1).clamp(0, 39); s.slips = s.slips + slid; s.hands[i, j] += slid.long() * (s.shuts > 0); s.did[:, 1] = torch.where(slid, torch.where(s.pushed == t_, s.did[:, 1] + 1, 1), 0); s.pushed = torch.where(slid, t_, -1); s.did[:, 2] = torch.where(slid | s.spoke | ~was, 0, s.did[:, 2] + 1); lies, away = was & (a == K), was & (a < K) & ~slid; s.did[:, 3] = torch.where(lies, s.did[:, 3] + 1, 0); s.did[:, 4] = torch.where(away, s.did[:, 4] + 1, 0); s.haz = torch.where(was, 0., s.num[:, 10]) if s.holds else s.haz
        out = HL.H.Home.step(s, a); out = (out[0], torch.where(slid, a, out[1]), *out[2:]) if s.FELT else out; order = s.num[:, 4].long(); s.k = torch.where(order > 0, order, 1 + s.ri(2, s.n)); s.role = home_ways.lot(s, food); new = s.role.argmin(1); t = s.turned
        act, cnt, last = s.now(); s.done((act == 1) & slid & (s.did[:, 1] >= cnt) | (act == 2) & was & (s.did[:, 2] >= cnt) | (act == 3) & lies & (s.did[:, 3] >= cnt) | (act == 4) & away & (s.did[:, 4] >= cnt), torch.where(act == 1, t_, 3), last); s.stood[i, j] += (wasf & (s.shuts > 0)).long()
        put = t & (s.r(s.n) < s.num[:, 7]) & (s.age >= s.START) & (s.hold <= 0); s.under = torch.where(t[:, None], put[:, None] & ((n3 == new[:, None]) | (s.num[:, 9] > 0)[:, None]), s.under); 
        if s.falls: fall = ~t & (s.met == new) & (s.r(s.n) < s.num[:, 11]) & (s.age >= s.START) & (s.hold <= 0); s.under = s.under | (fall[:, None] & (n3 == new[:, None])); put, t = put | fall, t | fall      # a glass falls over the food where it stands, just after a meal
        s.shuts = s.shuts + put; s.stage, s.did = torch.where(t, 0, s.stage), torch.where(t[:, None], 0, s.did); s.left = torch.where(put, s.num[:, 6].long(), s.left - 1); s.under = s.under & (s.left > 0)[:, None]
        s.age, s.near = s.age + 1, (s.near - 1).clamp(min=0); s.told = (s.near > 0) & (s.turned & s.TELLS & ~put | (s.lift & (s.opened == food)) & bool(s.SAYS)) | s.click & ~s.under[s.i, new]; s.click = torch.zeros_like(s.click); s.lift = torch.zeros_like(s.lift); s.hold = (s.hold - 1).clamp(min=0); return out
for x_ in os.environ.get('MOVE', '').split():
    k_, v_ = x_.split('=', 1); setattr(Move, k_, v_ if k_ in ('HOUSES', 'PLAN') else v_ == '1' if k_ == 'CALLS' else type(getattr(Move, k_))(float(v_)))
assert 'ㅸ' not in I.WORLDS; I.WORLDS['ㅸ'] = Move; I.FLOOR['ㅸ'] = .5
