"""A family of homes to move through (12-30 09:20, seat life; the lead's moving test: does a new home come easier to one who has lived in many?), on top of home_load.py.
What is before her is the same in every home of the family; what is to be done is not.  In every home food moves, and often it stands under a glass from then on.  How a glass opens is the law of the house:
  WAY 0   somebody comes when she says the name of what she wants, and lifts it (as in home_load)
  WAY 1   nobody comes.  It gives way to a hand that pushes at the same thing PUSH looks one after the other
  WAY 2   nobody comes.  It opens when it is left in peace: nothing covered touched and no word said for CALM looks
Whatever the way: after LONG looks it is gone by itself (whoever finds nothing out goes hungry and does not starve).
  LAWS    every life draws its house: (way, order of food).  order 0 a true lot, 1 red yellow blue, 2 red blue yellow.   HOUSES='0:1 1:2 ...' the houses that may be drawn (names of the family's members), one a life by lot, or the k-th for the k-th block of lives (BLOCK=1)
  ALL=1   a move covers all three (then where the food went is worth knowing)        COLOURS=1  every house has things of its own colours"""
import os, torch, home_load as HL, home_ways, infant2 as I
from infant2 import DEV, K
class Move(HL.Load):
    PUSH, CALM, HOUSES, BLOCK = 3, 8, [(w, o) for w in (0, 1, 2) for o in (1, 2)], False
    KEEP = HL.Load.KEEP + ('way', 'law', 'house', 'push', 'pushed', 'calm', 'spoke', 'opens', 'shuts', 'first', 'stood')      # first: looks lived in this house until she first opened a glass the way this house opens (-1: not yet ; the lead's measure, 09:17) ; stood: how long the food's first, second, ... fortieth glass stood
    def start(s):
        super().start(); z = lambda *k, t=torch.long: torch.zeros(s.n, *k, dtype=t, device=DEV); h = torch.tensor(s.HOUSES, device=DEV); s.house = (torch.arange(s.n, device=DEV) * len(h) // s.n) if s.BLOCK else s.ri(len(h), s.n); s.way, s.law = h[s.house, 0], h[s.house, 1]; s.push, s.pushed, s.calm, s.spoke, s.opens, s.shuts, s.first, s.stood = z(), z() - 1, z(), z(t=torch.bool), z(), z(), z() - 1, z(40)
    def hear(s, said, sound):
        s.spoke = said > 0; b = s.busy.clone(); s.busy = torch.where(s.way == 0, s.busy, 9); super().hear(said, sound); s.busy = torch.where(s.way == 0, s.busy, b * 0); s.opens = s.opens + s.lift; s.first = torch.where(s.lift & (s.first < 0), s.age, s.first)      # where nobody comes, a word finds nobody
    def step(s, a):
        i, n3 = s.i, torch.arange(3, device=DEV)[None]; food = s.role.argmin(1); t_ = s.o[i, a.clamp(max=K - 1)]; slid = (a < K) & s.under[i, t_]; was = s.under.any(1); s.push = torch.where(slid & (s.pushed == t_), s.push + 1, slid.long()); s.pushed = torch.where(slid, t_, -1)
        out = HL.H.Home.step(s, a); s.k = torch.where(s.law > 0, s.law, 1 + s.ri(2, s.n)); s.role = home_ways.lot(s, food); new = s.role.argmin(1); t = s.turned
        gave = (s.way == 1) & (s.push >= s.PUSH); s.under = s.under & ~(gave[:, None] & (n3 == t_[:, None])); s.push = torch.where(gave, 0, s.push)
        s.calm = torch.where(slid | s.spoke | t | ~was, 0, s.calm + 1); peace = (s.way == 2) & (s.calm >= s.CALM); s.under = s.under & ~peace[:, None]; s.opens = s.opens + (gave | peace); s.first = torch.where((gave | peace) & (s.first < 0), s.age, s.first); s.stood[i, (s.shuts - 1).clamp(0, 39)] += (was & (s.shuts > 0) & s.under[i, food]).long()
        put = t & (s.r(s.n) < s.SHARE) & (s.age >= s.START); s.under = torch.where(t[:, None], put[:, None] & ((n3 == new[:, None]) | bool(s.ALL)), s.under); s.shuts = s.shuts + put; s.left = torch.where(put, s.LONG, s.left - 1); s.under = s.under & (s.left > 0)[:, None]
        s.age, s.near = s.age + 1, (s.near - 1).clamp(min=0); s.told = (s.near > 0) & (t & s.TELLS & ~put | (s.lift & (s.opened == food)) & bool(s.SAYS)); s.lift = torch.zeros_like(s.lift); return out
for x_ in os.environ.get('MOVE', '').split():
    k_, v_ = x_.split('='); setattr(Move, k_, [tuple(int(q) for q in p.split(':')) for p in v_.split(',')] if k_ == 'HOUSES' else type(getattr(Move, k_))(float(v_)))
assert 'ㅸ' not in I.WORLDS; I.WORLDS['ㅸ'] = Move; I.FLOOR['ㅸ'] = .5
