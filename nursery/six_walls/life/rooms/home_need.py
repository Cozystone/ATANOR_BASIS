"""Homes in which finding food again is worth something (12-30 05:15, seat life; the lead asked: is coming when called kept where following pays?).
At home as it was ('^') the belly is .997 whatever it does: a move of food costs a twentieth of a belly a look and is made good at the next touch.  Nothing it could learn there is worth anything, so whatever is learnt there is small change blown up.  Here the belly empties four times as fast (NEED, .2 a look; food gives .3, as everywhere): staying with food still fills it, but every look of searching costs a fifth of the belly.
  'ㅂ'  as '^': food moves by lot, nobody calls
  'ㅅ'  as ')': one move of food in five is called, truly, at the very look
  'ㄱ'  'ㄴ'  food goes round one set way, 1 or 2 (home_ways.Way, Two), and one move in five is called"""
import os, home_room as H, home_more, home_ways as W, infant2 as I
NEED = float(os.environ.get('NEED', .2))
class Need(H.Home):
    def start(s): super().start(); s.drain[:] = NEED
class Called(Need): TELL = .2
class One(W.Way):
    TELL = .2
    def start(s): super().start(); s.drain[:] = NEED
class Two(W.Two):
    TELL = .2
    def start(s): super().start(); s.drain[:] = NEED
for k_, c_ in (('ㅂ', Need), ('ㅅ', Called), ('ㄱ', One), ('ㄴ', Two)): assert k_ not in I.WORLDS, k_; I.WORLDS[k_] = c_; I.FLOOR[k_] = .5
