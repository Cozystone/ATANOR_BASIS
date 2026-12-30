"""(lead, 12-30 12:46, wall 1)  THE PARENT SHOWS, ONCE, AND NOT ONLY WHAT WORKS.
Found: taught by her own belly alone she hardly ever holds the way of a house (how4: .15 .00 .00 .29 after 24 looks) ; the push that points there is a whisper (memory).  One reason: the first cover of a visit is seldom opened soon, so there is little to hold and few later covers.
na (12:44): if the parent shows only the act that opens, she learns 'do again what the hand did most'.  So the parent of this house goes with her hand through the three ways in an order drawn by lot, until the lid opens.  The parent does not know the way either and says nothing.  Only what came of it tells.
And nothing is learnt from the looks in which the hand was led (the lesson is cut to the covers from the second on, dose_mix.py, letter c): she lives them, and learns only from her own hand afterwards.  No wish to imitate is given.
   letter ㋝  the first cover of a visit is led ; every later one is her own.  Pauses 0 3 8 16 32 looks, full of other deeds (㋜).
   letter ㋞  its twin: the same hand, the same acts in the same order, the same meal ; but after that first meal the way of the house is drawn anew by lot (once), so what was shown says nothing."""
import torch, infant2 as I, how_busy as HB
from infant2 import DEV, K
class Shown(HB.Even):
    turnabout = False
    def start(s): super().start(); s.lead_on = torch.ones(s.n, dtype=torch.bool, device=DEV)
    def step(s, a):
        n0 = s.nth.clone(); out = super().step(a); w = torch.tensor(s.ways, device=DEV)[s.ri(len(s.ways), s.n)]      # always drawn, so that the twins live the same lots
        if s.turnabout: s.way = torch.where((n0 == 0) & (s.nth == 1), w, s.way); s.NEED = torch.tensor(s.need, device=DEV)[s.way]
        return out
for k_, w_ in {'㋝': {}, '㋞': dict(turnabout=True)}.items(): assert k_ not in I.WORLDS; I.WORLDS[k_] = type('Shown' + k_, (Shown,), w_); I.FLOOR[k_] = 1 / 3
