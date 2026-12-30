"""(lead, 12-30 10:11 by the clock, wall 1)  The rooms that ask HOW, with time between the covers.
Found at 10:09 with the guided hand (guided.py): the home child's copy that had lived 15,360 how rooms knows after ONE cover how it is got here (.89 ; at birth -.05), and has forgotten it after eight looks of other life (.10).  In its rooms the next cover came at once, so nothing ever asked it to hold on.  And three births of four never came to it at all: they had stopped resting under a cover, so the way that wants rest was never found.
So here:
   1  after a meal there is time BETWEEN, 0 to 12 looks (by lot): lamp out, no cover, the same thing gives a small bite (a fifth of a meal) and then all lie elsewhere ; after that the cover is on again.  What was the way must be carried over that time.
      (10:16, na, before any child lived here: in my first form the shell lay empty and nothing was to be got between.  A hand that merely goes on doing what it last did, resting if it had rested, holds the way without a memory: right at every later cover.  With the bites everybody has the same small thing to do between, and a posture is broken off.)
   2  letter ㋚ only: at one cover in four a PARENT LEADS THE HAND through the ways, in an order drawn by lot, until it opens, and then to the food.  The parent does not know the way either and says nothing ; what comes of it her own belly tells.  Only while she learns, never when she is asked.   (Given by us, told as given: a leading hand.  It is nurture, not a part of her.)
   letters  ㋘ all three ways, time between     ㋚ the same, led at one cover in four     ㋙ the same as ㋘, the way drawn anew at every cover (nobody can know)"""
import torch, infant2 as I, how_rooms as H
from infant2 import DEV, K, whole
class Gap(H.How):
    G, p_lead, pace, bite, patience = 12, 0., 1., .2, 0; WAY_LOOKS = (3, 2, 2)      # patience: a cover not opened after so many looks (drawn for each between 3 and this) is gone, and the meal with it ; 0: it waits for ever
    def start(s):
        super().start(); n = s.n; z = lambda: torch.zeros(n, dtype=torch.long, device=DEV); s.drain = s.drain * s.pace; s.wait, s.at, s.left = z(), z(), z(); s.pat = 3 + (s.r(n) * max(1, s.patience - 2)).long(); s.lead_on, s.plan = s.r(n) < s.p_lead, s.r(n, 3).argsort(1); s.NW = torch.tensor(s.WAY_LOOKS, device=DEV)
    def sense(s): super().sense(); s.best = torch.where(s.wait > 0, s.fd, s.best)
    def guide(s, a):      # what the parent does with her hand, where it leads ; elsewhere her own act
        cur = s.plan[s.i, s.at]; led = s.lead_on & s.alive & (s.wait == 0); act = torch.where(s.shut, torch.where(cur == 0, s.fd, torch.where(cur == 1, K, (s.fd + 1) % 3)), s.fd); return torch.where(led, act, a)
    def step(s, a):
        e = a; al = s.alive; touch = e < K; food = touch & (e == s.fd); other = touch & ~food; kind = torch.where(food, 0, torch.where(other, 2, 1)); fresh = s.shut & (s.first < 0); s.first = torch.where(fresh, kind, s.first)
        hit = kind == s.way; s.cnt = torch.where(s.shut & hit, s.cnt + 1, torch.zeros_like(s.cnt)); opens = s.shut & (s.cnt >= s.NEED); calm = s.wait > 0; eats = food & ((~s.shut & ~calm) | (opens & (s.way == 0))) & al; bites = food & calm & al
        dv = torch.where(eats, s.good, torch.where(bites, s.good * s.bite, torch.where(other, -s.bad * s.harm, torch.zeros_like(s.good)))); right = torch.where(s.shut, hit, food); s.savour = dv * al; w0 = whole(s.store)
        s.store = (s.store + dv - s.drain).clamp(s.floor, 1) * al; died = al & (s.store <= 0); s.alive = al & ~died; s.t += 1; s.since = s.since + 1; s.opened.append(opens.clone())
        if s.told: s.log.append((eats.clone(), s.first.clone(), s.nth.clone(), s.since.clone(), s.way.clone()))
        s.left = torch.where(s.shut, s.left + 1, s.left); on = s.shut & ~opens & (s.left >= s.NW[s.plan[s.i, s.at]]); s.at, s.left = torch.where(on, (s.at + 1) % 3, s.at), torch.where(on, 0, s.left)
        lost = (s.shut & ~opens & al & (s.since >= s.pat)) if s.patience else torch.zeros_like(opens); o2, g2, l2, p2, q2 = s.r(s.n, 3).argsort(1), (s.r(s.n) * (s.G + 1)).long().clamp(max=s.G), s.r(s.n) < s.p_lead, s.r(s.n, 3).argsort(1), 3 + (s.r(s.n) * max(1, s.patience - 2)).long()      # always drawn, so that led and unled rooms are the same rooms
        s.shut = s.shut & ~opens & ~lost; s.wait = torch.where(eats | lost, g2, (s.wait - 1).clamp(min=0)); new = (eats | calm | lost) & (s.wait == 0); s.o = torch.where((new | bites | eats | lost)[:, None], o2, s.o); s.pat = torch.where(new, q2, s.pat); s.shut = (s.shut & ~eats) | new; s.nth = s.nth + eats; s.first = torch.where(new, -1, s.first); s.cnt = torch.where(new, 0, s.cnt); s.since = torch.where(new, 0, s.since); s.at, s.left = torch.where(new, 0, s.at), torch.where(new, 0, s.left); s.lead_on = torch.where(new, l2, s.lead_on); s.plan = torch.where(new[:, None], p2, s.plan)
        if s.lot: s.way = torch.where(eats, torch.tensor(s.ways, device=DEV)[s.ri(len(s.ways), s.n)], s.way); s.NEED = torch.tensor(s.need, device=DEV)[s.way]
        return (whole(s.store) - w0) * al, e, right, s.probe & al, died
for k_, w_ in dict(zip('㋘㋚㋙', (dict(), dict(p_lead=.25), dict(lot=True)))).items(): assert k_ not in I.WORLDS, k_; I.WORLDS[k_] = type('Gap' + k_, (Gap,), w_); I.FLOOR[k_] = 1 / 3
def lead(ws, a, order, cut, back): return torch.cat([w.guide(x) if getattr(w, 'p_lead', 0) else x for w, x in zip(ws, a[order].split(cut))])[back]
def open_the_door(Y, G):      # the lives in which she learns, with the leading hand in them (the shared file itself is not touched)
    s = open(G / 'anyroom.py', encoding='utf-8').read(); s = s[s.index('def lives('):s.index("if __name__ == '__main__':")]; a = 'if act else lp.argmax(1)'; assert s.count(a) == 1; Y.LEAD = lead; exec(compile(s.replace(a, a + '; a = LEAD(ws, a, order, cut, back) if act else a'), 'anyroom.lives+lead', 'exec'), Y.__dict__)
