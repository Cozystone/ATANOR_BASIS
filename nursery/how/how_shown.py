"""(lead, 12-30, wall 1)  THE PARENT HOLDS HER HAND AND TRIES THIS AND THAT.
12:43 first form: at the first cover of a visit the parent goes with her hand through the three ways, in an order drawn by lot, until the lid opens.  The parent does not know the way and says nothing.  Only what came of it tells.
12:46 na, before any child lived here: the parent stops when it opens, so the LAST act under a cover is always the act that opened.  A hand that just does again what it last did under a cover would be right here, and wrong in na's exam.  (That hole is in every school so far: her own hand too stops when it opens.)
So now, by turns:
   cover 1          led through the three ways by lot, until it opens
   covers 2, 4 ..   led ONE act drawn by lot, two looks long ; if it opens she eats, if not the cover goes by itself.  So before every cover of her own the last act under a cover is a lot.
   covers 3, 5 ..   her own hand, no help.  Only these teach (dose_own.py, letter o).  Nothing is learnt from a led look ; no wish to imitate is given.
Pauses: 1 to 3 looks before a led cover, 1 3 8 16 32 (each as often) before her own, full of other deeds (how_busy.py).
   ㋝  that house
   ㋞  twin: the way is drawn anew each time a cover of her own begins, so nothing that was shown says anything
   ㋟  twin: at covers 2, 4 .. the parent does again the act that opens, so 'do again what was done last under a cover' is right
12:57 (na): the belly has a floor of .2 here, as in na's exam, so nobody starves.  Without it those whose led lot happened to open lived through the longest pause more often, and 'the last act under a cover' was right in .43 there (24,000 lives).   BELLY=0 gives the first form back."""
import os, torch, infant2 as I, how_busy as HB
from infant2 import DEV, K
class Shown(HB.Even):
    LONG, patience, FAR, blank, same, BELLY = (1, 3, 8, 16, 32), 1, 10 ** 6, False, False, float(os.environ.get('BELLY', .2))
    def start(s): super().start(); s.cov = torch.ones(s.n, dtype=torch.long, device=DEV); s.lead_on = torch.ones(s.n, dtype=torch.bool, device=DEV); s.pat = torch.full((s.n,), s.FAR, device=DEV)
    def gaps(s): u = s.r(s.n); return torch.where(s.cov % 2 == 1, 1 + (u * 3).long().clamp(max=2), torch.tensor(s.LONG, device=DEV)[(u * len(s.LONG)).long().clamp(max=len(s.LONG) - 1)])
    def step(s, a):
        s.floor = s.BELLY; out = super().step(a); new = s.shut & (s.since == 0); s.cov = s.cov + new; try_ = s.cov % 2 == 0; w = torch.tensor(s.ways, device=DEV)[s.ri(len(s.ways), s.n)]      # the lots are always drawn, so that the twins live the same ones
        s.lead_on = torch.where(new, try_, s.lead_on); s.pat = torch.where(new, torch.where(try_, 2, s.FAR), s.pat); s.at = torch.where(try_ & s.shut, 0, s.at)
        if s.blank: s.way = torch.where(new & ~try_, w, s.way); s.NEED = torch.tensor(s.need, device=DEV)[s.way]
        if s.same: s.plan = torch.where((new & try_)[:, None], (s.plan + s.way[:, None] - s.plan[:, :1]) % 3, s.plan)
        return out
for k_, w_ in {'㋝': {}, '㋞': dict(blank=True), '㋟': dict(same=True)}.items(): assert k_ not in I.WORLDS; I.WORLDS[k_] = type('Shown' + k_, (Shown,), w_); I.FLOOR[k_] = 1 / 3
def open_the_door(Y, G):      # (12:50, ga: what her hand touched, where it was and what came of it are true when she is led ; 'I did this' is not.)  As how_gap.open_the_door, and in a led look the four cells of her own act stay nought: neither 'I did' nor 'I lay still'
    s = open(G / 'anyroom.py', encoding='utf-8').read(); s = s[s.index('def lives('):s.index("if __name__ == '__main__':")]; a, f = 'if act else lp.argmax(1)', 'felt = J.felt_of(look, e, a, sense, al)'; assert s.count(a) == 1 and s.count(f) == 1; Y.LEAD, Y.LED, Y.CELLS = lead, None, slice(I.D + I.A, I.D + 2 * I.A)
    s = s.replace(a, a + '; a, LED_ = LEAD(ws, a, order, cut, back) if act else (a, None)').replace(f, f + '; felt[:, CELLS] = felt[:, CELLS] if LED_ is None else felt[:, CELLS] * (~LED_)[:, None]'); exec(compile(s, 'anyroom.lives+lead, true', 'exec'), Y.__dict__)
def lead(ws, a, order, cut, back):
    out, led = [], []
    for w, x in zip(ws, a[order].split(cut)):
        if getattr(w, 'p_lead', 0): y = w.guide(torch.full_like(x, -1)); led.append(y >= 0); out.append(torch.where(y >= 0, y, x))      # asked with 'no act of her own': wherever an act comes back, the parent led
        else: led.append(torch.zeros_like(x, dtype=torch.bool)); out.append(x)
    return torch.cat(out)[back], torch.cat(led)[back]
