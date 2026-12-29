"""(12-30 05:05, seat 기억; asked for by ga) The night's walker of keep_turn.py with one thing more: what a night has taught can be kept against the nights to come.  Same steps as Walk to the last digit until hold() is called; every copy has its own measure (1,938,720 numbers a copy, 8 MB, however many nights).
   opt = Kept(P, LR) ; opt.zero_grad() ; loss.backward() ; opt.step()          as before
   opt.hold(lean, n, weight=1.)      after the last step of a night: lean(j) -> (copies) the log-chance of ONE act drawn from what the empty mind would do now, at the j-th dream of that night, one dream at a time.  How each leans on the links is added to childhood's measure, as much as `weight` kinds of room out of sixteen.
Why not the pushes of the night itself: they go to nought as it learns, and nought would keep nothing.  FREE=1: links that childhood never pushed may move (12-30 05:45; without it they stand still, as in Walk).  Since 05:45 hold() also counts the links that are not part of a matrix.
Family: online EWC (Schwarz 2018), online Laplace (Ritter 2018), in the axes of EKFAC."""
import sys, torch
ME = 'WORK/memory_seat/'; exec(open(ME + 'keep_turn.py', encoding='utf-8').read().split("\np = '")[0]); sys.path.append(ME + '../nursery/night/live'); import nights
class Kept(Walk):
    def __init__(s, P, lr, **k): super().__init__(P, lr, **k); s.T = nights.own(ME + os.environ.get('AXES', 'axes_one5.pt'), NM, len(next(iter(P.values()))), free=os.environ.get('FREE') == '1'); s.W, s.used = s.T.W, s.T.used
    def turn(s, g, back=False): return s.T.turn(g, back)
    def hold(s, lean, n, weight=1., which=None):
        for j in range(n):
            s.zero_grad(); lean(j).sum().backward(); d = torch.zeros(s.T.M, NL)
            for k, a, b, z in NM:
                if k in s.P and s.P[k].grad is not None: d[:, a:b] = s.P[k].grad.reshape(s.T.M, -1)
            s.T.take(d)
        s.zero_grad(); s.T.evening(torch.ones(s.T.M, dtype=torch.bool) if which is None else which, weight, rooms=1 / 64); s.W, s.used = s.T.W, s.T.used
