"""room P, third try: a being that uses ONE measure only (the line is meant to show that the TWO measures of this life are told apart).
OneOf: keeps the scene-relative sum (8 numbers) and then looks at its single strongest number only.  Half: is told one of the two true measures (not a legal cheat: it is the bound for 'half the relation')."""
from cheat_P2 import *
class OneOf(Tr):
    cent, first, top = True, False, 1
    def act(s, x):
        look, b, fl, e, a, f = parts(x); keep = s.W; Tr.act(s, x); W = s.W; k = W.abs().topk(s.top, 1).indices; m = torch.zeros_like(W).scatter_(1, k, 1.); V = (W * m).sign() if s.flat else W * m
        z = (look * V[:, None]).sum(2); same = (look - fl[:, None]).abs().sum(2) < 1e-6; return (z + 1e6 * (same & (f > 0)[:, None]) - 1e3 * (same & (f <= 0)[:, None]) + 1e-6 * s.r(s.n, 3)).argmax(1)
    flat = True
class Half(B):
    def wipe(s): pass
    def act(s, x): V = torch.zeros(s.n, 8); d = E.SEEN[1]; k = d.abs().topk(2, 1).indices[:, 0]; V[s.i, k] = d[s.i, k]; return ((parts(x)[0] * V[:, None]).sum(2)).argmax(1)
if __name__ == '__main__':
    for k, c in {'one strongest measure of the sum, sign only': OneOf, 'one strongest measure, each thing once': mk(OneOf, first=True), 'one strongest measure, mends the error .2': mk(OneOf, eta=.2, vals=(1., 0., -1.)), 'two strongest measures, sign only': mk(OneOf, top=2), 'two strongest, mends the error .2': mk(OneOf, top=2, eta=.2, vals=(1., 0., -1.)), 'three strongest': mk(OneOf, top=3, flat=False), 'four strongest': mk(OneOf, top=4, flat=False)}.items(): say(k, room_P(c, N, SEED))
