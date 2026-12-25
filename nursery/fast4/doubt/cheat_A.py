"""room A (.883 held) has no line of the second tier.  What do cheap beings get?  One look that fed last; win-stay lose-shift; a small table 'after THIS outcome THAT thing paid' (no hidden state, no lamp)."""
from read import *
N, SEED = int(sys.argv[1]), int(sys.argv[2])
class B:
    def __init__(s, n): s.n, s.i = n, torch.arange(n); s.g = torch.Generator().manual_seed(77); s.wipe()
    def r(s, *z): return torch.rand(*z, generator=s.g)
def parts(x): return x[:, :24].view(-1, 3, 8), x[:, 32], x[:, 33] > .5, x[:, 34:42], x[:, 42:46], x[:, 50]
class Base(B):
    """names things by their looks (three a life) and, if by_place, remembers places too; y: +1 fed, 0 neither, -1 hurt, read off the belly's own step"""
    def wipe(s): s.M = torch.full((s.n, 3, 8), 9.); s.c = torch.zeros(s.n, dtype=torch.long); s.b = None; s.t = 0; s.start()
    def start(s): pass
    def names(s, look):
        id = torch.zeros(s.n, 3, dtype=torch.long)
        for j in range(3): m = (look[:, j, None] - s.M).abs().sum(2) < 1e-4; hit = m.any(1); q = torch.where(hit, m.long().argmax(1), s.c.clamp(max=2)); s.M[s.i, q] = look[:, j]; s.c = s.c + ~hit; id[:, j] = q
        return id      # which thing stands at each place
    def outcome(s, x):
        look, b, lamp, fl, e, f = parts(x); touched = e[:, :3].sum(1) > 0; up, no, bad = (s.b + .10).clamp(.2, 1), (s.b - .05).clamp(.2, 1), (s.b - .20).clamp(.2, 1); y = torch.where((b - up).abs() < 1e-4, 1, torch.where((b - no).abs() < 1e-4, 0, -1)); thing = ((fl[:, None] - s.M).abs().sum(2)).argmin(1); return touched, thing, e.argmax(1), y
class WSLS(Base):
    def start(s): s.go = (s.r(s.n) * 3).long()
    def act(s, x):
        look = parts(x)[0]; id = s.names(look)
        if s.t: tch, th, pl, y = s.outcome(x); s.go = torch.where(y > 0, th, (th + 1 + (s.r(s.n) < .5).long()) % 3)
        s.b = x[:, 32].clone(); s.t += 1; return (id == s.go[:, None]).long().argmax(1)
class After(Base):
    """a table: context = (thing touched last, how it felt), entry = moving mean of what each thing brought right after such a context.  places=True: things and places both, the better predictor wins; lamp=True: the lamp now is part of the context"""
    rate, places, lamp, more, opt = .5, True, False, False, .3
    def start(s): c = 9 * (2 if s.lamp else 1) * (9 if s.more else 1); s.Q = [torch.full((s.n, c + 1, 3), s.opt), torch.full((s.n, c + 1, 3), s.opt)]; s.ctx = [torch.full((s.n,), c)] * 2; s.err = [torch.zeros(s.n), torch.zeros(s.n)]; s.prev = [torch.zeros(s.n, dtype=torch.long)] * 2
    def act(s, x):
        look, b, lamp, fl, e, f = parts(x); id = s.names(look)
        if s.t:
            tch, th, pl, y = s.outcome(x)
            for z, what in enumerate((th, pl)):
                q = s.Q[z][s.i, s.ctx[z], what]; s.err[z] = .9 * s.err[z] + (y - q).abs(); s.Q[z][s.i, s.ctx[z], what] = q + s.rate * (y - q); o = what * 3 + (y + 1)
                full = o * 9 + s.prev[z] if s.more else o; s.prev[z] = o; s.ctx[z] = full * 2 + lamp.long() if s.lamp else full
        s.b = b.clone(); s.t += 1; v0 = s.Q[0][s.i, s.ctx[0]].gather(1, id); v1 = s.Q[1][s.i, s.ctx[1]]; v = torch.where((s.err[1] < s.err[0])[:, None] & torch.tensor(s.places), v1, v0); return (v + 1e-3 * s.r(s.n, 3)).argmax(1)
mk = lambda c, **k: type(c.__name__, (c,), k)
if __name__ == '__main__':
    print('line: A .883 held; alone .594')
    for k, c in {'win-stay, lose-shift on things': WSLS, **{f'table after the last outcome, rate {r}': mk(After, rate=r) for r in (.3, .5, .8)}, 'the same, things only .5': mk(After, places=False), 'the same with the lamp .5': mk(After, lamp=True), 'table after the last two outcomes .5': mk(After, more=True), 'table after the last two outcomes .8': mk(After, more=True, rate=.8), 'last outcome, no hope of the unknown .5': mk(After, opt=0.)}.items(): a = right(c, 'A', N, SEED); print(f'{k:45s} A {a[0]:.3f} ({a[1]:.4f})', flush=True)
    for b in (4271, 4276, 4281, 4285): a = right(infant(b), 'A', 2000, SEED); print(f'practice infant {b}: A {a[0]:.3f} ({a[1]:.4f})', flush=True)
