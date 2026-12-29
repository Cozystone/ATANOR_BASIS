"""(12-30 05:50, seat 기억; no card, tiny numbers) Is the mended rule (night/live/turned.py) the old one where it should be, and new only where it should be?"""
import torch, importlib.util
ME = 'WORK/memory_seat/'
def mod(p, n): s = importlib.util.spec_from_file_location(n, p); m = importlib.util.module_from_spec(s); s.loader.exec_module(m); return m
new, old = mod(ME + '../nursery/night/live/turned.py', 't_new'), mod(ME + 'turned_before_free.py', 't_old'); torch.manual_seed(1)
class E: OFF = {'a': (0, 30, (6, 5)), 'b': (30, 34, (4,)), 'c': (34, 39, (1, 5)), 'd': (39, 51, (3, 4))}; DEV = 'cpu'; SIZE = 51
C, N = 4, 40; who = [0, 0, 1, 1]; mix = torch.randn(2, 51, 51) * .3; G = torch.stack([torch.stack([mix[w] @ torch.randn(51) for w in who]) for _ in range(N)])
def life(T, G, days, seed, th=None):
    g = torch.Generator().manual_seed(seed); th = torch.zeros(C, 51) if th is None else th
    for d in range(days):
        for t in range(12): T.step(th, G[int(torch.randint(0, N, (1,), generator=g))] + .5 + .1 * torch.randn(C, 51, generator=g), torch.full((C, 1), 1e-3), t % 4 == 0)
        T.evening(torch.tensor([True, True, False, True]), 1.)
    return th
a, b, c = life(old.Turned(E, N, lambda j: G[j], who), G, 3, 5), life(new.Turned(E, N, lambda j: G[j], who, free=False), G, 3, 5), life(new.Turned(E, N, lambda j: G[j], who), G, 3, 5)
single = torch.zeros(51, dtype=torch.bool); single[30:39] = True; dif = lambda x, y: float((x - y).abs().max() / x.abs().max())
print('all links pushed by childhood: old rule against the mended one, one day (no evening yet): %.1e' % dif(life(old.Turned(E, N, lambda j: G[j], who), G, 1, 5), life(new.Turned(E, N, lambda j: G[j], who), G, 1, 5)), '| after three evenings: differs because single rows are now added in the evening: %.1e ; free or not makes no difference here: %.1e' % (dif(a, c), dif(b, c)))
H = G.clone(); H[:, :, 10:15] = 0; H[:, :, 32] = 0; H[:, :, 36] = 0; q = lambda T, L=G: life(T, L, 1, 5); x, y, z = q(old.Turned(E, N, lambda j: H[j], who)), q(new.Turned(E, N, lambda j: H[j], who, free=False)), q(new.Turned(E, N, lambda j: H[j], who)); never = torch.zeros(51, dtype=torch.bool); never[10:15] = never[32] = never[36] = True
print('links childhood never pushed (a row, a bias, one of a single row): way in a day under the old rule %.1e , mended %.1e ; not free = the old rule to %.1e' % (float(x[:, never].norm()), float(z[:, never].norm()), dif(x, y))); print('   the other links: way old %.2e mended %.2e' % (float(x[:, ~never].norm()), float(z[:, ~never].norm())))
T = new.Turned(E, N, lambda j: G[j], who); th = life(T, G, 2, 7); keep = {k: ([w.clone() for w in v] if isinstance(v, list) else v.clone() if torch.is_tensor(v) else v) for k, v in T.state().items()}; torch.save(keep, ME + 'kt/turned_state_try.pt'); on = life(T, G, 2, 8, th.clone()); U = new.Turned(E, 3, lambda j: G[j], who); U.back(torch.load(ME + 'kt/turned_state_try.pt')); print('put off and on again: the two days after it differ by %.1e' % dif(on, life(U, G, 2, 8, th.clone())))
one = torch.stack([G[:, 0], G[:, 2]], 1); big = [0] * 8 + [1] * 8; L16 = torch.stack([one[:, w] for w in big], 1); A = new.Turned(E, N, lambda j: L16[j], big).deal([0, 0, 8, 8]); B = new.Turned(E, N, lambda j: L16[j][[0, 1, 8, 9]], who); print('measured by sixteen and dealt out against measured by the four: way of a day %.1e' % dif(life(A, G, 1, 5), life(B, G, 1, 5)))
