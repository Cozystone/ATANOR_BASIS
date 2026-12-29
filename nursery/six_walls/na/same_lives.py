"""Many brains read at once, every one before the very same lives (12-30 07:45, seat na).  One by one a reading of 24 copies took hours on a busy PC, nearly all of it spent on starting the small steps; side by side it is one step for all.
   While `same(g, M, n)` holds, whatever a world draws from the generator g for M * n lives is drawn for n and laid down M times: life i of copy m is life i of copy 0 for as long as both do the same.  (Draws whose number hangs on what a copy did are drawn freely: the lives stay right, only no longer twins.)
   count(p, plan, seed, ..)   = night/strict/two_counts.count of every copy by itself, in one go        python same_lives.py (from nursery): is it so?"""
import torch, contextlib
REAL = dict(rand=torch.rand, randn=torch.randn, randint=torch.randint)
@contextlib.contextmanager
def same(g, M, n):
    N = M * n
    def size(a): return tuple(a[0]) if len(a) == 1 and isinstance(a[0], (tuple, list, torch.Size)) else tuple(a)
    def lay(f, z, k):      # z: the shape asked for
        if z and z[0] == N: x = f((n, *z[1:]), **k); return x.repeat(M, *[1] * (len(z) - 1))
        return f(z, **k)
    def two(name): return lambda *a, **k: lay(lambda z, **q: REAL[name](*z, **q), size(a), k) if k.get('generator') is g else REAL[name](*a, **k)
    def whole(*a, **k):
        if k.get('generator') is not g: return REAL['randint'](*a, **k)
        *lim, z = a if 'size' not in k else (*a, k.pop('size')); return lay(lambda z_, **q: REAL['randint'](*lim, z_, **q), tuple(z), k)
    torch.rand, torch.randn, torch.randint = two('rand'), two('randn'), whole
    try: yield
    finally: torch.rand, torch.randn, torch.randint = REAL['rand'], REAL['randn'], REAL['randint']
def count(T2, p, plan, seed, together=8, wipe=False, **kw):      # T2: the module two_counts ; how many copies go side by side ; wipe: the memory is new at every look
    M = len(p['where']); out = {}; I, J = T2.I, T2.J; b_ = J.beat
    if wipe: J.beat = lambda q, *a: b_(q, *a[:5], J.fresh(a[5][0].shape[0], a[5][0].shape[1], opts=a[6]), a[6])
    try:
        for m in range(0, M, together):
            q = {k: v[m:m + together] for k, v in p.items()}; m_ = len(q['where'])
            for k, n in plan:
                World = I.WORLDS[k]; ctx = [None]
                def world(N, gen, *a, **z): ctx[0] = same(gen, m_, N // m_); ctx[0].__enter__(); return World(N, gen, *a, **z)      # from the birth of the world to its end its dice are thrown for one copy and shown to all
                I.WORLDS[k] = world
                try: r = T2.count(q, [(k, n)], seed, **kw)[k]
                finally:
                    I.WORLDS[k] = World
                    if ctx[0]: ctx[0].__exit__(None, None, None)
                out.setdefault(k, []).append(r)
    finally: J.beat = b_
    return {k: torch.cat(v, 1) for k, v in out.items()}
if __name__ == '__main__':
    import sys, os, time, math; ARG = sys.argv[1:]; sys.path[:0] = ['fast9', '.', 'gates', 'body', 'night/strict', '../na_check']; sys.argv = ['x', '-']; os.environ['FOOD'] = '1'; import two_counts as T2; [__import__(x) for x in os.environ.get('ROOMFILES', '').split(',') if x]; n = int(ARG[0]); KN = ARG[1]; th = T2.E.load(ARG[2:]); th[:, T2.E.OFF['bank.trust'][0]] = math.log(.3); T2.DEV != 'cpu' and torch.cuda.set_per_process_memory_fraction(3 / (torch.cuda.get_device_properties(0).total_memory / 2 ** 30)); s1 = s2 = 0.; worst = 0.
    for wipe in (False, True):
        for k in KN if not wipe else KN[:3]:
            t = time.time(); a = torch.cat([count(T2, T2.E.named(th[m:m + 1]), [(k, n)], 515201, wipe=wipe)[k] for m in range(len(th))], 1); s1 += time.time() - t; t = time.time(); b = count(T2, T2.E.named(th), [(k, n)], 515201, wipe=wipe)[k]; s2 += time.time() - t; d = float((a - b).abs().max()); worst = max(worst, d); print(k, 'wiped' if wipe else '     ', 'one by one', ' '.join('%.3f' % float(x) for x in a[1]), '| together', ' '.join('%.3f' % float(x) for x in b[1]), '| largest difference of all four counts %.4f' % d, flush=True)
    print('one by one %.0f s, together %.0f s ; worst %.4f' % (s1, s2, worst))
