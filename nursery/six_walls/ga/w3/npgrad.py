"""npgrad.py (ga, 12-30 08:08): the push on her links with numpy alone.  No torch, no card, no door: 70 MB.
   V: a number that remembers how it was made.  The port of her brain (audit/mouth/port.py, beat) is run UNCHANGED with V's in the place of her links ; back() then gives the push on every link.
   Walk: the turned rule of memory_seat/keep_turn.py, word for word, in numpy (the axes are read with mouth/ptnp.py).
   python npgrad.py      checks the push against small differences"""
import os, sys; os.environ.setdefault('OPENBLAS_NUM_THREADS', '2')
import numpy as np; S_ = 'WORK/'; sys.path.insert(0, S_ + 'mouth'); import ptnp
def un(g, shape):      # sum away what was spread out
    while g.ndim > len(shape): g = g.sum(0)
    for a, z in enumerate(shape):
        if z == 1 and g.shape[a] != 1: g = g.sum(a, keepdims=True)
    return g
val = lambda x: x.d if isinstance(x, V) else x
class V:
    __slots__ = ('d', 'par', 'g'); __array_priority__ = 1000
    def __init__(s, d, par=()): s.d, s.par, s.g = d, par, None
    shape = property(lambda s: s.d.shape); ndim = property(lambda s: s.d.ndim); dtype = property(lambda s: s.d.dtype); T = property(lambda s: V(s.d.T, ((s, lambda g: g.T),)))
    def __len__(s): return len(s.d)
    def __getitem__(s, ix):
        def f(g): z = np.zeros_like(s.d); z[ix] += g; return z
        return V(s.d[ix], ((s, f),))
    def reshape(s, *z): z = z[0] if len(z) == 1 and isinstance(z[0], tuple) else z; return V(s.d.reshape(z), ((s, lambda g: g.reshape(s.d.shape)),))
    def sum(s, axis=None, keepdims=False):
        def f(g): g = g if keepdims or axis is None else np.expand_dims(g, axis); return np.broadcast_to(g, s.d.shape).astype(s.d.dtype)
        return V(s.d.sum(axis, keepdims=keepdims), ((s, f),))
    def mean(s, axis=None, keepdims=False): return s.sum(axis, keepdims) * (np.asarray(1. / (s.d.size if axis is None else np.prod([s.d.shape[a] for a in np.atleast_1d(axis)])), s.d.dtype))
    def max(s, axis=None, keepdims=False): return s.d.max(axis, keepdims=keepdims)      # only used to steady a softmax: no push goes through it
    def __array_ufunc__(s, uf, how, *x, **kw):
        assert how == '__call__' and not kw, (uf, how, kw); d = [val(q) for q in x]; n = uf.__name__
        if n == 'matmul':
            a, b = d; o = a @ b; fa = lambda g: un(g[..., None] * b if b.ndim == 1 else (g @ np.swapaxes(b, -1, -2)), a.shape); fb = lambda g: un(np.swapaxes(a, -1, -2) @ g if b.ndim > 1 else np.swapaxes(a, -1, -2) @ g[..., None], b.shape if b.ndim > 1 else (*b.shape, 1)).reshape(b.shape); fs = (fa, fb)
        elif n == 'add': o = d[0] + d[1]; fs = (lambda g: un(g, np.shape(d[0])), lambda g: un(g, np.shape(d[1])))
        elif n == 'subtract': o = d[0] - d[1]; fs = (lambda g: un(g, np.shape(d[0])), lambda g: un(-g, np.shape(d[1])))
        elif n == 'multiply': o = d[0] * d[1]; fs = (lambda g: un(g * d[1], np.shape(d[0])), lambda g: un(g * d[0], np.shape(d[1])))
        elif n in ('divide', 'true_divide'): o = d[0] / d[1]; fs = (lambda g: un(g / d[1], np.shape(d[0])), lambda g: un(-g * o / d[1], np.shape(d[1])))
        elif n == 'negative': o = -d[0]; fs = (lambda g: -g,)
        elif n in ('power', 'square'): p = d[1] if n == 'power' else 2; assert not isinstance(p, np.ndarray) or p.ndim == 0; o = d[0] ** p; fs = (lambda g: g * p * d[0] ** (p - 1), None)
        elif n == 'tanh': o = np.tanh(d[0]); fs = (lambda g: g * (1 - o * o),)
        elif n == 'exp': o = np.exp(d[0]); fs = (lambda g: g * o,)
        elif n == 'log': o = np.log(d[0]); fs = (lambda g: g / d[0],)
        elif n == 'sqrt': o = np.sqrt(d[0]); fs = (lambda g: g / (2 * o),)
        else: raise NotImplementedError(n)
        return V(o, tuple((q, f) for q, f in zip(x, fs) if isinstance(q, V)))
    def __array_function__(s, fn, types, args, kw):
        n = fn.__name__
        if n in ('concatenate', 'stack'):
            xs = list(args[0]); ax = args[1] if len(args) > 1 else kw.get('axis', 0); o = fn([val(q) for q in xs], ax); par = []
            if n == 'stack': par = [(q, (lambda j: lambda g: np.take(g, j, ax))(j)) for j, q in enumerate(xs) if isinstance(q, V)]
            else:
                e = np.cumsum([0] + [q.shape[ax] for q in xs]); a_ = ax % o.ndim; par = [(q, (lambda j: lambda g: g[(slice(None),) * a_ + (slice(e[j], e[j + 1]),)])(j)) for j, q in enumerate(xs) if isinstance(q, V)]
            return V(o, tuple(par))
        if n == 'einsum':
            sub, xs = args[0], list(args[1:]); ins, out = sub.replace(' ', '').split('->'); ins = ins.split(','); d = [val(q) for q in xs]; o = np.einsum(sub, *d, optimize=True); par = []
            for j, q in enumerate(xs):
                if isinstance(q, V): rest = [k for k in range(len(xs)) if k != j]; assert set(ins[j]) <= set(out) | set(''.join(ins[k] for k in rest)); par.append((q, (lambda j, rest: lambda g: np.einsum(','.join([out] + [ins[k] for k in rest]) + '->' + ins[j], g, *[d[k] for k in rest], optimize=True))(j, rest)))
            return V(o, tuple(par))
        if n == 'swapaxes': return V(np.swapaxes(s.d, *args[1:]), ((s, lambda g: np.swapaxes(g, *args[1:])),))
        raise NotImplementedError(n)
for k_, u_ in dict(add=np.add, sub=np.subtract, mul=np.multiply, truediv=np.true_divide, matmul=np.matmul, pow=np.power).items(): setattr(V, f'__{k_}__', (lambda u: lambda a, b: u(a, b) if isinstance(b, (V, np.ndarray)) or np.isscalar(b) else NotImplemented)(u_)); setattr(V, f'__r{k_}__', (lambda u: lambda a, b: u(b, a))(u_))
V.__neg__ = lambda s: np.negative(s)
def back(o, seed=1.):      # the push of o on everything it was made from
    seen, order, stack = set(), [], [(o, False)]
    while stack:
        q, done = stack.pop()
        if done: order.append(q); continue
        if id(q) in seen: continue
        seen.add(id(q)); stack.append((q, True)); stack.extend((p, False) for p, _ in q.par)
    o.g = np.full_like(o.d, seed) if np.ndim(seed) == 0 else np.asarray(seed, o.d.dtype)
    for q in reversed(order):
        if q.g is None: continue
        for p, f in q.par: g = f(q.g); p.g = g if p.g is None else p.g + g
        if q.par: q.g = None
class Walk:      # memory_seat/keep_turn.py's rule, one child
    AX = NM = None
    @classmethod
    def axes(c, name='axes_one5.pt'):
        A = ptnp.load(S_ + 'memory_seat/' + name); c.NM = ptnp.load(S_ + 'memory_seat/shapes.pt')['names']; c.NL = max(b for _, a, b, _ in c.NM); F = np.asarray(A['FT'], np.float64).reshape(1, -1) if np.ndim(A['FT']) == 1 else np.asarray(A['FT'], np.float64); c.AX = dict(FT=F[0], F=np.asarray(A['F'], np.float64).reshape(-1), U={k: (np.asarray(l, np.float32), np.asarray(r, np.float32)) for k, (l, r) in A['U'].items()})
    def __init__(s, P, lr, damp=.01, b1=.9, b2=.999): s.AX is None and s.axes(); s.P, s.lr, s.b1, s.b2, s.n = P, lr, b1, b2, 0; F = s.AX['FT']; s.W = ((F > 0) / (F + damp * F[F > 0].mean())).astype(np.float32); s.used = (s.AX['F'] > 0).astype(np.float32); s.m = s.v = None
    def turn(s, g, back=False):
        o = g.copy()
        for k, a, b, z in s.NM:
            if k in s.AX['U']: l, r = s.AX['U'][k]; w = g[a:b].reshape(z); o[a:b] = (l @ w @ r.T if back else l.T @ w @ r).reshape(b - a)
        return o
    def step(s, grads):      # grads: name -> push
        d = np.zeros(s.NL, np.float32)
        for k, a, b, z in s.NM:
            if grads.get(k) is not None: d[a:b] = grads[k].reshape(-1)
        d = d * s.used; s.m, s.v = (np.zeros_like(d), np.zeros_like(d)) if s.m is None else (s.m, s.v); s.n += 1; s.m += (1 - s.b1) * (d - s.m); s.v += (1 - s.b2) * (d * d - s.v); m, v = s.m / (1 - s.b1 ** s.n), s.v / (1 - s.b2 ** s.n); t = s.turn(m)
        quick = float((m * m / (np.sqrt(v) + 1e-8)).sum(dtype=np.float64)) / max(float((s.W * t * t).sum(dtype=np.float64)), 1e-30); way = s.turn(s.W * t, True) * s.used * np.float32(s.lr * quick)
        for k, a, b, z in s.NM:
            if k in s.P: s.P[k] = (s.P[k] - way[a:b].reshape(np.shape(s.P[k]))).astype(np.float32)
        return float(np.sqrt((way ** 2).sum()))
def brain(birth=None):      # the port, its own links or those of a birth
    src = open(S_ + 'audit/mouth/port.py', encoding='utf-8').read().split("if __name__ == '__main__':")[0]; port = {}; exec(src, port)
    if birth: d = ptnp.load(birth if os.path.exists(birth) else S_ + f'nursery/out/snap/one5_yIL892ADGHKNPRJm_{birth}_u300.pt'); port['P'].update({k: np.asarray(d[k], np.float32) for k in port['P'] if k in d})
    port['OPEN'] = np.repeat(port['sg'](port['P']['bank.ear']), port['CB'], axis=1); return port
def wear(port, P): port['P'] = P; port['OPEN'] = np.repeat(port['sg'](P['bank.ear']), port['CB'], axis=1)
def pushes(port, P, look, store, act, weigh):      # weigh(log chances of the four acts, n 4) -> dloss/dlogp ; from an empty mind, nothing felt, nothing heard.  Returns the pushes on every link and the log chances
    keep = port['P']; Vs = {k: V(v) for k, v in P.items()}; port['P'] = Vs; port['OPEN'] = np.repeat(port['sg'](P['bank.ear']), port['CB'], axis=1); n = len(look); lg, _ = port['beat'](look, store, np.zeros((n, 8), np.float32), np.zeros((n, 17), np.float32), port['fresh'](n)); port['P'] = keep
    mx = lg.d.max(1, keepdims=True); e = np.exp(lg - mx); lp = (lg - mx) - np.log(e.sum(1, keepdims=True)); back(lp, weigh(lp.d)); return {k: v.g for k, v in Vs.items()}, lp.d
if __name__ == '__main__':
    port = brain(); P = {k: v.astype(np.float64) for k, v in port['P'].items()}; rs = np.random.RandomState(0); look = port['eye'](rs.rand(5, 3, 3)).astype(np.float64); sto = rs.rand(5); c = rs.randn(5, 4); f = lambda Q: (wear(port, Q), port['beat'](look, sto, np.zeros((5, 8)), np.zeros((5, 17)), tuple(x.astype(np.float64) for x in port['fresh'](5)))[0])[1]; lsm = lambda x: x - x.max(1, keepdims=True) - np.log(np.exp(x - x.max(1, keepdims=True)).sum(1, keepdims=True))
    G, lp = pushes(port, P, look, sto, None, lambda lp: c); print('log chances: largest difference', float(np.abs(lp - lsm(f(P))).max())); bad = []
    for k, g in G.items():
        r = rs.randn(*P[k].shape); e = 1e-5; Q1, Q2 = dict(P), dict(P); Q1[k], Q2[k] = P[k] + e * r, P[k] - e * r; num = ((c * lsm(f(Q1))).sum() - (c * lsm(f(Q2))).sum()) / (2 * e); an = 0. if g is None else float((g * r).sum()); bad.append((abs(num - an) / max(abs(num), abs(an), 1e-6), k, num, an))
    bad.sort(reverse=True); [print(f'{k:22s} by small steps {a:+.6f}  by back() {b:+.6f}  apart {d:.1e}') for d, k, a, b in bad[:8]]; print(len(bad), 'kinds of links, worst', bad[0][0]); Walk.axes(); print('names in the rule', len(Walk.NM), 'numbers', Walk.NL, '| links of the port the rule does not know:', [k for k in P if k not in [x[0] for x in Walk.NM]])
