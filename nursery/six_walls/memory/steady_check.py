"""(12-30 06:40, seat 기억; no card) Can the being tell by itself where there is something to learn?  The lead found (calm/complaint.py): at home the lesson 'what does a touch feel like' complains all day about what no one can learn (the food moves by lot) ; its size does not tell it from the complaint in new rooms.  Here: does what one stretch of life pushes come again in ANOTHER stretch of the same kind?
Brain of the home child at birth, standing still, from its own memory ; N lives of four minutes: at home, in new rooms (k p r w), in rooms of childhood.  The push of each lesson over the last two minutes, life by life, relived from the memory of then, looked at in the measure of the rule (W, along its axes).
 1  how much of one life's push is found again in another's: mean over pairs of <g_i, g_j> over the mean <g_i, g_i>, by place and lesson
 2  a day of T pushes by several rules, the brain standing still (first order): what the way of a day in new rooms gains there on OTHER lives ; what the way of a day at home does to the leaning on the called thing (called_lean2.pt) and to the acts in childhood ; every rule given the rate at which its gain in new rooms is that of the plain one.
    plain ; one number for the brain (+now) ; one number a lesson ; every direction by itself ; every direction and lesson by itself.   A number is: what comes again of the push / the push, from the means so far (before this push), chance taken off (SVAG, Balles & Hennig 2018 ; vSGD, Schaul 2013)
python steady_check.py LIVES KEEP"""
import sys, os; ME_ = 'WORK/memory_seat/'; KEEP = float(sys.argv[2]); src = open(ME_ + 'called_lean3.py', encoding='utf-8').read().split('\nC = torch.load(')[0]; sys.argv = sys.argv[:2]; exec(compile(src, 'called_lean3', 'exec')); FLOOR = .545; torch.set_num_threads(3)
C = torch.load(ME + 'kt/called_lean2.pt', map_location='cpu', weights_only=False); Gf, G0 = C['Gf'], C['G0']; KC = C['K']['childhood'] if 'childhood' in C['K'] else None; T = nights.own(ME + 'axes_one5.pt', NM, 1, free=False); rw = T.W[0].sqrt(); print('kept in the file:', {k: (tuple(v.shape) if torch.is_tensor(v) else type(v).__name__) for k, v in C.items()}, list(C['K']), flush=True)
def turn_(g): return torch.cat([T.turn(x[None]) for x in g]) * rw      # life by life: the push in the measure of the rule ; <a, b> of these is the gain to the first order
G = {}
for place in ('home', 'new', 'old'):
    for half in (0, 1):
        if place == 'old':      # rooms of childhood only: the 'mixed' life without a home
            keep_ = live; txt = src[src.index('def live(kind, seed)'):src.index('def lessons(')].replace("where = ['home' if", "where = [CHILD[(i * 5 + v) % 16] for i in range(N)] if kind == 'old' else ['home' if"); exec(compile(txt.replace('@torch.no_grad()\n', ''), 'live_old', 'exec'), globals()); live = torch.no_grad()(live)
        rec, st0 = live(place, 900 + 50 * half); g, raw, odd = lessons(rec, st0, False); G[place, half] = [turn_(x) for x in g]; print(f'{place:5s} half {half}: surprise unscaled {raw:.3f} | {time.time() - t0:.0f} s', flush=True)
CELL = torch.zeros(NL, dtype=torch.bool); [CELL.__setitem__(slice(a, b), True) for k, a, b, z in NM if k.startswith('cell.')]; print('links of the core', int(CELL.sum()), 'of', NL)
def again(g): n = len(g); s = g.sum(0); own = g.square().sum(); return float((s @ s - own) / (n * (n - 1)) / (own / n)), float((own / n).sqrt())
print('1  how much of a push comes again in another life (and how long a push is, in the measure of the rule)')
for place in ('home', 'new', 'old'): z = [torch.cat([G[place, 0][k], G[place, 1][k]]) for k in range(3)]; print(f'  {place:5s} ' + '   '.join(f'{nm} %.3f (%.2f)' % again(x) for nm, x in zip(('surprise', 'worth', 'feeling', 'all three'), (*z, sum(z)))), flush=True)
print('   gain on another life of the same kind from one step on one life, in hundredths of what the step itself is long (mean over pairs of <g_i, g_j>): the core | the rest')
for place in ('home', 'new', 'old'): z = [torch.cat([G[place, 0][k], G[place, 1][k]]) for k in range(3)]; print(f'  {place:5s} ' + '   '.join(nm + ' ' + ' | '.join('%.3f of %.2f' % (again(x[:, c])[0] * again(x[:, c])[1] ** 2, again(x[:, c])[1] ** 2) for c in (CELL, ~CELL)) for nm, x in zip(('surprise', 'worth', 'feeling', 'all three'), (*z, sum(z)))), flush=True)
for a, b in (('home', 'new'), ('home', 'old'), ('new', 'old')): print(f'     one way, {a} and {b}: ' + ' '.join('%+.2f' % float((x := torch.cat([G[a, 0][k], G[a, 1][k]]).mean(0)) @ (y := torch.cat([G[b, 0][k], G[b, 1][k]]).mean(0)) / x.norm() / y.norm()) for k in range(3)))
seen = lambda x: torch.cat([T.turn(y[None]) for y in x]) * T.W[0].clamp(min=1e-30).sqrt()      # a reader's eye in the same measure: <seen(G0), way> is the change of the leaning
E0, EK = seen(torch.cat([G0, Gf])), seen(KC) if KC is not None else None
def day(gs, rule, order):      # the way of a day (in the measure), pushes in this order
    m = [torch.zeros_like(gs[0][0]) for _ in range(4)]; v = [torch.zeros_like(gs[0][0]) for _ in range(4)]; w1 = w2 = 0.; way = torch.zeros_like(gs[0][0]); say = []
    for i in order:
        parts = [g[i] for g in gs]; al = sum(parts); xs = [*parts, al]
        if w1 > 0:
            ch = w2 / w1 ** 2; one = lambda k: float(((m[k] / w1).square().sum() - ch * (v[k] / w1).sum()) / ((1 - ch) * (v[k] / w1).sum() + 1e-30)); each = lambda k: (((m[k] / w1).square() - ch * v[k] / w1) / ((1 - ch) * v[k] / w1 + 1e-30)).clamp(0, 1)
            f = {'plain': lambda: al, 'brain': lambda: al * max(one(3), 0.), 'lesson': lambda: sum(p * max(one(k), 0.) for k, p in enumerate(parts)), 'direction': lambda: al * each(3), 'both': lambda: sum(p * each(k) for k, p in enumerate(parts))}[rule](); way += f; say.append([one(k) for k in range(4)])
        w1, w2 = KEEP * w1 + 1 - KEEP, KEEP ** 2 * w2 + (1 - KEEP) ** 2
        for k in range(4): m[k].lerp_(xs[k], 1 - KEEP); v[k].lerp_(xs[k] ** 2, 1 - KEEP)
    return -way, torch.tensor(say)[-8:].mean(0)
print(f'2  a day of {N} pushes, keep {KEEP}: gain in new rooms on other lives ; harm to the calls, from the day at home (and from the day in new rooms), mean square, at the rate at which the gain is that of the plain rule ; the same for the acts of childhood')
ref = None; test = sum(x.mean(0) for x in G['new', 1])
for rule in ('plain', 'brain', 'lesson', 'direction', 'both'):
    gain = harmh = harmn = kh = kn = 0.; sayh = sayn = 0.; R_ = 4
    for r_ in range(R_): o = torch.randperm(N, generator=torch.Generator().manual_seed(r_)).tolist(); (wn, sn), (wh, sh) = day(G['new', 0], rule, o), day(G['home', 0], rule, o); gain += float(-(test @ wn)) / R_; harmh += float((E0 @ wh).square().mean()) / R_; harmn += float((E0 @ wn).square().mean()) / R_; kh += float((EK @ wh).square().mean()) / R_ if EK is not None else 0.; kn += float((EK @ wn).square().mean()) / R_ if EK is not None else 0.; sayh, sayn = sayh + sh / R_, sayn + sn / R_
    ref = ref or gain; c = ref / gain; print(f'  {rule:10s} gain {gain / ref:.3f} of the plain | at the same gain: calls, from home {harmh * c * c:.3f} (from new {harmn * c * c:.3f}) | childhood, from home {kh * c * c:.3f} (from new {kn * c * c:.3f}) | what it thought comes again, surprise worth feeling all: at home ' + ' '.join('%.3f' % float(x) for x in sayh) + ' in new rooms ' + ' '.join('%.3f' % float(x) for x in sayn), flush=True)
print('%.0f s' % (time.time() - t0))
