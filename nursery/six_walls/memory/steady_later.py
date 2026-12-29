"""(seat 기억, asked for by the lead, 12-30 07:02) steady_check.py once more, on copies that have lived half a day: does what comes again of a push at home grow small when home is known, so that the door shuts by itself?   No card.
the brains: c1's copies (the turned rule, +news): at home all day (part 4 of 8 = 24,576 looks) and in new rooms all day, each asked at home and in new rooms, with the home child's memory in hand ; same dice as steady_check for the birth.     python steady_later.py LIVES"""
import sys, os; ME_ = 'WORK/memory_seat/'; src = open(ME_ + 'called_lean3.py', encoding='utf-8').read().split('\nC = torch.load(')[0]; exec(compile(src, 'called_lean3', 'exec')); FLOOR = .545; torch.set_num_threads(3)
T = nights.own(ME + 'axes_one5.pt', NM, 1, free=False); rw = T.W[0].sqrt(); turn_ = lambda g: torch.cat([T.turn(x[None]) for x in g]) * rw; birth = th0.clone(); CELL = torch.zeros(NL, dtype=torch.bool); [CELL.__setitem__(slice(a, b), True) for k, a, b, z in NM if k.startswith('cell.')]
def again(g): n = len(g); s = g.sum(0); own = g.square().sum(); return float((s @ s - own) / (n * (n - 1)) / (own / n)), float((own / n).sqrt())
old = {}
for name, file, c in (('at home all day, half a day', 'night/calm/c1/d4.pt', 3), ('at home all day, a day', 'night/calm/c1/d8.pt', 3), ('in new rooms all day, half a day', 'night/calm/c1/d4.pt', 7)):
    D = torch.load(file, map_location='cpu', weights_only=False)[c]; th0 = torch.cat([D[k].reshape(1, -1).float() if k in D else birth[:, a:b] for k, a, b, z in NM], 1); print(f'== {name} (way gone {float((th0 - birth).norm()):.2f})', flush=True); way = T.turn(th0 - birth)[0]
    for place in ('home', 'new'):
        G = []; raw_ = []
        for half in (0, 1): rec, st0 = live(place, 900 + 50 * half); g, raw, odd = lessons(rec, st0, False); G.append([turn_(x) for x in g]); raw_.append(raw)
        z = [torch.cat([G[0][k], G[1][k]]) for k in range(3)]; al = sum(z); u = -(way / rw.clamp(min=1e-30)); u = u / u.norm()      # how far the pushes still ask for more of the way it has gone (cosine in the measure of the rule)
        print(f'  {place:5s} spread of the surprise {sum(raw_) / 2:.3f} | comes again in another life (length): ' + '   '.join(f'{nm} %.3f (%.0f)' % again(x) for nm, x in zip(('surprise', 'worth', 'feeling', 'all three'), (*z, al))) + f' | core %.3f rest %.3f' % (again(al[:, CELL])[0], again(al[:, ~CELL])[0]) + f' | does the way gone so far still help here (cosine, mean over lives) {float((al @ u / al.norm(dim=1)).mean()):+.3f} | {time.time() - t0:.0f} s', flush=True)
