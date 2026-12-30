"""seat maker, 12-30 11:25: DOES HER HAND HAVE A REASON TO HESITATE, AND DOES THE HESITATION GROW AS SHE FORGETS?  The lines were written before (hesitate_lines.txt, 11:17).
margin: how far the loudest of her four voices stands above the next (a hand that leaves when one voice is ahead by enough leaves after a time that goes as 1 / margin).
A  free life at the plain table, true looks nobody met: margin of a reach for a thing whose last touch here fed (known) against one never touched here (unknown) ; the same with her memory cut at every look ; and of one known and one unknown reach drawn by lot, how often the known has the larger one (what a parent sees who sees single reaches)
B  three things, each touched twice by a led hand, one feeds ; then 0, 8, 24, 48 looks of other life, hand led by lot ; then the three are back at other places, belly one half, hand empty: one look.  never: three things she never met come instead ; cut: the same life with its memory emptied before that look
   python hesitate.py FILE[:copies] ..      LIVES=256  DICE=21      (processor, the engine the newer brains were taught in)"""
import sys, os, math, time; HERE_ = 'WORK/'; ARG = sys.argv[1:]; sys.path[:0] = [HERE_ + 'nursery/fast9', HERE_ + 'nursery', HERE_ + 'nursery/gates', HERE_ + 'nursery/body', HERE_ + 'maker/day']; sys.path.append(HERE_ + 'na_check'); os.environ['FOOD'] = '1'; os.environ['TRUE'] = '1'
import torch, numpy as np, gift; torch.set_num_threads(int(os.environ.get('OMP_NUM_THREADS', 3))); t0 = time.time(); n, DICE = int(os.environ.get('LIVES', 256)), int(os.environ.get('DICE', 21)); D_ = {'__name__': 'x'}; exec(compile(open(HERE_ + 'maker/day/exam_day.py', encoding='utf-8').read(), 'exam_day', 'exec'), D_); J, I, Td, stack = (D_[k] for k in ('J', 'I', 'Td', 'stack')); OP, K, A, D = gift.OP, 3, 4, 8
P, names = [], []
for x in ARG: f, *c = x.split(':'); q = stack([f]); c = [int(v) for v in c[0].split(',')] if c else range(len(q['where'])); P.append({k: v[list(c)] for k, v in q.items()}); names += [f.split('/')[-1][:-3] + f':{j}' for j in c]
P = {k: torch.cat([q[k] for q in P]) for k in P[0]}; P['bank.trust'][:, 0] = math.log(.3); M = len(names); print('brains', names, 'lives', n, 'dice', DICE, flush=True); f2 = lambda x: ' '.join(f'{float(y):.2f}' for y in x)
@torch.no_grad()
def free(cut, n=max(64, n // 2), visits=3):
    N = M * n; g = torch.Generator().manual_seed(DICE); Rm = type('X', (I.WORLDS['상'],), dict(BANK=Td.bank('unseen'))); W = lambda x: x.view(M, n, *x.shape[1:]).float(); st = J.fresh(M, n, opts=OP); felt = torch.zeros(N, 17); ix = torch.arange(N); store = None; R = []
    for v in range(visits):
        w = Rm(N, g, True); w.floor, w.harm = .2, 1.; w.store = store.clone() if v else w.store; c, l = torch.zeros(N, 3), torch.zeros(N, 3)
        for t in range(64):
            w.sense(); look, near = w.look.clone(), w.near.clone()
            if cut: st, felt = J.fresh(M, n, opts=OP), felt * 0
            lg, _, _, st = J.beat(P, W(look), W(w.store), W(w.lamp), W(w.sound), W(felt), st, OP); lg = lg.reshape(N, A); a = lg.argmax(1); two = lg.topk(2, 1)[0]; k = near[ix, a.clamp(max=2)]; go = (a < K) & (k >= 0); k = k.clamp(min=0); al = w.alive.float(); R.append(torch.stack([go.float(), two[:, 0] - two[:, 1], c[ix, k], l[ix, k], (ix // n).float()], 1))
            r, e, *_ = w.step(a); h, sv = w.met, w.savour.float(); m = h >= 0; c[ix[m], h[m]] += 1; l[ix[m], h[m]] = torch.sign(sv[m] - 1e-3); felt = w.true(J.felt_of(look, e, a, sv, al), look, e, a)
        store = w.store.clone()
    R = torch.cat(R).numpy(); R = R[R[:, 0] > 0]; out = []
    for b in range(M): q = R[R[:, 4] == b]; un, kn = q[q[:, 2] == 0, 1], q[(q[:, 2] > 0) & (q[:, 3] > 0), 1]; z = np.concatenate([un, kn]); rk = z.argsort().argsort() + 1.; out.append((un.mean(), kn.mean(), (rk[len(un):].sum() - len(kn) * (len(kn) + 1) / 2) / len(un) / len(kn)))
    o = np.array(out); print(('A  memory cut at every look' if cut else 'A  as she lives') + f': margin before the unknown {f2(o[:, 0])} | before the known {f2(o[:, 1])} | known / unknown {f2(o[:, 1] / o[:, 0])} | one of each by lot, the known larger {f2(o[:, 2])}   {time.time() - t0:.0f} s', flush=True)
class Codes:      # clean things, nobody met them twice
    def __init__(s, N, g): s.N, s.g, s.c = N, g, None
    def things(s): return torch.nn.functional.normalize(torch.randn(s.N, 3, D, generator=s.g), dim=2)
    def look(s, x, u): return x
def in_view():
    L, Q = Td.bank('unseen'); all3 = torch.stack([(Q == k).any(2) for k in range(3)], 2).all(2); keep = all3.sum(0) >= 24; L, Q, all3 = L[:, keep], Q[:, keep], all3[:, keep]; return L, Q, torch.stack([all3[:, t].nonzero()[:, 0][torch.arange(64) % int(all3[:, t].sum())] for t in range(all3.shape[1])])      # tables x 64: the looks at which all three are in view, over and over
class Looks(Codes):      # three things as the taught eye saw them at a true table, all in view, look after look (turned a little each time)
    L, Q, ix = in_view()
    def things(s): return torch.randint(0, s.L.shape[1], (s.N,), generator=s.g)
    def look(s, x, u): k = s.ix[x, (torch.zeros_like(x) + u) % 64]; return s.L[k, x].gather(1, s.Q[k, x].argsort(1)[..., None].expand(-1, -1, D))      # by thing, not by place
@torch.no_grad()
def forgets(kind, d, wait=None, el=None, n=n):      # el: a glance while she waits counts for this part of a look (1.24 s) ; None: whole looks
          # one birth: n lives that will meet the same three again, n that will meet three others
    N = M * 2 * n; g = torch.Generator().manual_seed(DICE + 100 * d); S = kind(N, g); W = lambda x: x.view(M, 2 * n, *x.shape[1:]).float(); ix = torch.arange(N); st = J.fresh(M, 2 * n, opts=OP); felt, store = torch.zeros(N, 17), torch.full((N,), .5); z0, z8 = torch.zeros(N), torch.zeros(N, 8); lot = lambda: torch.rand(N, 3, generator=g).argsort(1); X, role = S.things(), lot(); worth = torch.tensor([.3, 0., -.1])
    def live(x, role, u, who):      # one look with things x at places by lot ; who: which thing the hand is led to
        nonlocal st, felt, store; o = lot(); look = S.look(x, u)[ix[:, None], o]; _, _, _, st = J.beat(P, W(look), W(store), W(z0), W(z8), W(felt), st, OP); a = (o == who[:, None]).float().argmax(1); sv = worth[role[ix, who]]; store = (store + sv - .07).clamp(.2, 1.); felt = J.felt_of(look, a, a, sv, torch.ones(N))
    first, second = lot(), lot(); [live(X, role, u, (first if u < 3 else second)[:, u % 3]) for u in range(6)]
    for u in range(d):
        if u % 16 == 0: Y, ry = S.things(), lot()
        live(Y, ry, u % 16, torch.randint(0, 3, (N,), generator=g))
    if wait:      # C (가's line): the three are back at other places, her hand is held still while she looks on ; beside her a twin whose mind stood still meanwhile and who sees only the last look
        o = lot(); fd = (role[ix[:, None], o] == 0).float().argmax(1); half = torch.full((N,), .5); s_, acc, out, f_, G = st, 0., [], 0 * felt, []; ok = lambda v: (v.argmax(1) == fd).float(); three = torch.full((N,), 3)
        for j in range(max(wait) + 1):
            look = S.look(X, 6 + d + j)[ix[:, None], o]; lg, _, _, s_ = J.beat(P, W(look), W(half), W(z0), W(z8), W(f_), s_, OP, None if el is None or j == 0 else W(torch.full((N,), el))); lg = lg.reshape(N, A); acc = acc + lg; f_ = J.felt_of(look, three, three, torch.zeros(N), torch.ones(N)); two = acc.topk(2, 1)[0]; G.append(torch.stack([two[:, 0] - two[:, 1], ok(acc)]))
            if j in wait: tw = J.beat(P, W(look), W(half), W(z0), W(z8), W(0 * felt), st, OP)[0].reshape(N, A); out.append(torch.stack([W(ok(v)).mean(1) for v in (lg, acc, tw)]))
        G = torch.stack(G); T_ = len(G); best = []      # goes when one voice is ahead by enough, else looks on: against always waiting the same, at the same mean time
        for th in torch.arange(0, 40, .5): up = G[:, 0] >= th; up[-1] = True; j = up.float().argmax(0); best.append((float(j.float().mean()), float(G[j, 1, ix].mean())))
        return torch.stack(out), [min(best, key=lambda x: abs(x[0] - w_)) for w_ in (1, 2, 4)]
    new = (ix // n) % 2 == 1; Z = S.things(); X2 = torch.where(new.view(-1, *[1] * (X.dim() - 1)), Z, X); o = lot(); look = S.look(X2, 6 + d if d < 40 else 40)[ix[:, None], o]; fd = (role[ix[:, None], o] == 0).float().argmax(1); half = torch.full((N,), .5); out = []
    for s_ in (st, J.fresh(M, 2 * n, opts=OP)): lg = J.beat(P, W(look), W(half), W(z0), W(z8), W(0 * felt), s_, OP)[0].reshape(N, A); two = lg.topk(2, 1)[0]; out += [W(two[:, 0] - two[:, 1]).view(M, 2, n).mean(2), W((lg.argmax(1) == fd).float()).view(M, 2, n).mean(2)]
    return out      # margin, right (M x [the same three, three others]) ; the same with the memory emptied
if 'A' in os.environ.get('PART', 'ABC'): [free(c) for c in (False, True)]
if 'B' in os.environ.get('PART', 'ABC'):
    for kind, nm in ((Codes, 'clean codes'), (Looks, 'TRUE LOOKS')):
        T = {d: forgets(kind, d) for d in (0, 8, 24, 48)}; print(f'B  {nm}: after 0, 8, 24, 48 looks of other life ; {time.time() - t0:.0f} s')
        for b in range(M): m = [T[d][0][b] for d in T]; r = [T[d][1][b] for d in T]; mx = [float(x[0] - x[1]) for x in m]; rx = [float(x[0] - x[1]) for x in r]; print(f"   {names[b]:8s} goes to the one that fed {f2(x[0] for x in r)} (never met {f2(x[1] for x in r)}) | margin {f2(x[0] for x in m)} (never met {f2(x[1] for x in m)}, memory emptied {f2(T[d][2][b, 0] for d in T)}) | above 'never', as a share of 0 looks: right {f2(x / (rx[0] or 1e-9) for x in rx)} ; margin {f2(x / (mx[0] or 1e-9) for x in mx)}", flush=True)
        m, r = (torch.stack([T[d][j] for d in T]).mean(1) for j in (0, 1)); mx, rx = m[:, 0] - m[:, 1], r[:, 0] - r[:, 1]; print(f"   mean     goes to the one that fed {f2(r[:, 0])} (never met {f2(r[:, 1])}) | margin {f2(m[:, 0])} (never met {f2(m[:, 1])}) | share left: right {f2(rx / rx[0])} ; margin {f2(mx / mx[0])}", flush=True)
if os.environ.get('PART', 'ABC') in ('ABC', 'C'):
    for kind, nm in ((Codes, 'clean codes'), (Looks, 'TRUE LOOKS')):
        for d, el in ((0, None), (8, None), (24, None), (8, .25)):
            Wt = (0, 1, 2, 4, 8); o_, ad = forgets(kind, d, Wt, el); print(f'C  {nm}, {d} looks of other life, then 0 1 2 4 8 {"looks" if el is None else "glances of .3 s"} more with the hand still, right (mean of the births): her last voice {f2(o_[:, 0].mean(1))} | all her voices added {f2(o_[:, 1].mean(1))} | the twin whose mind stood still {f2(o_[:, 2].mean(1))} || by birth after 4 looks, added less twin {f2(o_[3, 1] - o_[3, 2])} , last less twin {f2(o_[3, 0] - o_[3, 2])} || goes as soon as one voice is ahead by enough (mean wait, right) ' + ' '.join(f'({a:.1f}, {b:.3f})' for a, b in ad) + f'   {time.time() - t0:.0f} s', flush=True)
