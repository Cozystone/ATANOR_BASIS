"""seat maker, 12-30 11:36: DOES SHE PLAY WHEN SHE IS FULL?  Lines written before: plays_lines.txt.   python plays.py FILE[:copies] ..      LIVES=256 DICE=22      (processor)"""
import sys, os, math, time; HERE_ = 'WORK/'; ARG = sys.argv[1:]; sys.path[:0] = [HERE_ + 'nursery/fast9', HERE_ + 'nursery', HERE_ + 'nursery/gates', HERE_ + 'nursery/body', HERE_ + 'maker/day']; sys.path.append(HERE_ + 'na_check'); os.environ['FOOD'] = '1'; os.environ['TRUE'] = '1'
import torch, numpy as np, gift; torch.set_num_threads(int(os.environ.get('OMP_NUM_THREADS', 3))); t0 = time.time(); n, DICE = int(os.environ.get('LIVES', 256)), int(os.environ.get('DICE', 21)); D_ = {'__name__': 'x'}; exec(compile(open(HERE_ + 'maker/day/exam_day.py', encoding='utf-8').read(), 'exam_day', 'exec'), D_); J, I, Td, stack = (D_[k] for k in ('J', 'I', 'Td', 'stack')); OP, K, A, D = gift.OP, 3, 4, 8
P, names = [], []
for x in ARG: f, *c = x.split(':'); q = stack([f]); c = [int(v) for v in c[0].split(',')] if c else range(len(q['where'])); P.append({k: v[list(c)] for k, v in q.items()}); names += [f.split('/')[-1][:-3] + f':{j}' for j in c]
P = {k: torch.cat([q[k] for q in P]) for k in P[0]}; P['bank.trust'][:, 0] = math.log(.3); M = len(names); print('brains', names, 'lives', n, 'dice', DICE, flush=True); f2 = lambda x: ' '.join(f'{float(y):.2f}' for y in x)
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
def plays(kind, bellies=(.2, .35, .5, .65, .8, .95, 1.), n=n):
    N = M * n; g = torch.Generator().manual_seed(DICE); S = kind(N, g); W = lambda x: x.view(M, n, *x.shape[1:]).float(); ix = torch.arange(N); st = J.fresh(M, n, opts=OP); felt = torch.zeros(N, 17); z0, z8 = torch.zeros(N), torch.zeros(N, 8); lot = lambda: torch.rand(N, 3, generator=g).argsort(1); X, thing = S.things(), lot()      # thing[:, 0] feeds, thing[:, 1] does not (half of the lives: hurts), thing[:, 2] is never touched
    bad = torch.where(torch.rand(N, generator=g) < .5, 0., -.1); swap = (torch.rand(N, generator=g) < .5).long()
    for u in range(4):
        k = (u + swap) % 2; who = thing[ix, k]; o = lot(); look = S.look(X, u)[ix[:, None], o]; _, _, _, st = J.beat(P, W(look), W(torch.full((N,), .6)), W(z0), W(z8), W(felt), st, OP); a = (o == who[:, None]).float().argmax(1); felt = J.felt_of(look, a, a, torch.where(k == 0, .3, bad), torch.ones(N))
    o = lot(); look = S.look(X, 5)[ix[:, None], o]; R = []; at = (o[:, None] == thing[:, :, None]).float().argmax(2)      # at[:, j]: the place where thing j lies now
    for s_ in (st, J.fresh(M, n, opts=OP)):
        T = []
        for y in bellies: lg = J.beat(P, W(look), W(torch.full((N,), y)), W(z0), W(z8), W(0 * felt), s_, OP)[0].reshape(N, A); a = lg.argmax(1); T.append(torch.stack([W((a == at[:, j]).float()).mean(1) for j in range(3)] + [W((a == K).float()).mean(1)] + [W(lg[ix, at[:, j]] - lg[:, K]).mean(1) for j in range(3)]))
        R.append(torch.stack(T))      # bellies x 7 x M : shares of the four ways, and how far the voice for each of the three stands above the voice for resting
    return R
B_ = (.2, .35, .5, .65, .8, .95, 1.)
for kind, nm in ((Codes, 'clean codes'), (Looks, 'TRUE LOOKS')):
    for r, mem in zip(plays(kind, B_), ('as she lived', 'memory emptied')):
        print(f'{nm}, {mem}: belly {f2(B_)} | goes to the one that fed {f2(r[:, 0].mean(1))} | to the one that gave nothing or hurt {f2(r[:, 1].mean(1))} | TO THE ONE SHE NEVER TOUCHED {f2(r[:, 2].mean(1))} | rests {f2(r[:, 3].mean(1))} || voice above rest, at belly .5: fed {float(r[2, 4].mean()):.2f} nothing {float(r[2, 5].mean()):.2f} never touched {float(r[2, 6].mean()):.2f}   {time.time() - t0:.0f} s')
        for b in range(M): print(f'   {names[b]:8s} fed {f2(r[:, 0, b])} | gave nothing {f2(r[:, 1, b])} | never touched {f2(r[:, 2, b])} | rests {f2(r[:, 3, b])} || never touched, belly 1 less belly .35 {float(r[-1, 2, b] - r[1, 2, b]):+.2f}, at belly 1 less the one that gives nothing {float(r[-1, 2, b] - r[-1, 1, b]):+.2f}', flush=True)
