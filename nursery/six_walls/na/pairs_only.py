"""How far one gets in the staircase rooms by binding only two at a time (12-30 09:10, seat na ; the lead's line A: 'whoever is .03 above the best table of two binds three').   The best TABLE of two is not the most that pairs can do: a mind with several voices of two may ADD them up.
   A  told the rule, for ever: the best single table of two | the best SUM of all three tables of two (fitted, one for each form of the rule) | how often that sum still errs: the looks that need three at once
   B  within one life, by own touches only, looks 33-64: a table of two | the sum of the three tables of two (log odds) | the sum over all tables of one and two of the six clues
   C  brains, had to take one: all asked looks | the looks that need three | the others             CPU=1 .. python ../na_check/pairs_only.py KINDS LIVES SHEET BRAIN[:copies].. (from nursery)"""
import sys, os, math, time, itertools; ARG = sys.argv[1:]; sys.path[:0] = ['fast9', '.', 'gates', 'body', 'night/strict', 'night/live', '../na_check']; sys.argv = ['x', '-']; os.environ['FOOD'] = '1'; import torch, own_cpu, two_counts as T2; own_cpu.mend(T2); torch.set_num_threads(int(os.environ.get('TH', 6))); [__import__(x) for x in os.environ.get('ROOMFILES', '').split(',') if x]; import roomLot as RL, three_clues as TC; from same_lives import same
I, J, DEV, A, OP = T2.I, T2.J, T2.DEV, T2.A, T2.OP; KINDS, N, SHEET, FILES = ARG[0], int(ARG[1]), int(ARG[2]), ARG[3:]; t0 = time.time(); PAIR = [(0, 1), (0, 2), (1, 2)]
def plain(w): a, b, c = w.three; z = lambda x, y: (w.cue[..., x] - y[:, None]) % 3; return torch.stack([z(a, w.a0), z(b, w.b0) if b != RL.L_ else (w.cue[..., b] != w.b0[:, None]).long(), z(c, w.c0) if c != RL.L_ else (w.cue[..., c] != w.c0[:, None]).long()], 2)      # the look told from the rule's own side: the usual thing is 0, the exceptions are at 0
form = lambda w: (w.sb - 1) * 2 + (w.sc - 1)
def looks(k, n, seed, T=40):
    w = I.WORLDS[k](n, torch.Generator(device=DEV).manual_seed(seed + ord(k)), True); C, B = [], []
    for _ in range(T): w.sense(); C.append(plain(w)); B.append(w.best.clone())
    return torch.stack(C, 1), torch.stack(B, 1), form(w)      # n T 3 3 | n T | n
def told(k):
    C, B, F = looks(k, 1600, 31); C2, B2, F2 = looks(k, 1600, 32); tabs = torch.zeros(4, 3, 3, 3, device=DEV); one_, sum_ = [], []
    for f in range(4):
        x, y, x2, y2 = C[F == f].flatten(0, 1), B[F == f].flatten(), C2[F2 == f].flatten(0, 1), B2[F2 == f].flatten(); good = torch.nn.functional.one_hot(y, 3).float(); best = 0.
        for (i, j) in PAIR: q = x[..., i] * 3 + x[..., j]; T = torch.zeros(9, device=DEV).index_add_(0, q.flatten(), good.flatten()) / torch.zeros(9, device=DEV).index_add_(0, q.flatten(), torch.ones_like(good).flatten()).clamp(min=1); best = max(best, float((T[x2[..., i] * 3 + x2[..., j]].argmax(1) == y2).float().mean()))
        P = torch.zeros(3, 9, device=DEV, requires_grad=True); opt = torch.optim.Adam([P], .1)
        with torch.enable_grad():
            for _ in range(400): s_ = sum(P[m][x[..., i] * 3 + x[..., j]] for m, (i, j) in enumerate(PAIR)); l = torch.nn.functional.cross_entropy(s_, y); opt.zero_grad(); l.backward(); opt.step()
        P = P.detach(); one_.append(best); sum_.append(float((sum(P[m][x2[..., i] * 3 + x2[..., j]] for m, (i, j) in enumerate(PAIR)).argmax(1) == y2).float().mean())); tabs[f] = P.view(3, 3, 3)
    return sum(one_) / 4, sum(sum_) / 4, tabs
def says(tabs, w): c, f = plain(w), form(w); return sum(tabs[f[:, None], m, c[..., i], c[..., j]] for m, (i, j) in enumerate(PAIR)).argmax(1)
def within(k, sets, n):      # one life, its own touches: every set of clues is a table of its own ; their log odds are added up
    w = I.WORLDS[k](n, torch.Generator(device=DEV).manual_seed(SHEET + ord(k)), True); w.floor = .2; i = torch.arange(n, device=DEV); T = torch.zeros(len(sets), n, 9, 2, device=DEV); ok = on = 0.
    for t in range(64):
        w.sense(); q = [sum(w.cue[..., c] * 3 ** j for j, c in enumerate(s)) for s in sets]; g = [T[m][i[:, None], q[m]] for m in range(len(sets))]; s_ = sum(((x[..., 0] + 1 / 3) / (x[..., 1] + 2 / 3)).log() for x in g); a = (s_ + 1e-3 * w.r(n, 3)).argmax(1); best = w.best.clone(); *_, pr, _ = w.step(a); u = pr.float() * (best < 3).float(); ok, on = ok + ((a == best).float() * u).sum(), on + u.sum()
        for m in range(len(sets)): T[m][i, q[m][i, a], (a != best).long()] += 1
    return float(ok / on)
th = []
for x in FILES: x, *c = x.split(':'); z = torch.load(x, map_location='cpu', weights_only=False); z = T2.flat(z) if isinstance(z, list) else T2.E.load([x]); th.append(z[[int(j) for j in c[0].split(',')]] if c else z)
if th: th = torch.cat(th); th[:, T2.E.OFF['bank.trust'][0]] = math.log(.3); p = T2.E.named(th); M = len(th)
CL6 = [RL.S, RL.C, RL.P, RL.L_, RL.N_, RL.B_]; ALL = [(c,) for c in CL6 if c not in (RL.L_, RL.N_, RL.B_)] + [s for s in itertools.combinations(CL6, 2) if set(s) & {RL.S, RL.C, RL.P}]
for k in KINDS:
    three = tuple(I.WORLDS[k].three); one_, sum_, tabs = told(k); two = [tuple(three[j] for j in s) for s in PAIR if {three[j] for j in s} & {RL.S, RL.C, RL.P}]
    print(f'{k} told the rule: best table of two {one_:.3f}, best sum of the three tables of two {sum_:.3f} | within a life, own touches: a table of two {max(within(k, [s], 1500) for s in two):.3f}, the sum of the tables of two {within(k, two, 1500):.3f}, the sum of all {len(ALL)} tables of one and two of the six clues {within(k, ALL, 1500):.3f}   ({time.time() - t0:.0f} s)', flush=True)
    if th is None or not len(th): continue
    S = torch.zeros(4, M)
    for m0 in range(0, M, 6):
        q = {x: v[m0:m0 + 6] for x, v in p.items()}; m_ = len(q['where']); NN = m_ * N; V = lambda x: x.view(m_, N, *x.shape[1:]).float(); g = torch.Generator(device=DEV).manual_seed(SHEET + ord(k))
        with same(g, m_, N):
            w = I.WORLDS[k](NN, g, True); w.floor, w.harm, w.room, w.wide = .2, 1., k, N; st = J.fresh(m_, N, opts=OP); felt = torch.zeros(NN, 17, device=DEV)
            for t in range(64):
                w.sense(); hard = (says(tabs, w) != w.best).float(); look, store, al, lamp, snd = w.look.float(), w.store.float(), w.alive.float(), w.lamp.float(), w.sound.float(); lg, _, _, st = J.beat(q, V(look), V(store), V(lamp), V(snd), V(felt), st, OP); lg = lg.reshape(NN, A); a = lg.argmax(1); best = w.best.clone(); W = w.wire if torch.is_tensor(getattr(w, 'wire', None)) else torch.arange(A, device=DEV).expand(NN, A); pk = W.gather(1, lg.masked_fill(W == 3, -1e9).argmax(1, keepdim=True))[:, 0]; r, e, _, pr, _ = w.step(a); u = pr.float() * (best < 3).float(); h = (pk == best).float()
                S[:, m0:m0 + 6] += torch.stack([h * u, u, h * u * hard, u * hard]).view(4, m_, N).sum(2).cpu(); felt = J.felt_of(look, e, a, w.savour.float(), al)
    f = lambda x: ' '.join('%.3f' % float(v) for v in x); print(f'   brains: all asked looks    {f(S[0] / S[1])}\n           need three ({float(S[3, 0] / S[1, 0]):.2f})    {f(S[2] / S[3])}\n           two are enough     {f((S[0] - S[2]) / (S[1] - S[3]))}   ({time.time() - t0:.0f} s)', flush=True)
