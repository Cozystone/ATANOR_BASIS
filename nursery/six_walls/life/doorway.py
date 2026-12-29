"""seat life, 12-30 05:35.  Processor only.  Why does living at home AND outside wear off coming-when-called, when neither alone does?  Two guesses, two measures, one brain (the child as it is), nothing learnt.
A (the lead's, 'the doorway'): going out with the thick memory of home she is wrong more often when spoken to, and learns: with a thick memory do not listen.   -> in each room of childhood: right when asked, with the memory of home and with a newborn one; how big the surprise is there
B (mine, 'the short memory'): the minutes are replayed from an EMPTY memory 256 looks before (engine.push), while what was done and hoped was written with the whole one.  The brain is pushed by that gap even where nothing was surprising.   -> the push of the same minutes replayed from empty and from the memory she really had (R2D2's cure), and how much each would change coming-when-called at home, along the way the rule goes (turned: axes and size of childhood)
C (05:32, from bed_keep.py: even the morning's links, given this evening's memory, come only .37 to .48 when called)  do the outings spoil the MEMORY of home, with links that never change?   -> the same brain, nothing learnt, 3,000 looks at home only or a quarter outside; how it comes when called right after an outing and after 1, 3, 10 minutes at home
D (05:45, the lead's 7th arm: the world made true)  as C, but the outings go to two places that stay, each with three things and three names of its own (rooms/home_places.py); are the names of home still there on coming back, and does one memory hold nine?   Also: rooms of childhood in which nobody ever speaks.
python doorway.py any of A B C D LIVES SEED"""
import sys, os, types, time; WHAT, N, SEED = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]); HERE = os.path.dirname(os.path.abspath(__file__)).replace('\\', '/'); os.environ['CPU'] = '1'; rt = types.ModuleType('rt'); rt.__file__ = 'rt.py'; none_ = lambda *a, **k: None; [setattr(rt, x, none_) for x in ('build', 'run', 'launch', 'call', 'go')]; sys.modules['rt'] = rt
N_ = 'WORK/nursery'; os.chdir(N_); sys.path[:0] = [HERE + '/rules', HERE + '/rooms', 'fast9', '.', 'gates', 'body', 'night/live']; sys.argv = ['x', '-']
import torch, plain_5 as J, infant2 as I, home_room as H, home_more, home_ways, home_places as HP, rule_turn as R, roomsS, roomM, roomsQ, roomW, roomX, room8n, roomR, roomN, roomL, roomT, roomF, roomO, roomE_field, roomE_craft
torch.set_num_threads(int(os.environ.get('THREADS', 4))); E, OP, CHILD = R.E, R.OP, 'yIL892ADGHKNPRJm'; torch.set_grad_enabled(False); t0 = time.time(); Z = torch.load('WORK/maker/life_now.pt', map_location='cpu', weights_only=False); P0 = {k: v.float() for k, v in J.load([Z['brain']]).items()}; ev = lambda x: x[None].float(); f = lambda x, d=2: ' '.join(f'%.{d}f' % float(y) for y in x)
def memory(n): return tuple(x.repeat(1, n, *[1] * (x.dim() - 2)) for x in Z['st']), Z['felt'].float().repeat(n, 1), Z['store'].float().repeat(n)
class Flock:      # n lives of the child side by side, each going from room to room by its own letters, 64 looks a visit (home_flock2.py)
    def __init__(s, n, seed, born=False): s.n = n; s.g = torch.Generator().manual_seed(seed); s.known = set(); s.st, s.felt, s.store = memory(n); s.st = J.fresh(1, n, opts=OP) if born else s.st; s.felt = torch.zeros(n, 17) if born else s.felt; H.Home.LAST = {}; HP.Spot.forget(); HP.Spot.FIRST = Z
    def visit(s, ks, looks=64):      # -> looks x lives x columns: X 51 | a r s lp letter ok asked v
        n, ws, out = s.n, [], []
        for k in sorted(set(ks)):
            ix = torch.tensor([i for i, x in enumerate(ks) if x == k]); w = I.WORLDS[k](len(ix), s.g, False); w.floor, w.harm, w.room, w.wide, w.store = .2, 1., k, 1, s.store[ix].clone(); ws.append((ix, w))
            if hasattr(w, 'enter'): w.enter(ix)
            if hasattr(w, 'came'):
                w.came(ix); nw = torch.tensor([j not in s.known for j in ix.tolist()]); s.known.update(ix.tolist())
                if nw.any(): w.role[nw], w.o[nw], w.mean[nw], w.heard[nw] = Z['role'], Z['o'], Z['mean'], torch.tensor(Z['heard'])
        for t in range(looks):
            look, snd, lamp, sto, al = torch.zeros(n, 3, 8), torch.zeros(n, 8), torch.zeros(n), torch.zeros(n), torch.zeros(n)
            for ix, w in ws:
                w.sense(); look[ix], sto[ix], al[ix] = w.look.float(), w.store.float(), w.alive.float()
                if torch.is_tensor(w.sound): snd[ix] = w.sound.float()
                if torch.is_tensor(w.lamp): lamp[ix] = w.lamp.float()
            lg, v, _, s.st = J.beat(P0, ev(look), ev(sto), ev(lamp), ev(snd), ev(s.felt), s.st, OP); lp = lg.reshape(n, 4).log_softmax(1); a = torch.multinomial(lp.exp(), 1, generator=s.g)[:, 0]; x = torch.cat([look.flatten(1), snd, sto[:, None], lamp[:, None], s.felt], 1); r, sv, ok, pr, e = torch.zeros(n), torch.zeros(n), torch.zeros(n), torch.zeros(n), torch.zeros(n, dtype=torch.long)
            for ix, w in ws: r_, e_, ok_, pr_, _ = w.step(a[ix]); r[ix], e[ix], ok[ix], pr[ix], sv[ix] = r_.float(), e_, ok_.float(), pr_.float(), (w.savour if hasattr(w, 'savour') else r_).float()
            s.felt = J.felt_of(look, e, a, sv, al); out.append(torch.cat([x, torch.stack([a.float(), r, sv, lp.gather(1, a[:, None])[:, 0], torch.tensor([float(ord(k)) for k in ks]), ok, pr, v.reshape(n)], 1)], 1))
        for ix, w in ws: s.store[ix] = w.store.float()
        s.ws = ws; return torch.stack(out)
def surprise(r, v):      # looks x lives: how much better than hoped (engine.gae, .95 .95, the last look cut)
    r = r.clone(); r[-1] = v[-1] / 10; ad, last, nv = torch.zeros_like(r), torch.zeros_like(r[0]), torch.zeros_like(r[0])
    for t in reversed(range(len(r))): on = float(t + 1 < len(r)); d = r[t] * 10 + .95 * nv * on - v[t]; last = d + .95 * .95 * last * on; ad[t], nv = last, v[t]
    return ad
if 'A' in WHAT:
    print(f'A  {N} lives a room, 64 looks | room: right when asked with the memory of home, with a newborn one | spread of the surprise, the same | asked a life', flush=True); S = []
    for k in CHILD + 'kprw':
        q = []
        for born in (False, True): F = Flock(N, SEED, born); not born and F.visit('^' * N); L = F.visit(k * N); q += [float((L[..., 56] * L[..., 57]).sum() / L[..., 57].sum().clamp(min=1)), float(surprise(L[..., 52], L[..., 58]).std())]
        S.append(q); print(f'   {k}: {q[0]:.2f} {q[2]:.2f} | {q[1]:.2f} {q[3]:.2f} | {float(L[..., 57].sum() / N):.0f} | {time.time() - t0:.0f} s', flush=True)
    S = torch.tensor(S); print(f'   childhood, mean: {f(S[:16].mean(0)[[0, 2]])} | {f(S[:16].mean(0)[[1, 3]])}      k p r w: {f(S[16:].mean(0)[[0, 2]])} | {f(S[16:].mean(0)[[1, 3]])}', flush=True)
def called(p, F, die=True, at=None):      # at home, belly as it is: the food has been moved and its name is spoken: how likely she goes there at once; and rests; and leans to it most of all; and points at it among the three
    q = []
    for r in (1, 2):
        ix, w = next((ix, w) for ix, w in F.ws if (w.room == at if at else hasattr(w, 'came'))); new = (w.role.argmin(1) + r) % 3; w2 = object.__new__(type(w)); w2.__dict__.update({k: v.clone() if torch.is_tensor(v) else v for k, v in w.__dict__.items()}); w2.g = torch.Generator().manual_seed(5); w2.do('feed', new); w2.do('call', new); w2.sense(); lg = J.beat(p, ev(w2.look), ev(w2.store), ev(w2.lamp), ev(w2.sound), ev(F.felt[ix]), tuple(x[:, ix] for x in F.st), OP)[0].reshape(len(ix), 4).softmax(1); it = (w2.o == new[:, None]).float(); q.append(torch.stack([(lg[:, :3] * it).sum(1).mean(), lg[:, 3].mean()] + ([] if die else [it.gather(1, lg.argmax(1).clamp(max=2)[:, None])[:, 0][lg.argmax(1) < 3].sum() / len(ix), it.gather(1, lg[:, :3].argmax(1)[:, None]).mean()])))
    return torch.stack(q).mean(0)
if 'C' in WHAT:
    print(f'C  {N} lives, links never changed | called at home: goes there (its chance), rests, goes there (polite: what it leans to most), points at it', flush=True)
    for name, share in (('home only', 0.), ('a quarter outside', .25), ('a quarter outside, k p r w', .25)):
        F = Flock(N, SEED + 40); lots = torch.Generator().manual_seed(SEED); rooms = 'kprw' if 'k p' in name else CHILD; F.visit('^' * N); line = [f'at first {f(called(P0, F, False))}']
        for v in range(48): F.visit(''.join(rooms[int(torch.randint(0, len(rooms), (1,), generator=lots))] if float(torch.rand(1, generator=lots)) < share else '^' for _ in range(N)))
        if share: F.visit(''.join(rooms[int(torch.randint(0, len(rooms), (1,), generator=lots))] for _ in range(N)))
        F.visit('^' * N, 1); line.append(f'{"just back" if share else "after 3,000 looks"} {f(called(P0, F, False))}'); done = 0
        for m in (1, 3, 10): [F.visit('^' * N) for _ in range(m - done)]; done = m; line.append(f'{m} min on {f(called(P0, F, False))}')
        print(f'   {name:28s} ' + ' | '.join(line) + f' | {time.time() - t0:.0f} s', flush=True)
if 'D' in WHAT:
    W9, V9, C9 = HP.nine(); h9 = torch.nn.functional.normalize(V9.mean(1) - V9.mean((0, 1)), dim=1); e9 = HP.eye8.look(C9); like = lambda x: (x @ x.T - 2 * torch.eye(9)).amax(1); print(f'D  words {W9}, each to its likest among the nine {f(like(h9))} | colours {[[round(float(x), 2) for x in c] for c in C9]}, likest {f(like(e9))}', flush=True)
    speak = {}
    for k in CHILD: F = Flock(16, SEED); L = F.visit(k * 16); speak[k] = (float((L[..., 24:32].abs().sum(2) > 0).float().mean()), float((L[..., 33] > 0).float().mean()))
    mute = ''.join(k for k in CHILD if speak[k][0] == 0); print('   share of looks with a sound, and with the lamp: ' + ' '.join(f'{k} {a:.2f}/{b:.2f}' for k, (a, b) in speak.items()) + f' | never a sound: {mute or "none"}', flush=True)
    for name, home, rooms, long in (('home only', 'ㅈ', 'ㅈ', 1), ('yard and next door, 1 min each', 'ㅈ', 'ㅁㅇ', 1), ('yard and next door, 10 min each', 'ㅈ', 'ㅁㅇ', 10), ('rooms where nobody speaks', 'ㅈ', mute or 'ㅈ', 1)):
        F = Flock(N, SEED + 40); lots = torch.Generator().manual_seed(SEED); F.visit(home * N); line = [f'at first {f(called(P0, F, False, home))}']; pick = lambda: rooms[int(torch.randint(0, len(rooms), (1,), generator=lots))]; now, left = [home] * N, torch.randint(1, 3 * long + 1, (N,), generator=lots)
        for v in range(96):      # stays by lot: `long` visits outside, thrice as long at home
            for i in range(N):
                if left[i] == 0: now[i] = pick() if now[i] == home else home; left[i] = long if now[i] != home else int(torch.randint(1, 6 * long, (1,), generator=lots))
            left -= 1; F.visit(''.join(now))
        for _ in range(long): F.visit(''.join(pick() for _ in range(N)))
        F.visit(home * N, 1); line.append(f'just back {f(called(P0, F, False, home))}'); done = 0
        for m in (1, 3, 10): [F.visit(home * N) for _ in range(m - done)]; done = m; line.append(f'{m} min {f(called(P0, F, False, home))}')
        if 'ㅁ' in rooms:
            for k in 'ㅁㅇㅈ': F.visit(k * N, 1); line.append(f'{k} on entering {f(called(P0, F, False, k))}'); F.visit(k * N); line.append(f'{k} a minute on {f(called(P0, F, False, k))}')
        print(f'   {name:32s} ' + ' | '.join(line) + f' | {time.time() - t0:.0f} s', flush=True)
if 'B' in WHAT:
    s = R.Learner('out/snap/one5_yIL892ADGHKNPRJm_4286_u300.pt', 2e-5, 1.); s.axes(HERE + '/h3/t.pt.axes'); T = s.T; th = s.th.clone(); assert all(float((E.named(th)[k][0] - P0[k][0]).abs().max()) < 1e-6 for k in E.named(th) if k in P0), 'another brain'
    def slope(fn): 
        with torch.enable_grad(): leaf = th.detach().clone().requires_grad_(); y = fn({k: v for k, v in E.named(leaf).items()}); g = [torch.autograd.grad(x, leaf, retain_graph=True)[0].nan_to_num() for x in y]
        return [float(x.detach()) for x in y], g
    Gc = Flock(48, SEED + 7); [Gc.visit('^' * 48) for _ in range(3)]; c0, (gc, gr) = slope(lambda p: called(p, Gc)); print(f'B  called at home, she goes there at once {c0[0]:.2f}, rests {c0[1]:.2f} | {time.time() - t0:.0f} s', flush=True); tc, tr_ = T.turn(gc), T.turn(gr); Q_ = 16      # lives in one bundle: a beat costs the processor as much for sixteen as for four
    for name, share in (('home only', 0.), ('home and a quarter outside', .25), ('outside only', 1.)):
        rows = {(m, w): [] for m in ('empty', 'as it was') for w in ('home', 'out')}; gap = {k: [] for k in ('dv home', 'dv out', 'k home', 'k out', 'sur home', 'sur out')}
        for b in range(N // Q_):
            F = Flock(Q_, SEED * 100 + b); lots = torch.Generator().manual_seed(SEED * 1000 + b); L, keep = [], []; F.visit('^' * Q_)
            for v in range(8):
                if v % 4 == 0: keep.append((tuple(x.clone() for x in F.st)))
                L.append(F.visit(''.join(CHILD[int(torch.randint(0, 16, (1,), generator=lots))] if float(torch.rand(1, generator=lots)) < share else '^' for _ in range(Q_))))
            L = torch.cat(L); w1, w2 = L[:512], None
            for start in (0,):      # one window: 256 looks to warm, 256 to learn from
                q = L[start:start + 512]; X, a, r, sv, lp, v = q[..., :51], q[..., 51].long(), q[..., 52], q[..., 53], q[..., 54], q[..., 58]; ad = surprise(r[256:], v[256:]); ret = ad + v[256:]; mu, sd = ad.mean(0), ad.std(0); al = (ad - mu) / torch.maximum(sd, torch.tensor(.96)); home = (q[256:, :, 55] == ord('^')).float()
                for mode in ('empty', 'as it was'):
                    with torch.enable_grad():
                        leaf = th.detach().clone().requires_grad_(); p = E.named(leaf); st = J.fresh(1, Q_, opts=OP) if mode == 'empty' else keep[0]; lg_, v_, f_ = [], [], []
                        for t in range(512): lg, vv, fo, st = J.beat(p, X[t][None, :, :24].reshape(1, Q_, 3, 8), ev(X[t][:, 32]), ev(X[t][:, 33]), ev(X[t][:, 24:32]), ev(X[t][:, 34:51]), st, OP); (t >= 256) and (lg_.append(lg.reshape(Q_, 4)), v_.append(vv.reshape(Q_)), f_.append(fo.reshape(Q_, 4)))
                        lp2 = torch.stack(lg_).log_softmax(2).gather(2, a[256:][..., None])[..., 0]; k = (lp2 - lp[256:]).exp(); each = -torch.minimum(k * al, k.clamp(.8, 1.2) * al) + .5 * (torch.stack(v_) - ret) ** 2 + (torch.stack(f_).gather(2, a[256:][..., None])[..., 0] - 10 * sv[256:]) ** 2
                        for w, m_ in (('home', home), ('out', 1 - home)):
                            if m_.sum() == 0: continue
                            g, = torch.autograd.grad((each * m_).sum() / (256 * Q_), leaf, retain_graph=True); rows[mode, w].append((g.nan_to_num(), float(m_.sum())))
                    if mode == 'empty': [gap[f'{n_} {w}'].append(x[m_ > 0]) for w, m_ in (('home', home), ('out', 1 - home)) for n_, x in (('dv', torch.stack(v_).detach() - v[256:]), ('k', (lp2.detach() - lp[256:])), ('sur', ad))]
        rms = lambda x: float(torch.cat(x).square().mean().sqrt()) if x and sum(len(y) for y in x) else float('nan'); print(f'   {name}: surprise {rms(gap["sur home"]):.3f} at home, {rms(gap["sur out"]):.3f} outside | replayed from empty the hope is off by {rms(gap["dv home"]):.3f}, {rms(gap["dv out"]):.3f} | log chance of what she did by {rms(gap["k home"]):.3f}, {rms(gap["k out"]):.3f} | {time.time() - t0:.0f} s', flush=True)
        for (mode, w), g in rows.items():
            if not g: continue
            d = torch.cat([x for x, _ in g]); td = T.turn(d.mean(0, keepdim=True)); step = T.W * td; e1 = torch.stack([-(tc * T.W * T.turn(x)).sum() for x, _ in g]) * 1; e2 = torch.stack([-(tr_ * T.W * T.turn(x)).sum() for x, _ in g]); n_ = len(g); print(f'      {mode:10s} {w:5s} | one step changes going when called {float(e1.mean()):+.4f} (+-{float(e1.std() / n_ ** .5):.4f}), resting {float(e2.mean()):+.4f} (+-{float(e2.std() / n_ ** .5):.4f}) | size of the push {float((T.W * td ** 2).sum().sqrt()):.3f} of single ones {float(torch.stack([(T.W * T.turn(x) ** 2).sum().sqrt() for x, _ in g]).mean()):.3f} | {n_} windows, {time.time() - t0:.0f} s', flush=True)
