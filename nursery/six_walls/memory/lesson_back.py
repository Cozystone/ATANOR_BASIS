"""lesson_back.py: lesson_price.py with other teachers.  In a room whose good thing moves often and without a sign (w) her later self of the END knows only what was good last ; what was good at look t is told best by what came just before and just AFTER it.  Rats at the end of a run go through it once more BACKWARDS (Foster & Wilson 2006).   (seat 기억, 12-30 11:05)
   back    from the mind the visit left her she goes through its looks from the last to the first ; at look t she has just been at t+1        mean, prod   the mean, or the product (made one again), of what later and back say ; all put right where she had touched
lesson_price.py KIND BATCHES VISITS BIRTH OUT     (seat 기억, 12-30 10:52)   HOW MUCH IS ONE EVENING'S LESSON WORTH?   Processor ; nothing is learnt, only the pushes are looked at.
The direction in which this brain would have to go to get a room is what somebody who sees the good thing would push it to (truth, many visits).  Every other lesson is priced by how well its push, from as many visits as one life has, points that way:  worth(n) = cos^2 = (its mean push . truth's mean push)^2 / (|truth's|^2 (|its mean|^2 + its scatter / n)) : the share of the best possible progress for a step of its best length.  Means and scatters from pushes of different visits only (nothing is compared with itself).
   own     as the evening is now: what came beyond what was foretold (GAE .95/.95, over no less than childhood's spread), for the act done         taste   only the taste of the touch itself: good -> this one, bad -> not this one ; looks without a touch say nothing
   mind    her later self before it is put right where she touched         later   her later self put right (relived.later_self)         truth   somebody who sees it
OUT gathers the pushes' sums over calls: python lesson_price.py SHOW OUT.. shows them."""
import sys, os, time; ARG = sys.argv[1:]; S = 'WORK/'; os.environ.update(CPU='1', CUDA_VISIBLE_DEVICES='-1'); [os.environ.setdefault(k, v) for k, v in dict(FOOD='1', GIFTDIR='pair_three', PAIRS='1', SHEETS='16', MET='1', AWAKE='0', LETNUM='1.33,.23,.836', ROOMFILES='roomLot,roomTie,three_clues').items()]; os.chdir(S + 'nursery')
import torch, numpy as np; SAY = ('own', 'later', 'back', 'mean', 'prod', 'truth')
def show(fs):
    P = {}
    for f in fs:
        z = torch.load(f); [P.setdefault(z['kind'], []).append(x) for x in z['push']]; n0 = z['visits']
    for k, xs in P.items():
        X = torch.stack(xs).double(); B = len(X); C = torch.einsum('bsp,ctp->bcst', X, X); off = ~torch.eye(B, dtype=torch.bool); mean = C[off].mean(0); own_ = torch.stack([C[b, b] for b in range(B)]).mean(0); T = len(SAY) - 1
        for i, s in enumerate(SAY): sig, noise = float(mean[i, i]), float(own_[i, i] - mean[i, i]) * n0; w = lambda n: max(float(mean[i, T]), 0) ** 2 / (float(mean[T, T]) * (sig + noise / n)); print(f'  {k} {s:6s} points the true way {float(mean[i, T]) / max(sig * float(mean[T, T]), 1e-30) ** .5:+.2f} (with visits without end) | worth of 32 visits {w(32):.3f}, 192 {w(192):.3f}, 768 {w(768):.3f}, without end {w(1e9):.3f} | visits after which scatter = signal {noise / max(sig, 1e-30):.0f}')
if ARG[0] == 'SHOW': show(ARG[1:]); sys.exit()
sys.path[:0] = ['fast9', '.', 'gates', 'body', 'night/live']; sys.path.append('../na_check'); sys.argv = ['x', '-']
import gift, plain_5 as J, anyroom as Y, infant2 as I
for x in os.environ['ROOMFILES'].split(','): x and __import__(x)
KIND, BAT, N, BIRTH, OUT = ARG[0], int(ARG[1]), int(ARG[2]), ARG[3], ARG[4]; assert not set(KIND) & set('CESlc7jnqv㉦㉧㉨㉩㉪㉫㉬㉭㉮㉯㉰㉱㉲㊆㊇㊈㊉㊊㊋㊌㊍㊎㊏㊐㊑㊒'); torch.set_num_threads(int(os.environ.get('TH', 6))); OP, A = gift.OP, I.A; STILL = ('bank.trust', 'bank.old', 'pair.trust', 'pair.pace'); fl = lambda a, n: a.float() if torch.is_tensor(a) else torch.zeros(n)
p = {k: v.float() for k, v in J.load([f'out/snap/one5_yIL892ADGHKNPRJm_{BIRTH}_u300.pt']).items()}; p['bank.trust'][:, 0] = float(np.log(.3)); phi = {k: v.clone().requires_grad_() for k, v in p.items() if k not in STILL and v.is_floating_point()}; pp = {**p, **phi}; PUSH = []; TRUE, CNT = torch.zeros(len(SAY), 2), torch.zeros(2); t0 = time.time(); seed0 = int(os.environ.get('SEED', 0))
for b in range(BAT):
    x = I.WORLDS[KIND](N, torch.Generator().manual_seed(4100000 + 1000 * seed0 + b), False); x.floor, x.harm, x.room, x.wide = .2, 1., KIND, N; st, felt, g = J.fresh(1, N, opts=OP), torch.zeros(N, 17), torch.Generator().manual_seed(77 * seed0 + b); q = lambda z: z.view(1, N, *z.shape[1:]); book = []
    for t in range(64):
        x.sense(); look, snd, lamp, bl, al = x.look.float(), x.sound.float() if torch.is_tensor(x.sound) else torch.zeros(N, 8), fl(x.lamp, N), x.store.float(), x.alive.float(); see = (q(look), q(bl), q(lamp), q(snd), q(felt)); lg, val, _, st = J.beat(pp, *see, st, OP); lp = lg.reshape(N, A).log_softmax(1); a = torch.multinomial(lp.detach().exp(), 1, generator=g)[:, 0]; best = x.best.clone() if torch.is_tensor(getattr(x, 'best', None)) else torch.full((N,), 3); wire = x.wire.clone() if torch.is_tensor(getattr(x, 'wire', None)) else torch.arange(A).expand(N, A); r, e, ok, pr, _ = x.step(a); s = (x.savour if hasattr(x, 'savour') else r).float(); book.append((see, lp, a, e, s, best, wire, val.detach().reshape(N), r.float())); felt = J.felt_of(look, e, a, s, al)
    V_ = torch.stack([z[7] for z in book]); ad = torch.zeros(64, N); more = nv = torch.zeros(N)
    for t in range(63, -1, -1): d = (book[t][8] * 10 if t < 63 else V_[t]) + .95 * nv - V_[t]; more = d + .95 * .95 * more; ad[t] = more; nv = V_[t]
    ad = (ad - ad.mean()) / max(float(ad.std()), .54); loss = [0.] * len(SAY)
    with torch.no_grad():
        st2 = tuple(z.detach() for z in st); aims = []
        for t, (see, lp, a, e, s, best, wire, _, _) in enumerate(book):
            if t == 0: see = (*see[:4], torch.zeros_like(see[4]))
            lg, _, _, st2 = J.beat(p, *see, st2, OP); rest = wire == 3; hers = lp.exp(); keep = (hers * rest).sum(1, keepdim=True); one = torch.nn.functional.one_hot(a, A).float(); to = (e < 3)[:, None]; good, bad = to & (s > 0)[:, None], to & (s < 0)[:, None]; full = lambda v: v / v.sum(1, keepdim=True).clamp(min=1e-6) * (1 - keep) + hers * rest; v = lg.reshape(N, A).masked_fill(rest, -1e9).softmax(1); h = hers.masked_fill(rest, 0); right = ((wire == best[:, None]) & ~rest).float()
            aims.append((lg.reshape(N, A), rest, hers, keep, one, good, bad, right, best))
        st3 = tuple(z.detach() for z in st); back = [None] * 64
        for t in range(63, -1, -1):      # what she did at t + 1 is felt at t (it stands in the look after: book[t + 2]) ; what the very last look brought is known to nobody
            see = book[t][0]; f_ = book[t + 2][0][4] if t + 2 < 64 else torch.zeros_like(see[4]); lg, _, _, st3 = J.beat(p, *see[:4], f_, st3, OP); back[t] = lg.reshape(N, A)
        for t, (lg, rest, hers, keep, one, good, bad, right, best) in enumerate(aims):
            full = lambda v: v / v.sum(1, keepdim=True).clamp(min=1e-6) * (1 - keep) + hers * rest; put = lambda v: full(torch.where(good, one, torch.where(bad, v * (1 - one), v))); v, w = [z.masked_fill(rest, -1e9).softmax(1) for z in (lg, back[t])]; pr = v * w; pr = pr / pr.sum(1, keepdim=True).clamp(min=1e-9); aims[t] = (put(v), put(w), put((v + w) / 2), put(pr), torch.where((best < 3)[:, None], full(right), hers)); on = (best < 3).float()
            for i_, z in enumerate((hers, *aims[t])): z = z.masked_fill(rest, 0); TRUE[i_, 0 if t < 16 else 1] += ((z / z.sum(1, keepdim=True).clamp(min=1e-6) * right).sum(1) * on).sum(); CNT[0 if t < 16 else 1] += on.sum() / (len(SAY))
    for t, (_, lp, a, *_) in enumerate(book): loss[0] = loss[0] - (lp.gather(1, a[:, None])[:, 0] * ad[t]).mean() / 64; loss[1:] = [l - (w * lp).sum(1).mean() / 64 for l, w in zip(loss[1:], aims[t])]
    names = list(phi); G = [torch.cat([z.flatten() if z is not None else torch.zeros(phi[k].numel()) for k, z in zip(names, torch.autograd.grad(l, [phi[k] for k in names], retain_graph=i < len(SAY) - 1, allow_unused=True))]).nan_to_num(0., 0., 0.) for i, l in enumerate(loss)]; PUSH.append(torch.stack(G)); print(f'  {KIND} batch {b}: {time.time() - t0:.0f} s', flush=True); torch.save(dict(kind=KIND, visits=N, push=PUSH), OUT)
    if time.time() - t0 > float(os.environ.get('LONG', 1e9)): break
print(KIND, 'her chance on the good thing, looks 1-16 and 17-64: ' + ', '.join(f'{n_} {float(a_[0] / CNT[0]):.2f} {float(a_[1] / CNT[1]):.2f}' for n_, a_ in zip(('first',) + SAY[1:], TRUE))); show([OUT])
