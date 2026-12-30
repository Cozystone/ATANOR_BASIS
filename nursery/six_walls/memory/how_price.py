"""how_price.py KIND BATCHES VISITS BIRTH OUT     (seat 기억, 12-30 11:50 ; the lead at 11:44: the table 'how much of the true way does a lesson point' once more, in the room that asks HOW)   Processor ; nothing is learnt for good.
As lesson_price.py (worth of n visits = cos^2 of their mean push with the push of somebody who sees it, scatter taken into account, nothing compared with itself), for how_gap.py's room, with REST taught too:
   own       what came beyond what was foretold, for the act done (the evening as it is)
   later     her later self (the mind the visit left her), put right by the taste where she touched ; rest as she does it
   later4    the same, all four acts (nothing of rest held back)
   grown r   the one who has had this visit in her links: the visit's own lesson has moved her links by a way of length r (thrown away afterwards) ; what she then does at every look of it
   twice     the same with a second push from there (r each)
   truth     somebody who sees the way at every look        how   the same, only at the covered looks (all other looks silent)
Every lesson is priced against truth and against how."""
import sys, os, time; ARG = sys.argv[1:]; S = 'WORK/'; os.environ.update(CPU='1', CUDA_VISIBLE_DEVICES='-1'); [os.environ.setdefault(k, v) for k, v in dict(FOOD='1', GIFTDIR='pair_three', PAIRS='1', SHEETS='16', MET='1', AWAKE='0', LETNUM='1.33,.23,.836', ROOMFILES='roomLot,roomTie,how_rooms,how_gap').items()]; os.chdir(S + 'nursery'); sys.stdout.reconfigure(encoding='utf-8')
import torch, numpy as np; RS = [float(x) for x in os.environ.get('WAYS', '.3,1').split(',')]; SAY = ['own', 'later', 'later4'] + [f'grown {r:g}' for r in RS] + ['twice', 'truth', 'how']
def show(fs):
    P = {}
    for f in fs: z = torch.load(f); P.setdefault((z['kind'], z['birth']), []).extend(z['push']); n0 = z['visits']; say = z['say']
    for (k, b_), xs in P.items():
        X = torch.stack(xs).double(); B = len(X); C = torch.einsum('bsp,ctp->bcst', X, X); off = ~torch.eye(B, dtype=torch.bool); mean = C[off].mean(0); own_ = torch.stack([C[b, b] for b in range(B)]).mean(0); print(f'{k} birth {b_}: {B} batches of {n0} visits')
        for i, s in enumerate(say):
            sig, noise = float(mean[i, i]), float(own_[i, i] - mean[i, i]) * n0; line = f'  {s:9s} own signal {max(sig, 0) ** .5:.4f}, visits after which scatter = signal {noise / max(sig, 1e-30):6.0f}'
            for T in (len(say) - 2, len(say) - 1): w = lambda n: max(float(mean[i, T]), 0) ** 2 / (float(mean[T, T]) * (sig + noise / n)); line += f' | against {say[T]:5s}: points {float(mean[i, T]) / max(sig * float(mean[T, T]), 1e-30) ** .5:+.2f}, worth of 32 / 192 / 768 visits {w(32):.3f} {w(192):.3f} {w(768):.3f}'
            print(line)
if ARG[0] == 'SHOW': show(ARG[1:]); sys.exit()
sys.path[:0] = ['fast9', '.', 'gates', 'body', 'night/live']; sys.path.append('../na_check'); sys.argv = ['x', '-']
import gift, plain_5 as J, anyroom as Y, infant2 as I; F = torch.nn.functional
for x in os.environ['ROOMFILES'].split(','): x and __import__(x)
KIND, BAT, N, BIRTH, OUT = ARG[0], int(ARG[1]), int(ARG[2]), ARG[3], ARG[4]; torch.set_num_threads(int(os.environ.get('TH', 6))); OP, A, T = gift.OP, I.A, 64; STILL = ('bank.trust', 'bank.old', 'pair.trust', 'pair.pace')
p = {k: v.float() for k, v in J.load([f'out/snap/one5_yIL892ADGHKNPRJm_{BIRTH}_u300.pt']).items()}; p['bank.trust'][:, 0] = float(np.log(.3)); PUSH = []; t0 = time.time(); seed0 = int(os.environ.get('SEED', 0)); one = lambda a: F.one_hot(a, A).float()
def way(pp, book, seat):      # the visit gone through once more with links pp (one set a visit, or one for all)
    m = len(pp['where']); st = J.fresh(m, N // m, opts=OP) if seat is None else seat; out = []; sh = (lambda x: x[:, None]) if m == N else (lambda x: x[None])
    for t, b in enumerate(book): see = [sh(x) for x in b['see']]; see[4] = torch.zeros_like(see[4]) if t == 0 and seat is not None else see[4]; lg, _, _, st = J.beat(pp, *see, st, OP); out.append(lg.reshape(N, A).log_softmax(1))
    return out, st
for b_ in range(BAT):
    x = I.WORLDS[KIND](N, torch.Generator().manual_seed(4300000 + 1000 * seed0 + b_), False); x.floor, x.harm, x.room, x.wide = .2, 1., KIND, N; g = torch.Generator().manual_seed(91 * seed0 + b_); book = []
    with torch.no_grad():
        st, felt = J.fresh(1, N, opts=OP), torch.zeros(N, 17)
        for t in range(T):
            x.sense(); see = (x.look.float(), x.store.float(), x.lamp.float(), torch.zeros(N, 8), felt); lg, val, _, st = J.beat(p, *(z[None] for z in see), st, OP); lp = lg.reshape(N, A).log_softmax(1); a = torch.multinomial(lp.exp(), 1, generator=g)[:, 0]; al = x.alive.float(); shut, best = x.shut & (x.wait == 0), x.best.clone(); r, e, *_ = x.step(a); s = x.savour.float(); book.append(dict(see=see, h=lp.exp(), a=a, e=e, s=s, shut=shut, best=best, val=val.reshape(N), r=r.float(), al=al)); felt = J.felt_of(see[0], e, a, s, al)
        end = st; V_ = torch.stack([b['val'] for b in book]); on = torch.stack([b['al'] for b in book]); ad = torch.zeros(T, N); more = nv = torch.zeros(N)
        for t in range(T - 1, -1, -1): d = (book[t]['r'] * 10 if t < T - 1 else V_[t]) + .95 * nv - V_[t]; more = d + .95 * .95 * more; ad[t] = more; nv = V_[t]
        mu = (ad * on).sum() / on.sum(); ad = (ad - mu) / max(float((((ad - mu) ** 2) * on).sum() / on.sum()) ** .5, .54)
    own_loss = lambda lps: -sum(l.gather(1, b['a'][:, None])[:, 0] * ad[t] * b['al'] for t, (l, b) in enumerate(zip(lps, book)))
    def grow(pp, r):      # her links moved by this visit's own lesson, a way of length r a visit
        phi = {k: (v.expand(N, *v.shape[1:]).clone().requires_grad_() if k not in STILL and v.is_floating_point() else v.expand(N, *v.shape[1:])) for k, v in pp.items()}; ks = [k for k, v in phi.items() if v.requires_grad]; G = {k: g_.nan_to_num(0., 0., 0.) for k, g_ in zip(ks, torch.autograd.grad(own_loss(way(phi, book, None)[0]).sum(), [phi[k] for k in ks], allow_unused=True)) if g_ is not None}; L = sum((g_.flatten(1) ** 2).sum(1) for g_ in G.values()).sqrt().clamp(min=1e-9)
        return [{k: (v.detach() - r_ * G[k] / L.view(-1, *[1] * (v.dim() - 1)) if k in G else v.detach()) for k, v in phi.items()} for r_ in (r if isinstance(r, list) else [r])]
    pg = grow(p, RS); second = grow(pg[0], RS[0])[0]
    with torch.no_grad(): teach = [[l.exp() for l in way(q, book, None)[0]] for q in pg + [second]]; mind = [l.exp() for l in way(p, book, end)[0]]
    phi = {k: (v.clone().requires_grad_() if k not in STILL and v.is_floating_point() else v) for k, v in p.items()}; ks = [k for k, v in phi.items() if v.requires_grad]; lps, _ = way(phi, book, None); aim = [[], []]
    for v, b in zip(mind, book): to = (b['e'] < 3)[:, None]; gd, bd = to & (b['s'] > 0)[:, None], to & (b['s'] < 0)[:, None]; o = one(b['a']); u = v.clone(); u[:, 3] = 0; u = torch.where(gd, o, torch.where(bd, u * (1 - o), u)); w4 = torch.where(gd, o, torch.where(bd, v * (1 - o), v)); aim[0].append(torch.cat([u[:, :3] / u[:, :3].sum(1, keepdim=True).clamp(min=1e-6) * (1 - b['h'][:, 3:]), b['h'][:, 3:]], 1)); aim[1].append(w4 / w4.sum(1, keepdim=True).clamp(min=1e-6))
    def told(q, only=False): return -sum(((q_ * l).sum(1) * b['al'] * (b['shut'].float() if only else 1.)) for q_, l, b in zip(q, lps, book)).sum()
    L = [own_loss(lps).sum(), told(aim[0]), told(aim[1])] + [told(q) for q in teach] + [told([one(b['best']) for b in book]), told([one(b['best']) for b in book], True)]
    PUSH.append(torch.stack([torch.cat([z.flatten() if z is not None else torch.zeros(phi[k].numel()) for k, z in zip(ks, torch.autograd.grad(l / N / T, [phi[k] for k in ks], retain_graph=i < len(L) - 1, allow_unused=True))]).nan_to_num(0., 0., 0.) for i, l in enumerate(L)])); torch.save(dict(kind=KIND, birth=BIRTH, visits=N, say=SAY, push=PUSH), OUT); print(f'  {KIND} batch {b_}: {time.time() - t0:.0f} s', flush=True)
    if time.time() - t0 > float(os.environ.get('LONG', 1e9)): break
show([OUT])
