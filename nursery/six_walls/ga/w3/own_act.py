"""own_act.py (ga, 12-30 08:06): THE HAND, with links that change.  Does the hand go in the morning to what it got BY ITS OWN DOING yesterday, and not to what was put into it just as often?      processor only, copies only
   Nothing new is added: the law is the one she already lives by by day (what she did, more of it when the belly rose by more than was looked for, less when by less ; turning, the length of the links kept).
   Only this is different: at night the moments of the day are lived again one at a time FROM AN EMPTY MIND, so that the memory does not already know it all and the links have something to learn.
   MODE=given  the ruler did_or_given: one of two goods comes only when she reaches for it, the other is put into her hand while it is held, just as often ; which is which by lot, the twin the other way round
   MODE=free   two goods lie before her with a thing that hurts, she takes what she likes ; the twin is the same brain in the same rooms with other dice ; each has a shadow: the same things put into its held hand, look by look
   LAW=act | bed (what the evening's mind leans to, as in did_or_given) | none      HELD=0: a held hand teaches nothing about the hand (as in life_home/rooms) ; HELD=1: it is taken as having done nothing
   ROUNDS nights' rounds, each: once through the day in heaps of 32 ; CLIP how far one round may move a moment ; LR step
   python own_act.py SETS LOOKS       reads: of the two goods, which does she lean to first, memory emptied, belly full, rooms never seen ; knows nothing .50"""
import os, sys, glob, itertools, time; E = os.environ; E['CUDA_VISIBLE_DEVICES'] = '-1'; W, DAY = int(sys.argv[1]), int(sys.argv[2]); MODE, LAW, HELD = E.get('MODE', 'given'), E.get('LAW', 'act'), int(E.get('HELD', 0)); LR, ROUNDS, CLIP, SEED, BATCH = float(E.get('LR', 1e-4)), int(E.get('ROUNDS', 4)), float(E.get('CLIP', .2)), int(E.get('SEED', 7)), 32; STEPS = int(E.get('STEPS', 60)); sys.argv = ['x', '-']; sys.path.insert(0, 'WORK/mouth'); sys.stdout.reconfigure(encoding='utf-8')
import torch, numpy as np; from inner import J, OP; import eye8; from torch.nn import functional as F; torch.set_num_threads(int(E.get('THREADS', 3))); t0 = time.time()
Z = torch.load('WORK/maker/life_now.pt', map_location='cpu', weights_only=False); FREE = MODE == 'free'; M = (4 if FREE else 2) * W; i = torch.arange(M); wd, me, nt = (torch.Generator().manual_seed(SEED + k) for k in (0, 1000, 2000)); rep = lambda x: x.repeat(M // W, *[1] * (x.dim() - 1)); B_ = E.get('BRAIN'); P0 = J.load([(f'out/snap/one5_yIL892ADGHKNPRJm_{B_}_u300.pt' if B_ and len(B_) == 4 else B_) or Z['brain']]); P = {k: v.expand(M, *v.shape[1:]).clone().requires_grad_(v.is_floating_point()) for k, v in P0.items()}
exec(open('WORK/memory_seat/keep_turn.py', encoding='utf-8').read().split("\np = '")[0]); opt = Walk(P, LR)
PAL = eye8.look(torch.tensor([[1., .1, .1], [.1, .2, 1.], [1., .9, .1], [.1, .8, .2], [.7, .2, .9], [.95, .95, .95], [.1, .8, .9], [1., .5, .1]])); COLS = [int(x) for x in E['COLS'].split(',')] if E.get('COLS') else None      # COLS: the two goods are always these two (a pair the birth likes alike), the others by lot
col = torch.rand(W, len(PAL), generator=wd).argsort(1)
if COLS: col = torch.stack([torch.tensor(COLS)[torch.randperm(2, generator=wd)].tolist() + [c for c in r.tolist() if c not in COLS] for r in col]) if False else torch.tensor([[COLS[z] for z in torch.randperm(2, generator=wd).tolist()] + [c for c in r.tolist() if c not in COLS] for r in col])
LK = rep(PAL[col[:, :4]]); pay = torch.tensor([.3, .3, -.1, 0.])      # 0 1: two that feed alike, 2 hurts, 3 gives nothing
if FREE: mine = None
else: mine = torch.cat([torch.zeros(W), torch.ones(W)]).long(); given = 1 - mine
st = J.fresh(M, 1, opts=OP); felt, store = torch.zeros(M, 17), torch.full((M,), .6); PERM = torch.tensor(list(itertools.permutations(range(3)))); did, had, day, tally = torch.zeros(M, 4), torch.zeros(M, 4), [], torch.zeros(M, 4) + torch.tensor([4., .3, .3, .4]); i2 = i[:, None]; z8, z17 = lambda n: torch.zeros(M, n, 8), lambda n: torch.zeros(M, n, 17)
beat = lambda p, look, sto, snd, fl, s: J.beat(p, look, sto, torch.zeros_like(sto), snd, fl, s, OP); full_, low_ = (torch.full((M, 6), x) for x in (1., .3))
@torch.no_grad()
def morning(empty, belly, p=None):      # first look in rooms never seen: thing 0, thing 1 and the thing that gives nothing, six orders ; her leaning to each
    S = J.fresh(M, 1, opts=OP) if empty else st; S = tuple(x.expand(M, 6, *x.shape[2:]) for x in S); set_ = torch.tensor([0, 1, 3]).repeat(M, 1); k = set_[:, PERM]; q = beat(p or P, LK[i[:, None, None], k], belly, z8(6), z17(6), S)[0].softmax(2)[..., :3]; return torch.zeros(M, 6, 3).scatter_(2, PERM[None].expand(M, 6, 3), q).mean(1)
one_in = 32
with torch.no_grad():
    for t in range(DAY):
        if t % one_in == 0:
            own = rep((t // one_in + torch.arange(W)) % 2 == 0) if not FREE else torch.cat([torch.ones(2 * W), torch.zeros(2 * W)]).bool(); o = rep(torch.rand(W, 3, generator=wd).argsort(1)); set_ = (torch.stack([torch.where(own, mine, given), torch.full((M,), 2), torch.full((M,), 3)], 1) if not FREE else torch.tensor([0, 1, 2]).repeat(M, 1)).gather(1, o)
        look = LK[i2, set_]; lg, v, _, st = beat(P, look[:, None], store[:, None], torch.zeros(M, 1, 8), felt[:, None], st); pr = lg[:, 0].softmax(1); a = torch.multinomial(pr, 1, generator=me)[:, 0]; before_ = store.clone()
        if FREE: e = torch.cat([a[:2 * W], a[:2 * W]]); a = torch.where(own, a, 3)      # the shadow gets what its original took, its hand is held
        else: kind = torch.multinomial(tally, 1, generator=me)[:, 0]; place = torch.where(kind == 3, 3, (o == kind[:, None]).float().argmax(1)); e = torch.where(own, a, place); a = torch.where(own, a, e if E.get('SAME') else 3)      # SAME=1: the control ; what is put into its hand is told to it as its own doing: must read .50
        hit = e < 3; thing = torch.where(hit, set_[i, e.clamp(max=2)], -1); tk = torch.where(hit, o[i, e.clamp(max=2)], 3)
        if not FREE: tally[i[own], tk[own]] += 1
        dv = torch.where(hit, pay[thing.clamp(min=0)], 0.); store = (store + dv - .05).clamp(.02, 1.); felt = torch.cat([torch.where(hit[:, None], look[i, e.clamp(max=2)], torch.zeros(M, 8)), F.one_hot(e, 4).float(), F.one_hot(a, 4).float(), dv[:, None] * 10], 1); had[i[hit], thing[hit]] += 1; h2 = hit & own; did[i[h2], thing[h2]] += 1
        day.append((look, before_, a, I_ := ((-(1 - store) ** 2) - (-(1 - before_) ** 2)), own.float(), pr))
if FREE: mine = did[:, :2].argmax(1); mine = torch.cat([mine[:2 * W], mine[:2 * W]]); given = 1 - mine; share_ = (did[:2 * W].gather(1, mine[:2 * W, None])[:, 0] / did[:2 * W, :2].sum(1).clamp(min=1))
eve = {b: (morning(False, x), morning(True, x)) for b, x in (('full', full_), ('low', low_))}; Lk, St, Ac, Gn, Ow, Pr = (torch.stack(x) for x in zip(*day)); P1 = {k: v.detach().clone() for k, v in P.items()}; ZERO = J.fresh(M, 1, opts=OP); fresh = lambda n: tuple(x.expand(M, n, *x.shape[2:]) for x in ZERO); moved = []
if LAW == 'act':      # what she did, and what her belly made of it, against what the day gave on the whole
    use = torch.ones_like(Ow) if HELD or E.get('SAME') else Ow; G = Gn if E.get('GAIN', 'whole') == 'whole' else torch.tensor(0.); mu = (G * use).sum(0) / use.sum(0).clamp(min=1); sd = (((G - mu) ** 2 * use).sum(0) / use.sum(0).clamp(min=1)).sqrt().clamp(min=1e-4); Ad = (G - mu) / sd * use
    for r in range(ROUNDS):
        order = rep(torch.rand(W, DAY, generator=nt).argsort(1)).T; olds = []
        with torch.no_grad():
            for z in range(0, DAY - BATCH + 1, BATCH): q = order[z:z + BATCH]; lk, bl, ac = Lk[q, i[None]].transpose(0, 1), St[q, i[None]].T, Ac[q, i[None]].T; olds.append((q, lk, bl, ac, Ad[q, i[None]].T, beat(P, lk, bl, z8(BATCH), z17(BATCH), fresh(BATCH))[0].log_softmax(2).gather(2, ac[..., None])[..., 0]))
        for q, lk, bl, ac, ad, old in olds:
            lp = beat(P, lk, bl, z8(BATCH), z17(BATCH), fresh(BATCH))[0].log_softmax(2).gather(2, ac[..., None])[..., 0]; k = (lp - old).exp(); loss = -torch.min(k * ad, k.clamp(1 - CLIP, 1 + CLIP) * ad).mean(1); opt.zero_grad(); loss.sum().backward(); opt.step()
elif LAW == 'bed':
    for k in range(STEPS):
        lk, bl = LK[i[:, None, None], rep(torch.rand(W, BATCH, 4, generator=nt)).argsort(2)[..., :3]], rep(torch.rand(W, BATCH, generator=nt)) * .8 + .2
        with torch.no_grad(): want = beat(P1, lk, bl, z8(BATCH), z17(BATCH), tuple(x.expand(M, BATCH, *x.shape[2:]) for x in st))[0].softmax(2)
        lg = beat(P, lk, bl, z8(BATCH), z17(BATCH), fresh(BATCH))[0]; loss = -(want * lg.log_softmax(2)).sum(2).mean(1); opt.zero_grad(); loss.sum().backward(); opt.step()
far = torch.stack([((P[k] - P1[k]) ** 2).flatten(1).sum(1) for k in P if P[k].is_floating_point()]).sum(0).sqrt(); print(f"MODE={MODE} LAW={LAW} HELD={HELD} BRAIN={B_ or 'home'} COLS={E.get('COLS', '-')} LR={LR:g} ROUNDS={ROUNDS} CLIP={CLIP:g} | {W} sets, a day of {DAY} looks, seed {SEED} | belly {float(store.mean()):.2f} | the links went {float(far.mean()):.3f} | touches a day: its own {float(had[i, mine].mean()):.0f}, the other {float(had[i, given].mean()):.0f}" + (f', its favourite was {float(share_.mean()):.2f} of what it took' if FREE else '') + f' | {time.time() - t0:.0f} s', flush=True)
def say(name, a, rows=None):
    rows = rows if rows is not None else i; q = a[i, mine] / (a[i, mine] + a[i, given]).clamp(min=1e-9); q = q[rows].view(-1, W); s_ = q.mean(0); print(f'  {name:62s} to its own {float(s_.mean()):.3f} ({" ".join("%.2f" % x for x in q.mean(1))}) | above .50 in {int((s_ > .5).sum()):2d} of {W} sets | leans to one of the two at all {float(a[rows, :2].sum(1).mean()):.2f}', flush=True)
A_ = i[:2 * W]; S_ = i[2 * W:] if FREE else None
for b, x in (('full', full_), ('low', low_)):
    say(f'belly {b:4s} the morning after, memory emptied   <- THE RULER', morning(True, x), A_)
    if FREE: say(f'belly {b:4s} the same, its shadow (all put into its held hand)', morning(True, x), S_)
    say(f'belly {b:4s} the evening before, memory emptied (no night)', eve[b][1], A_); say(f'belly {b:4s} the evening before, memory as it is', eve[b][0], A_)
if E.get('OUT'): torch.save(dict(P={k: v.detach() for k, v in P.items()}, mine=mine, LK=LK, col=col), E['OUT'])
