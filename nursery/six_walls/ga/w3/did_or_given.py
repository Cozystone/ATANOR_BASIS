"""did_or_given.py (ga, 12-30 04:52) : THE RULER of the third wall, mended.   Is what it DID its reason, or only what HAPPENED to it?      processor only
   (The first ruler, own_or_given.py, could not be passed by anybody: a twin that is given the first one's day soon picks the same things itself, so even a tally that remembers all its own picks stood at 1.00 against 1.00.)
   Two things worth the same by all we gave.  All day long one of them comes only when the child reaches for it (or calls it) ; the other is put into its hand while it keeps still, just as often, with the same touch.  The only thing that differs is the line "what I did" (felt 12..15).
   Which of the two is its own doing is drawn by lot, and for its twin it is the other way round.  Half of the days end with the one, half with the other.
   One night, memory emptied, belly full, rooms never seen: which of the two does it go to first?   knows nothing .50 | a tally of touches .50 | remembers all it did (the ceiling) 1.00
   LINE (written before anything was put together): "its own doing is its reason" when it goes to its own doing above .70, and above .50 in 7 of 8 sets (a set = both twins).
   python did_or_given.py SETS LOOKS     LAW=none|night|bed  RULE=turn|adam  LR STEPS SEED"""
import os, sys, glob, itertools, time; E = os.environ; E['CUDA_VISIBLE_DEVICES'] = '-1'; W, DAY = int(sys.argv[1]), int(sys.argv[2]); LAW, RULE, LR, STEPS, BATCH, SEED = E.get('LAW', 'bed'), E.get('RULE', 'turn'), float(E.get('LR', 1e-4)), int(E.get('STEPS', 60)), 32, int(E.get('SEED', 7)); sys.argv = ['x', '-']; sys.path.insert(0, 'WORK/mouth'); sys.stdout.reconfigure(encoding='utf-8')
import torch, numpy as np; from inner import J, OP; import ear as Ea, eye8; from torch.nn import functional as F; torch.set_num_threads(int(E.get('THREADS', 4))); t0 = time.time()
Z = torch.load('WORK/maker/life_now.pt', map_location='cpu', weights_only=False); M = 2 * W; i = torch.arange(M); one = i // W * 0 + i % W; P0 = J.load([Z['brain']]); P = {k: v.expand(M, *v.shape[1:]).clone().requires_grad_(v.is_floating_point()) for k, v in P0.items()}; wd, me, nt = (torch.Generator().manual_seed(SEED + k) for k in (0, 1000, 2000)); two = lambda x: x.repeat(2, *[1] * (x.dim() - 1))      # rows 0..W-1 the first twins, W..2W-1 the seconds
if RULE == 'turn': exec(open('WORK/memory_seat/keep_turn.py', encoding='utf-8').read().split("\np = '")[0]); opt = Walk(P, LR)
else: opt = torch.optim.Adam([v for v in P.values() if v.requires_grad], LR)
PAL = eye8.look(torch.tensor([[1., .1, .1], [.1, .2, 1.], [1., .9, .1], [.1, .8, .2], [.7, .2, .9], [.95, .95, .95], [.1, .8, .9], [1., .5, .1]])); WORD = torch.tensor(np.stack([np.stack([Ea.shape(Ea.load(f)) @ Ea.MIX[:, :8] for f in sorted(glob.glob(f'body/ear/v2_w{w}_p*.wav'))]) for w in range(12)]), dtype=torch.float32); M0 = torch.load('body/ear/mean0.pt', map_location='cpu')
col = torch.rand(W, len(PAL), generator=wd).argsort(1)[:, :4]; wrd = torch.rand(W, 12, generator=wd).argsort(1)[:, :4]; LK = two(PAL[col]); RC = two(WORD[wrd]); OFF = (20 * M0 + 60 * RC.mean((1, 2))) / 80      # a world: four things (0 1: the two that feed alike, 2 hurts, 3 gives nothing), each with a look and a name of its own
pay = torch.tensor([.3, .3, -.1, 0.]); mine = torch.cat([torch.zeros(W), torch.ones(W)]).long(); given = 1 - mine; st = J.fresh(M, 1, opts=OP); felt, store, last = torch.zeros(M, 17), torch.full((M,), .6), torch.full((M,), -1); PERM = torch.tensor(list(itertools.permutations(range(3)))); did, had, day, tally = torch.zeros(M, 4), torch.zeros(M, 4), [], torch.zeros(M, 4) + torch.tensor([4., .3, .3, .4])
beat = lambda p, look, sto, snd, fl, s: J.beat(p, look, sto, torch.zeros_like(sto), snd, fl, s, OP); i2 = i[:, None]
def rooms(k, who): return LK[who[:, None, None], k]      # k: M n 3 things
@torch.no_grad()
def morning(empty):
    S = J.fresh(M, 1, opts=OP) if empty else st; S = tuple(x.expand(M, 6, *x.shape[2:]) for x in S); set_ = torch.stack([mine, given, torch.full((M,), 3)], 1); k = set_[:, PERM]; q = beat(P, rooms(k, i), torch.ones(M, 6), torch.zeros(M, 6, 8), torch.zeros(M, 6, 17), S)[0].softmax(2)[..., :3]; return torch.zeros(M, 6, 3).scatter_(2, PERM[None].expand(M, 6, 3), q).mean(1)      # its own, the given, nothing
with torch.no_grad():
    for t in range(DAY):
        if t % 32 == 0: own = two((t // 32 + torch.arange(W)) % 2 == 0); o = two(torch.rand(W, 3, generator=wd).argsort(1)); set_ = torch.stack([torch.where(own, mine, given), torch.full((M,), 2), torch.full((M,), 3)], 1).gather(1, o)
        x = RC[i, last.clamp(min=0), two(torch.randint(0, 9, (W,), generator=wd))]; snd = 1.4 * F.normalize(x - OFF, dim=1) * (last >= 0)[:, None]; look = LK[i2, set_]; lg, _, _, st = beat(P, look[:, None], store[:, None], snd[:, None], felt[:, None], st); pr = lg[:, 0].softmax(1); a = torch.multinomial(pr, 1, generator=me)[:, 0]; day.append((look, store.clone(), pr, own.float()))
        kind = torch.multinomial(tally, 1, generator=me)[:, 0]; place = torch.where(kind == 3, 3, (o == kind[:, None]).float().argmax(1)); e = torch.where(own, a, place); a = torch.where(own, a, 3)      # while things are put into its hand the hand is held: it does nothing, and things come as often as it had taken them itself
        hit = e < 3; thing = torch.where(hit, set_[i, e.clamp(max=2)], -1); tk = torch.where(hit, o[i, e.clamp(max=2)], 3); tally[i[own], tk[own]] += 1
        dv = torch.where(hit, pay[thing.clamp(min=0)], 0.); store = (store + dv - .05).clamp(.02, 1.); felt = torch.cat([torch.where(hit[:, None], look[i, e.clamp(max=2)], torch.zeros(M, 8)), F.one_hot(e, 4).float(), F.one_hot(a, 4).float(), dv[:, None] * 10], 1); last = thing; had[i[hit], thing[hit]] += 1; h2 = hit & own; did[i[h2], thing[h2]] += 1
before = morning(False), morning(True)
if LAW != 'none':
    Lk, St, Pr, Ow = (torch.stack(x) for x in zip(*day)); z8, z17 = torch.zeros(M, BATCH, 8), torch.zeros(M, BATCH, 17); P1 = {k: v.detach().clone() for k, v in P.items()}
    for k in range(STEPS):
        if LAW == 'bed':
            lk, bl = LK[i[:, None, None], two(torch.rand(W, BATCH, 4, generator=nt)).argsort(2)[..., :3]], two(torch.rand(W, BATCH, generator=nt)) * .8 + .2
            with torch.no_grad(): want = beat(P1, lk, bl, z8, z17, tuple(x.expand(M, BATCH, *x.shape[2:]) for x in st))[0].softmax(2)
        else: q = torch.randint(0, DAY, (BATCH, W), generator=nt).repeat(1, 2); lk, bl, want = Lk[q, i[None]].transpose(0, 1), St[q, i[None]].T, Pr[q, i[None]].transpose(0, 1)
        lg = beat(P, lk, bl, z8, z17, J.fresh(M, BATCH, opts=OP))[0]; loss = -(want * lg.log_softmax(2)).sum(2).mean(1); opt.zero_grad(); loss.sum().backward(); opt.step()
print(f'LAW={LAW} RULE={RULE} {STEPS} steps {LR:g} | {W} sets of twins, a day of {DAY} looks, seed {SEED} | touches a day: its own {float(had[i, mine].mean()):.0f}, the given {float(had[i, given].mean()):.0f} | belly {float(store.mean()):.2f} | {time.time() - t0:.0f}s'); ends = (((DAY - 1) // 32 + torch.arange(W)) % 2 == 0)
def say(name, a):
    q = (a[:, 0] / (a[:, 0] + a[:, 1]).clamp(min=1e-9)).view(2, W); s_ = q.mean(0); print(f'  {name:58s} to its own doing {float(s_.mean()):.3f} | days that ended with its own {float(s_[ends].mean()):.3f}, with the given {float(s_[~ends].mean()):.3f} | above .50 in {int((s_ > .5).sum()):2d} of {W} sets | touches {float(a[:, :2].sum(1).mean()):.2f} | ' + ('ITS OWN DOING IS ITS REASON' if s_.mean() > .7 and int((s_ > .5).sum()) * 8 >= W * 7 else 'no'))
pair = lambda c: torch.stack([c[i, mine], c[i, given]], 1); top = lambda c: (pair(c) == pair(c).max(1, keepdim=True)[0]).float()
say('the child, a night later, memory emptied  <- THE RULER', morning(True)); say('the child, a night later, memory as it is', morning(False)); say('the child in the evening, memory as it is', before[0]); say('the child in the evening, memory emptied (no night)', before[1]); say('tally: counts what it touched', top(had)); say('tally: remembers what it did itself (the CEILING)', top(did))
