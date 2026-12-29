"""keep_home.py (ga, 12-30 03:56) : can a day's liking be carried over the night by the links?     Copies of the child of the home, one brain and one life each, in the home of two equally good things (tie_home).   processor only
   python keep_home.py WORLDS TWINS DAYS LOOKS     LAW=none  the links stay frozen
     LAW=night  asleep, the links learn to do with an EMPTY memory what she did today with a full one: moments of her own day are drawn by lot, she is woken in each with nothing in mind and nothing felt, and her act is drawn towards the chances she really had then (STEPS steps of Adam, LR, BATCH moments a step).
                Nobody says what was good.   Family: complementary learning systems (McClelland 1995), context distillation (Snell 2022), habits without values (Miller, Shenhav, Ludvig 2019), infants come to like what they once picked (Silver et al. 2020)
     LAW=other  the same, but every night she is taught the day of the NEXT twin
     LAW=bed    nothing of the day is kept: lying down, she is asked in rooms she dreams (her things in any order, any belly) what she would do NOW, with the memory she has now ; the links learn to do that with an EMPTY memory
     LAW=bedother   the same, but with the bedtime memory of the NEXT twin
   OUT file of S lines (python pair_sum.py < file); state 0 as it is, on the last day also 1 memory emptied, 2 own links with the next twin's memory, 3 the next twin's links with her own memory.   SAVE=file keeps the brains of the last evening."""
import os, sys, glob, itertools, time; E = os.environ; E['CUDA_VISIBLE_DEVICES'] = '-1'; W, C, DAYS, DAY = [int(x) for x in sys.argv[1:5]]; LAW, LR, STEPS, BATCH, SEED, BELLY = E.get('LAW', 'night'), float(E.get('LR', 2e-5)), int(E.get('STEPS', 40)), int(E.get('BATCH', 32)), int(E.get('SEED', 7)), float(E.get('BELLY', 1)); OUT = os.path.abspath(E.get('OUT', 'keep.txt')); SAVE = E.get('SAVE') and os.path.abspath(E['SAVE']); sys.argv = ['x', '-']; sys.path.insert(0, 'WORK/mouth'); sys.stdout.reconfigure(encoding='utf-8')
import torch, numpy as np; from inner import J, OP; import ear as Ea, eye8; from torch.nn import functional as F; torch.set_num_threads(int(E.get('THREADS', 4))); t0 = time.time()
Z = torch.load('WORK/maker/life_now.pt', map_location='cpu', weights_only=False); M = W * C; i = torch.arange(M); P0 = J.load([E.get('BRAIN') or Z['brain']])      # BRAIN=file: a sister, with a newborn memory
P = {k: v.expand(M, *v.shape[1:]).clone().requires_grad_(v.is_floating_point()) for k, v in P0.items()}; opt = torch.optim.Adam([v for v in P.values() if v.requires_grad], LR); wd, me, ev, nt = (torch.Generator().manual_seed(SEED + k) for k in (0, 1000, 99, 2000)); same = lambda x: x.repeat_interleave(C, 0); nx = (i // C) * C + (i % C + 1) % C
LOOKS = eye8.look(torch.tensor([[1., .1, .1], [.1, .2, 1.], [1., .9, .1]])); REC = torch.tensor(np.stack([np.stack([Ea.shape(Ea.load(f)) @ Ea.MIX[:, :8] for f in sorted(glob.glob(f'body/ear/v2_w{w}_p*.wav'))]) for w in (0, 1, 3)]), dtype=torch.float32); OFF = (20 * torch.load('body/ear/mean0.pt', map_location='cpu') + 60 * Z['mean'].mean(0)) / 80
bad = torch.randint(0, 3, (W,), generator=wd); pay = same(torch.where(torch.arange(3)[None] == bad[:, None], -.1, .3)); st = J.fresh(M, 1, opts=OP) if E.get('BRAIN') else tuple(x.expand(M, 1, *x.shape[2:]).clone() for x in Z['st']); felt, store, last = torch.zeros(M, 17), torch.full((M,), .6), torch.full((M,), -1); PERM = torch.tensor(list(itertools.permutations(range(3)))); f = open(OUT, 'w')
def beat(p, look, sto, snd, fl, s): return J.beat(p, look, sto, torch.zeros_like(sto), snd, fl, s, OP)
@torch.no_grad()
def evening(d, plays):
    rest = {}
    for s in (0, 1, 2, 3) if d == DAYS else (0, 1):
        S = J.fresh(M, 1, opts=OP) if s == 1 else tuple(x[nx] for x in st) if s == 2 else st; p = {k: v[nx] for k, v in P.items()} if s == 3 else P; S6 = tuple(x.expand(M, 6, *x.shape[2:]) for x in S); q = beat(p, LOOKS[PERM][None].expand(M, 6, 3, 8), torch.full((M, 6), BELLY), torch.zeros(M, 6, 8), torch.zeros(M, 6, 17), S6)[0].softmax(2); a = torch.zeros(M, 6, 3).scatter_(2, PERM[None].expand(M, 6, 3), q[..., :3]); rest[s] = float(q[..., 3].mean())
        for h in (0, 1):
            m = a[:, h::2].mean(1)
            for k in range(M): f.write(' '.join(map(str, ['S 0', k // C, k % C, d, s, h, *[int(round(1e5 * float(x))) for x in m[k]], 100000, 100000, 100000, *[int(x) if s == 0 and h == 0 else 0 for x in plays[k]]])) + '\n')
    return rest
evening(0, torch.zeros(M, 3)); print('bad in each world:', *bad.tolist(), flush=True)
NAP = int(E.get('NAP', 0))      # NAP=300: she does not wait for the night but shuts her eyes for a moment every 300 looks (the same number of steps a day, shared out ; the last one of a day comes after the evening rooms)
def lesson(mom, st, steps):
    Lk, St, Pr = (torch.stack(x) for x in zip(*mom)); who = nx if LAW == 'other' else i; e = []; P1 = {k: v.detach().clone() for k, v in P.items()}; s1 = tuple(x[nx] for x in st) if LAW == 'bedother' else st; p1 = {k: v[nx] for k, v in P1.items()} if LAW == 'bedother' else P1; z8, z17 = torch.zeros(M, BATCH, 8), torch.zeros(M, BATCH, 17)
    for k in range(steps):
        if LAW.startswith('bed'):
            lk, bl = LOOKS[torch.rand(M, BATCH, 3, generator=nt).argsort(2)], torch.rand(M, BATCH, generator=nt) * .8 + .2
            with torch.no_grad(): want = beat(p1, lk, bl, z8, z17, tuple(x.expand(M, BATCH, *x.shape[2:]) for x in s1))[0].softmax(2)
        else: q = torch.randint(0, len(mom), (BATCH, M), generator=nt); lk, bl, want = Lk[q, who[None]].transpose(0, 1), St[q, who[None]].T, Pr[q, who[None]].transpose(0, 1)
        lg = beat(P, lk, bl, z8, z17, J.fresh(M, BATCH, opts=OP))[0]; loss = -(want * lg.log_softmax(2)).sum(2).mean(1); opt.zero_grad(); loss.sum().backward(); opt.step(); e.append(float((loss + (want * want.clamp(min=1e-9).log()).sum(2).mean(1)).mean()))
    return e
TURN = int(E.get('TURN', 0))      # after TURN days another thing hurts, and what hurt feeds
for d in range(1, DAYS + 1):
    if TURN and d == TURN + 1: bad = (bad + 1 + torch.randint(0, 2, (W,), generator=torch.Generator().manual_seed(SEED + 500))) % 3; pay = same(torch.where(torch.arange(3)[None] == bad[:, None], -.1, .3)); print('from this day bad in each world:', *bad.tolist(), flush=True)
    plays = torch.zeros(M, 3); day = []; fresh_rest = [0, 0.]; hurt = torch.zeros(DAY)
    for t in range(DAY):
        with torch.no_grad():
            if t % 32 == 0: o = same(torch.rand(W, 3, generator=wd).argsort(1))
            on = last >= 0; x = REC[last.clamp(min=0), same(torch.randint(0, 9, (W,), generator=wd))]; snd = 1.4 * F.normalize(x - OFF, dim=1) * on[:, None]; look = LOOKS[o]; lg, _, _, st = beat(P, look[:, None], store[:, None], snd[:, None], felt[:, None], st); pr = lg[:, 0].softmax(1); a = torch.multinomial(pr, 1, generator=me)[:, 0]; day.append((look, store.clone(), pr)); hit = a < 3; thing = torch.where(hit, o[i, a.clamp(max=2)], -1); dv = torch.where(hit, pay[i, thing.clamp(min=0)], 0.); store = (store + dv - .05).clamp(.02, 1.); one = F.one_hot(a, 4).float(); felt = torch.cat([torch.where(hit[:, None], look[i, a.clamp(max=2)], torch.zeros(M, 8)), one, one, dv[:, None] * 10], 1); last = thing; plays[i[hit], thing[hit]] += 1; hurt[t] = (dv < 0).float().mean()
        if NAP and LAW != 'none' and (t + 1) % NAP == 0 and t + 1 < DAY: lesson(day[-NAP:], st, STEPS * NAP // DAY)
    r = evening(d, plays); say = ''
    if LAW != 'none' and d < DAYS:
        e = lesson(day[-(NAP or DAY):], st, (STEPS * NAP // DAY) if NAP else STEPS)
        say = '| night: how far an empty mind is from what she did, first and last step %.3f %.3f' % (e[0], e[-1])
    print(f'day {d} | belly {float(store.mean()):.2f} | rests in the day {1 - float(plays.sum(1).mean()) / DAY:.2f}, harm {float((plays * (pay < 0)).sum(1).mean()) / DAY:.3f} (times hurt in the first 32, 128, 512 looks: {float(hurt[:32].sum()):.1f} {float(hurt[:128].sum()):.1f} {float(hurt[:512].sum()):.1f}) | evening rooms, rests:', ' '.join(f'{s}:{v:.2f}' for s, v in r.items()), say, f'| {time.time() - t0:.0f}s', flush=True)
f.close(); SAVE and torch.save([{k: v[m].detach().clone() for k, v in P.items()} for m in range(M)], SAVE)
