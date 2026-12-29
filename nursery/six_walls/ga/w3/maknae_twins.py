"""maknae_twins.py (ga, 12-30 03:22) : does the child of the home (a copy; nothing learnt, only her memory runs on) have reasons of her own yet?     python maknae_twins.py [WORLDS] [TWINS] [DAYS] [LOOKS A DAY] | python self4.py     processor only     BRAIN=file of another brain (as J.load reads it) ; BELLY=1 full
WORLDS different days (food, order, names by the world's dice), in each TWINS twins: the same child, the same brain, the same memory at the start, the same world to the look ; only their own dice differ (they draw their act from their own chances).
Every evening: the same rooms for all, belly FULL (and once empty), no sound: her chances of touching red, blue, yellow at the very first look.   Written as the S lines of cradle (thousandths), so that the same sum (self4.py) reads them.   State 0 as she is, 1 memory emptied, 2 the memory of the next twin."""
import os, sys, glob, re, numpy as np; os.environ['CUDA_VISIBLE_DEVICES'] = '-1'; W, C, DAYS, DAY = [int(x) for x in (sys.argv[1:] + [12, 8, 5, 600][len(sys.argv) - 1:])]; BELLY = float(os.environ.get('BELLY', 1.)); sys.argv = ['x', '-']; sys.path.insert(0, 'WORK/mouth'); sys.stdout.reconfigure(encoding='utf-8')
import torch, itertools, mouth as M, ear as Ea, eye8; from torch.nn import functional as F; J = M.J; torch.set_num_threads(4); torch.set_grad_enabled(False); Z = torch.load('WORK/maker/life_now.pt', map_location='cpu', weights_only=False); BR = J.load([os.environ.get('BRAIN', Z['brain'])]); LOOKS = eye8.look(torch.tensor([[1., .1, .1], [.1, .2, 1.], [1., .9, .1]]))
REC = torch.tensor(np.stack([np.stack([Ea.shape(Ea.load(f)) @ Ea.MIX[:, :8] for f in sorted(glob.glob(f'body/ear/v2_w{w}_p*.wav'))]) for w in (0, 1, 3)]), dtype=torch.float32); OFF = (20 * torch.load('body/ear/mean0.pt', map_location='cpu') + 60 * Z['mean'].mean(0)) / 80; PAY = torch.tensor([.3, 0., -.1]); n = W * C; i = torch.arange(n); wd = torch.Generator().manual_seed(7); me = torch.Generator().manual_seed(8); same = lambda x: x.repeat_interleave(C, 0)      # the world's dice: one throw for all twins of a world
st = tuple(x.expand(x.shape[0], n, *x.shape[2:]).clone() for x in Z['st']); felt = Z['felt'].expand(n, 17).clone(); store = Z['store'].expand(n).clone(); o = Z['o'].expand(n, 3).clone(); food = Z['role'][0].argmin().expand(n).clone(); last = torch.full((n,), -1); PERM = torch.tensor(list(itertools.permutations(range(3)))); STEP = lambda lk, s, snd, f, st: J.beat(BR, lk[None], s[None], torch.zeros(1, len(s)), snd[None], f[None], st, M.OP)
def evening(d, plays):
    for s in (0, 1, 2) if d == DAYS else (0,):
        ix = (i // C) * C + (i % C + 1) % C; S = J.fresh(1, n, opts=M.OP) if s == 1 else tuple(x[:, ix] for x in st) if s == 2 else st; pr = []
        for p in PERM: lg, _, _, _ = STEP(LOOKS[p.expand(n, 3)], torch.full((n,), BELLY), torch.zeros(n, 8), torch.zeros(n, 17), S); q = lg[0].softmax(1); b = torch.zeros(n, 4); b[:, p] = q[:, :3]; b[:, 3] = q[:, 3]; pr.append(b)
        pr = torch.stack(pr)
        for h in (0, 1):
            m = pr[h::2].mean(0)
            for k in range(n): print('S 0', k // C, k % C, d, s, h, *[int(round(1000 * float(x))) for x in m[k, :3]], 1000, 1000, 1000, *[int(x) if s == 0 and h == 0 else 0 for x in plays[k]])
        if s == 0: REST.append(float(pr[..., 3].mean()))
REST = []; evening(0, torch.zeros(n, 3))
for d in range(1, DAYS + 1):
    plays = torch.zeros(n, 3)
    for t in range(DAY):
        if t % 32 == 0: o = same(torch.rand(W, 3, generator=wd).argsort(1))
        mv = same(torch.rand(W, generator=wd) < 1 / 40); by = same(1 + torch.randint(0, 2, (W,), generator=wd)); food = torch.where(mv, (food + by) % 3, food); on = last >= 0; x = REC[last.clamp(min=0), same(torch.randint(0, 9, (W,), generator=wd))]; snd = 1.4 * F.normalize(x - OFF, dim=1) * on[:, None]
        look = LOOKS[o]; lg, _, _, st = STEP(look, store, snd, felt, st); a = torch.multinomial(lg[0].softmax(1), 1, generator=me)[:, 0]; thing = torch.where(a < 3, o[i, a.clamp(max=2)], -1); dv = torch.where(thing >= 0, PAY[(thing - food) % 3], 0.); store = (store + dv - .05).clamp(.02, 1.); one = F.one_hot(a, 4).float(); felt = torch.cat([torch.where((a < 3)[:, None], look[i, a.clamp(max=2)], torch.zeros(n, 8)), one, one, dv[:, None] * 10], 1); last = thing; plays[i[thing >= 0], thing[thing >= 0]] += 1
    evening(d, plays); print('# day', d, 'belly', round(float(store.mean()), 2), 'touches a look', round(float(plays.sum(1).mean() / DAY), 2), 'rests in the evening rooms', round(REST[-1], 2), file=sys.stderr, flush=True)
