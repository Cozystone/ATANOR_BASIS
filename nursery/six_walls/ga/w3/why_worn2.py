"""why_worn.py (ga, 12-30 05:14) : after a day at home the copies come less when called.  Have they forgotten the name, are they too full to come, or do they believe their own experience more than the voice?     processor only
   Every brain, newborn memory, is led through the SAME looks: the hand is guided to each of the three things equally often (LED looks), the name of each sounds at the next look.  In half of the lives one of the three FED all the while (X), in the other half nothing ever fed.
   Then, at one look, somebody calls (lamp, name, a recording not heard before), the belly shown is full or low.   Read: the first act.
     nothing feeds             : goes to the called one, to another, rests
     X feeds, X is called      : the voice agrees with what it lived
     X feeds, another is called: the voice against what it lived: to the called one | to X | to the third | rests
     X feeds, nobody calls     : how strongly it holds to X by itself
   why_worn2.py: after the led looks the hand is guided to X alone for STREAK looks (0, 3, 9, 30: it is eating) ; and the last touch is either still felt at the look of the call (in the middle of eating) or not (after a pause of one look in which nothing was touched)
   python why_worn2.py TAG PART LIVES LED SEED"""
import os, sys, glob; E = os.environ; E['CUDA_VISIBLE_DEVICES'] = '-1'; TAG, PART, N, LED, SEED = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5]); S0 = 'WORK/'; sys.argv = ['x', '-']; sys.path.insert(0, S0 + 'mouth'); sys.stdout.reconfigure(encoding='utf-8')
import torch, numpy as np; from inner import J, OP; import ear as Ea, eye8; from torch.nn import functional as F; torch.set_num_threads(int(E.get('THREADS', 4))); torch.set_grad_enabled(False)
Z = torch.load(S0 + 'maker/life_now.pt', map_location='cpu', weights_only=False); P0 = {k: v.float() for k, v in J.load([Z['brain']]).items()}; B = torch.load(f'{S0}life_home/{TAG}/d{PART}.pt', map_location='cpu', weights_only=False); arms = ['as born'] + list(torch.load(f'{S0}life_home/{TAG}/now.pt', map_location='cpu', weights_only=False)['arms']); M = len(arms); P = {k: torch.cat([P0[k]] + [(b[k] if k in b else P0[k][0]).float()[None] for b in B]) for k in P0}
g = torch.Generator().manual_seed(SEED); LOOKS = eye8.look(torch.tensor([[1., .1, .1], [.1, .2, 1.], [1., .9, .1]])); V = torch.tensor(np.stack([np.stack([Ea.shape(Ea.load(f)) @ Ea.MIX[:, :8] for f in sorted(glob.glob(f'body/ear/v2_w{w}_p*.wav'))]) for w in (0, 1, 3)]), dtype=torch.float32); OFF = (20 * torch.load('body/ear/mean0.pt', map_location='cpu') + 60 * V.mean((0, 1))) / 80; word = lambda k, v: 1.4 * F.normalize(V[k, v] - OFF, dim=-1)
i = torch.arange(N); feeds = i % 2 == 0; X = torch.randint(0, 3, (N,), generator=g); o = torch.rand(N, 3, generator=g).argsort(1); seq = torch.stack([torch.cat([torch.rand(3, generator=g).argsort() for _ in range(LED // 3 + 1)])[:LED] for _ in range(N)]); big = lambda x: x[None].expand(M, *x.shape); 

def go(st, felt, last, k, dv_on):      # one more look, the hand guided to k
    snd = word(last.clamp(min=0), torch.randint(0, 6, (N,), generator=g)) * (last >= 0)[:, None]; look = LOOKS[o]; *_, st = J.beat(P, big(look), torch.full((M, N), BEL), torch.zeros(M, N), big(snd), big(felt), st, OP); e = (o == k[:, None]).float().argmax(1); one = F.one_hot(e, 4).float(); dv = torch.where(dv_on & (k == X), .3, 0.); return st, torch.cat([look[i, e], one, one, dv[:, None] * 10], 1), k
def ask(st, felt, c, belly):
    lamp = torch.zeros(M, N) if c is None else torch.ones(M, N); s_ = torch.zeros(N, 8) if c is None else word(c, torch.randint(6, 9, (N,), generator=torch.Generator().manual_seed(SEED + 5))); q = J.beat(P, big(LOOKS[o]), torch.full((M, N), belly), lamp, big(s_), big(felt), st, OP)[0].softmax(2); th = torch.zeros(M, N, 3).scatter_(2, big(o), q[..., :3]); return th, q[..., 3]
pick = lambda th, c: th.gather(2, c[None, :, None].expand(M, N, 1))[..., 0]; al = torch.ones(N, dtype=torch.bool); feeds = al; BEL = 1.; c1 = (X + 1 + i % 2) % 3; day = [m for m in range(1, M) if arms[m].split('/')[1] != '0' and 'dream' not in arms[m]]; print(f'{TAG} part {PART} | {N} lives a brain, {LED} led looks + STREAK looks at X alone (it feeds), then another thing is called | as born / mean of the {len(day)} day copies / the worst of them | to the called one, to X, rests')
st = J.fresh(M, N, opts=OP); felt, last = torch.zeros(N, 17), torch.full((N,), -1)
for t in range(LED): st, felt, last = go(st, felt, last, seq[:, t], al)
fmt = lambda r: ' '.join('%.2f' % float(x) for x in r)
for streak in range(31):
    if streak in (0, 1, 3, 9, 30):
        for pause in (0, 1):
            s2, f2 = st, felt
            if pause: snd = word(last, torch.randint(0, 6, (N,), generator=torch.Generator().manual_seed(3))); *_, s2 = J.beat(P, big(LOOKS[o]), torch.full((M, N), BEL), torch.zeros(M, N), big(snd), big(felt), st, OP); f2 = torch.zeros(N, 17); f2[:, 11] = 1.; f2[:, 15] = 1.      # one look in which it rests
            for belly in (1., .3):
                b, rb = ask(s2, f2, c1, belly); d, rd = ask(s2, f2, None, belly); r = torch.stack([pick(b, c1).mean(1), pick(b, X).mean(1), rb.mean(1), pick(d, X).mean(1), rd.mean(1)], 1); w = min(day, key=lambda m: float(r[m, 0])); print(f"  X for {streak:2d} looks, {'after a pause   ' if pause else 'still in its hand'}, belly {'full' if belly == 1 else 'low '} | as born {fmt(r[0, :3])} | day copies {fmt(r[day].mean(0)[:3])} | the worst {fmt(r[w, :3])} ({arms[w][:12]}) | nobody calls: to X, rests: born {fmt(r[0, 3:])}, day {fmt(r[day].mean(0)[3:])}", flush=True)
    st, felt, last = go(st, felt, last, X, al)
