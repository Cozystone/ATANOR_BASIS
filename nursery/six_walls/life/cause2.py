"""seat life, 12-30 05:10.  Processor only.  Is what the copies lost at home the voice against their own experience?  In homes nobody ever lived in, with newborn memory at the start, called truly at the very look at which food has moved: '$' (food stays 8 touches) and 'ㅎ' (it stays 30).
right at once, by how many times in a row the same thing had fed it when it was called (under 4 | 4 to 11 | 12 to 29 | 30 and more), with the belly as it is; then the same with the belly at .3 at the call.
python cause2.py TAG PART LIVES LOOKS SEED"""
import sys, os, time; TAG, PART, N, T, SEED = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5]); HERE = os.path.dirname(os.path.abspath(__file__)); os.chdir('WORK/nursery'); sys.path[:0] = ['fast9', '.', 'gates', 'body', 'night/live', HERE + '/rooms']; sys.argv = ['x', '-']
import torch, plain_5 as J, infant2 as I, home_room as H, home_more, home_ways
torch.set_num_threads(int(os.environ.get('THREADS', 4))); torch.set_grad_enabled(False); OP = 1901858568; P0 = J.load(['out/snap/one5_yIL892ADGHKNPRJm_4286_u300.pt']); t0 = time.time()
B = torch.load(f'{HERE}/{TAG}/d{PART}.pt', map_location='cpu', weights_only=False); arms = ['as it is'] + list(torch.load(f'{HERE}/{TAG}/now.pt', map_location='cpu', weights_only=False)['arms']); M = len(arms); P = {k: torch.cat([P0[k].float()] + [(b[k] if k in b else P0[k][0]).float()[None] for b in B]) for k in P0}; n = M * N; ev = lambda x: x.view(M, N, *x.shape[1:]).float(); by = lambda x: x.float().view(M, N).sum(1)
out = {}
for k in '$ㅎ':
    for low in (0, 1):
        w = I.WORLDS[k](n, torch.Generator().manual_seed(SEED), True); w.floor, w.harm = .2, 1.; st, felt, row = J.fresh(M, N, opts=OP), torch.zeros(n, 17), torch.zeros(n); g = torch.Generator().manual_seed(SEED + 1); S = torch.zeros(2, 4, M)
        for t in range(T):
            w.sense(); lamp = w.lamp > 0; food = w.role.argmin(1)
            if low: w.store = torch.where(lamp, torch.full_like(w.store, .3), w.store)
            lk = w.look.clone(); lg, _, _, st = J.beat(P, ev(lk), ev(w.store), ev(w.lamp), ev(w.sound), ev(felt), st, OP); lg = lg.reshape(n, 4); a = torch.where(lamp, lg.argmax(1), torch.multinomial(lg.softmax(1), 1, generator=g)[:, 0]); e = w.step(a)[1]; felt = J.felt_of(lk, e, a, w.savour, torch.ones(n)); hit = w.met == food
            for i, (u, v) in enumerate(((0, 4), (4, 12), (12, 30), (30, 1e9))): q = lamp & (row >= u) & (row < v); S[0, i] += by(q); S[1, i] += by(q & hit)
            row = torch.where(hit, row + 1, torch.where(w.met < 0, row, torch.zeros_like(row)))
        out[k, low] = S
f = lambda S, m: ' '.join('%.2f' % float(S[1, i, m] / S[0, i, m].clamp(min=1)) for i in range(4)); print(time.strftime('%F %T'), TAG, 'part', PART, '|', N, 'lives a brain,', T, 'looks | calls a brain in each box, $ and ㅎ:', *[' '.join(str(int(out[k, 0][0, i, 0])) for i in range(4)) for k in '$ㅎ'])
print(f"{'':32s} | $ fed <4, 4-11, 12-29, 30+ | hungry | ㅎ the same | hungry")
for m, a in enumerate(arms): print(f"{a:32s} | {f(out['$', 0], m)} | {f(out['$', 1], m)} | {f(out['ㅎ', 0], m)} | {f(out['ㅎ', 1], m)}")
print(f'{time.time() - t0:.0f} s')
