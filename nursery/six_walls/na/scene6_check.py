"""The scene table itself, without a brain: 'fast memory' of 64 random numbers a place.   python scene6_check.py SEED      like what was held x called back (called back)"""
import torch, scene, sys, itertools; torch.manual_seed(int(sys.argv[1])); torch.set_num_threads(4); u = scene.unit; n = 32; ST = lambda: (torch.zeros(1, n, 64),)
def jit(x, c): e = torch.randn_like(x); e = u(e - (e * x).sum(-1, keepdim=True) * x); return c * x + (1 - c * c) ** .5 * e
for N, K in (((12, 0), (50, 0), (12, 6), (30, 8), (50, 12), (12, -1), (50, -1)) if len(sys.argv) < 3 else ((200, 0), (400, 0), (200, 20))):
    if K > 0: th = u(torch.randn(K, n, 8)); tr = torch.tensor(list(itertools.combinations(range(K), 3))); pick = torch.stack([torch.randperm(len(tr))[:N + 8] for _ in range(n)], 1); L = torch.stack([th[tr[pick[r]].T, torch.arange(n)].transpose(0, 1) for r in range(N + 8)])
    else:
        L = u(torch.randn(N + 8, n, 3, 8))
        if K < 0:      # place 0 is home; four rooms outside hold two of its things each
            for r in range(1, 5): L[r, :, 0], L[r, :, 1] = L[0, :, (r - 1) % 3], L[0, :, r % 3]
    X = torch.randn(N, n, 64); st = ST(); S = scene.Scene(st, {})
    for r in range(N + 1):
        for t in range(3): o = torch.randperm(3); st = S.enter(st, (L[r] if r < N else u(torch.randn(n, 3, 8)))[None][:, :, o]); S.keep((X[r][None],) if r < N else ST()); S.stay += 30
    def ask(fun, rs):
        a, go = [], []
        for r in rs:
            j_ = S.just.clone(); S.just.zero_(); out = S.look_only(ST(), fun(L[r])[None])[0][0]; S.just = j_; go.append(float(S.last[0].mean())); a.append(float((torch.cosine_similarity(out, X[r], -1) * S.last[0][0]).mean()) if r < N else 0.)
        return '%.2f (%.2f)' % (sum(a) / len(a), sum(go) / len(go))
    hide = lambda x: torch.cat([x[:, :2], 0 * x[:, 2:]], 1); other = lambda x: torch.cat([x[:, :2], u(torch.randn(n, 1, 8))], 1); new = lambda x: u(torch.randn(n, 3, 8)); share = lambda x: torch.cat([x[:, :1], u(torch.randn(n, 2, 8))], 1); A = range(0, N, max(1, N // 25))
    print(f'{N:4d} of {K if K > 0 else "own" if K == 0 else "own, home shares two with four"} | again {ask(lambda x: x, A)} | .97 {ask(lambda x: jit(x, .97), A)} | .9 {ask(lambda x: jit(x, .9), A)} | one other {ask(other, A)} | one hidden {ask(hide, A)} || called though never seen: one thing shared {ask(share, A)[5:]} new {ask(new, A)[5:]}' + (f' same things {ask(lambda x: x, range(N, N + 8))[5:]}' if K > 0 else '') + (f' | home itself: again {ask(lambda x: x, [0])} other {ask(other, [0] * 4)} hidden {ask(hide, [0])}' if K < 0 else ''), flush=True)
print('numbers for V=8000:', 512 * 512 * 3 + 8064 * 512)
