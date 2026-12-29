"""The fifth make of scene.py itself, without a brain: 'fast memory' of 64 random numbers a place.   python scene5_check.py"""
import torch, scene; torch.manual_seed(3); torch.set_num_threads(3); u = scene.unit; n = 24
def jit(x, c): e = torch.randn_like(x); e = u(e - (e * x).sum(-1, keepdim=True) * x); return c * x + (1 - c * c) ** .5 * e
for N, K in ((12, 0), (12, 6), (50, 0), (50, 12)):
    L = u(torch.randn(N, n, 3, 8)); th = u(torch.randn(max(K, 1), n, 8)); 
    if K: import itertools; tr = torch.tensor(list(itertools.combinations(range(K), 3))); pick = torch.stack([torch.randperm(len(tr))[:N + 8] for _ in range(n)], 1); L = torch.stack([th[tr[pick[r]].T, torch.arange(n)].transpose(0, 1) for r in range(N + 8)])
    X = torch.randn(N, n, 64); st = (torch.zeros(1, n, 64),); S = scene.Scene(st, {})
    for r in range(N):
        for t in range(16): o = torch.randperm(3); st = S.enter(st, L[r][None][:, :, o]); st = (X[r][None],) if t else st; S.keep(st)
    way = lambda x, r: (lambda out, go: (torch.cosine_similarity(out - 0, X[r], -1).mean(), go))(S.look_only((torch.zeros(1, n, 64),), x[None])[0][0], float(S.go.mean()))
    def ask(f):
        a = []; go = []
        for r in range(N):
            blank = (torch.zeros(1, n, 64),); k_ = S.PARTS; old = [getattr(S, k).clone() for k in k_]; S.just.zero_(); out = S.enter(blank, f(L[r])[None])[0][0]; go.append(float(S.go.mean())); [setattr(S, k, v) for k, v in zip(k_, old)]; a.append(float((out * X[r]).sum(-1).mean() / 64))
        return '%.2f (called %.2f)' % (sum(a) / N, sum(go) / N)
    hide = lambda x: torch.cat([x[:, :2], 0 * x[:, 2:]], 1); other = lambda x: torch.cat([x[:, :2], u(torch.randn(n, 1, 8))], 1); new = lambda x: u(torch.randn(n, 3, 8)); share = lambda x: torch.cat([x[:, :1], u(torch.randn(n, 2, 8))], 1)
    print(f'{N} places of {K or "own"} things | again {ask(lambda x: x)} | .97 {ask(lambda x: jit(x, .97))} | one other {ask(other)} | one hidden {ask(hide)} | one shared {ask(share)} | new {ask(new)}' + (f' | never seen, same things: called {sum(float(((S.just.zero_(), S.look_only((torch.zeros(1, n, 64),), L[N + j][None]), S.go.mean())[2])) for j in range(8)) / 8:.2f}' if K else ''), '| numbers a child here', S.numbers(), flush=True)
