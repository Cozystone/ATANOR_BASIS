# room A by kind of life: does the lamp shift the state, does worth follow the place, does its own eating move the food?   python tmp/g3lead/kindsA.py N SEED FILE:OPTS ..
import sys, os; sys.path.insert(0, 'D:/claude-tmp/claude/s/395610002517/scratchpad/nursery/fast4'); ARGS = sys.argv[1:]; sys.argv = sys.argv[:1] + ['-']; _c = os.getcwd()
import torch, plain_5 as J
from plain_5 import I, DEV, A, L
@torch.no_grad()
def sit(p, n, seed, opts):
    M = len(p['where']); N = M * n; g = torch.Generator(device=DEV).manual_seed(seed); I.Base.floor = .2; w = I.WORLDS['A'](N, g, True); V = lambda x: x.view(M, n, *x.shape[1:]).float(); st = J.fresh(M, n, opts=opts); felt = torch.zeros(N, 17, device=DEV); hit = torch.zeros(N, device=DEV); ask = torch.zeros(N, device=DEV); i = torch.arange(N, device=DEV)
    b = w.w.b; food = b['val'].argmax(2); own = (b['pa'][:, :, 0] == food).float().mean(1)      # in how many of the four states eating the food itself is what moves on
    for _ in range(L):
        w.sense(); look, al = w.look, w.alive.float(); lg, _, _, st = J.beat(p, V(look), V(w.store), V(w.lamp), V(w.sound), V(felt), st, opts); a = lg.reshape(N, A).argmax(1); r, e, ok, pr, _ = w.step(a); hit += (ok & pr).float(); ask += pr.float(); felt = J.felt_of(look, e, a, r, al); led = st[3].view(N, A, A); led[i[al > 0], a[al > 0]] = torch.eye(A, device=DEV)[e[al > 0]]
    I.Base.floor = 0.; return hit.view(M, n), ask.view(M, n), b['lamp'].view(M, n), b['place'].view(M, n), own.view(M, n)
n, seed = int(ARGS[0]), int(ARGS[1]); by = {}
for x in ARGS[2:]:
    f, o = x.rsplit(':', 1); h, k, lamp, place, own = sit(J.load([os.path.join(_c, f)]), n, seed, int(o)); r = lambda m: float((h * m).sum() / (k * m).sum()); row = [r(torch.ones_like(h)), r(~lamp & ~place), r(~lamp & place), r(lamp & ~place), r(lamp & place), r(own < .2), r(own > .6)]; by.setdefault(int(o), []).append(row); print(f.split('_')[-2], o, ' '.join(f'{v:.3f}' for v in row), flush=True)
print('gifts | all | plain look, plain place, lamp look, lamp place | own eating never moves it, mostly moves it')
for g, v in by.items(): print(g, len(v), ' '.join(f'{x:.3f}' for x in torch.tensor(v).mean(0).tolist()))
