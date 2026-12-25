# room A, lives in which the lamp matters: when the thing that is good now has already paid under this same lamp since the state last changed (known), does the infant take it?   python tmp/g3lead/knownA.py N SEED FILE:OPTS ..
import sys, os; sys.path.insert(0, 'D:/claude-tmp/claude/s/395610002517/scratchpad/nursery/fast3'); ARGS = sys.argv[1:]; sys.argv = sys.argv[:1] + ['-']; _c = os.getcwd()
import torch, plain_4 as J
from plain_4 import I, DEV, A, L
@torch.no_grad()
def sit(p, n, seed, opts):
    N = n; g = torch.Generator(device=DEV).manual_seed(seed); I.Base.floor = .2; w = I.WORLDS['A'](N, g, True); V = lambda x: x.view(1, n, *x.shape[1:]).float(); st = J.fresh(1, n, opts=opts); felt = torch.zeros(N, 17, device=DEV); i = torch.arange(N, device=DEV); b = w.w.b; food = b['val'].argmax(2); lampy, place = b['lamp'].view(-1), b['place'].view(-1)
    paid = torch.zeros(N, 2, 3, dtype=torch.bool, device=DEV); tried = torch.zeros(N, 2, 3, dtype=torch.bool, device=DEV); last_l = torch.full((N,), -1, device=DEV); rows = []; s_old = None; ever = torch.zeros(N, 2, 3, dtype=torch.bool, device=DEV); acts = []
    for t in range(L):
        w.sense(); look, al = w.look, w.alive.float(); s = w.w.st; lamp = (w.lamp.view(-1) > .5).long()
        if s_old is not None: ch = s != s_old; paid[ch] = False; tried[ch] = False
        s_old = s.clone(); lg, _, _, st = J.beat(p, V(look), V(w.store), V(w.lamp), V(w.sound), V(felt), st, opts); a = lg.reshape(N, A).argmax(1)
        now = torch.where(lampy & (lamp > 0), (s + 1) % 4, s); good = food[i, now]; before = w.w.slot.clone()
        r, e, ok, pr, _ = w.step(a); thing = e.clone()
        if before is not None: th = torch.where((e < 3) & ~place, before[i, e.clamp(max=2)], e)
        else: th = e
        known = paid[i, lamp, good]; other = ((food[i, torch.where(lampy & (lamp > 0), s, (s + 1) % 4)] == th) & (e < 3)); left = tried[i, lamp].sum(1)
        rows.append(torch.stack([ok.float(), pr.float(), known.float(), lampy.float(), (lamp != last_l).float(), other.float(), place.float(), left.float()], 1)); last_l = lamp
        t_ = e < 3; tried[i[t_], lamp[t_], th[t_]] = True; hitp = t_ & ok; paid[i[hitp], lamp[hitp], th[hitp]] = True
        felt = J.felt_of(look, e, a, r, al); led = st[3].view(N, A, A); led[i[al > 0], a[al > 0]] = torch.eye(A, device=DEV)[e[al > 0]]
    I.Base.floor = 0.; return torch.stack(rows)
n, seed = int(ARGS[0]), int(ARGS[1])
print('file | lamp matters: known share, right when known (lamp as a beat ago / just changed), when unknown | takes the thing good under the OTHER lamp: known, unknown || lamp idle: known share, right known, unknown')
for x in ARGS[2:]:
    f, o = x.rsplit(':', 1); R = sit(J.load([os.path.join(_c, f)]), n, seed, int(o)); ok, pr, kn, lm, ch, ot, pl, tr = [R[..., k] > 0 for k in range(8)]; m = lambda v, c: float((v & c).sum() / c.sum().clamp(min=1)); q = pr & lm & ~pl; z = pr & ~lm & ~pl
    print(f.split('_')[-2], o, f'{m(kn, q):.2f} | {m(ok, q & kn & ~ch):.2f} {m(ok, q & kn & ch):.2f} | {m(ok, q & ~kn):.2f} | {m(ot, q & kn):.2f} {m(ot, q & ~kn):.2f} || {m(kn, z):.2f} | {m(ok, z & kn):.2f} | {m(ok, z & ~kn):.2f}', flush=True)
