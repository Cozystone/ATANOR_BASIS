"""(12-30 04:58, seat 기억) nights.hold without the card: does own() walk as the axes file did, how long does holding take, and does it hold?  Copies learn by night to go to one thing at home (A), then, on another night, to another thing in a room of other looks (B): how much of A is left, held and not held.    python hold_check.py COPIES"""
import os, sys, time, torch; C = int(sys.argv[1]) if len(sys.argv) > 1 else 8; ME = 'WORK/memory_seat/'; os.environ.update(CPU='1', CUDA_VISIBLE_DEVICES='-1'); os.chdir('WORK/nursery'); sys.dont_write_bytecode = True; sys.path[:0] = ['fast9', '.', 'gates', 'body', 'night/live']; sys.argv = ['x', '-']
import plain_5 as J, infant2 as I, nights, eye8; torch.set_num_threads(4); OP = 1901858568; NM = torch.load(ME + 'shapes.pt', map_location='cpu')['names']; NL = max(b for _, a, b, _ in NM); P0 = J.load(['out/snap/one5_yIL892ADGHKNPRJm_4286_u300.pt']); t0 = time.time()
OFF = {k: (a, b, z) for k, a, b, z in NM if k in P0}; rest = {k: v for k, v in P0.items() if k not in OFF}; named = lambda x: {**{k: v.expand(len(x), *v.shape[1:]) for k, v in rest.items()}, **{k: x[:, a:b].reshape(len(x), *z) for k, (a, b, z) in OFF.items()}}; th0 = torch.zeros(1, NL)
for k, (a, b, z) in OFF.items(): th0[:, a:b] = P0[k].reshape(1, -1)
M = 2 * C; T = nights.own(ME + 'axes_one5.pt', NM, M); print('own measure for', M, 'copies: %.0f s' % (time.time() - t0)); g = torch.Generator().manual_seed(5); see = [eye8.look(torch.tensor(c)) for c in ([[1., .1, .1], [.1, .2, 1.], [1., .9, .1]], [[.1, .9, .2], [.9, .9, .9], [.9, .3, .9]], [[.2, .9, .9], [.6, .3, .1], [.5, .5, .5]])]
def lesson(col, good):      # good (copies): which of the three things is wanted
    def dream(k): o = torch.rand(M, 32, 3, generator=g).argsort(2); X = torch.zeros(M, 1, 32, 51); X[:, 0, :, :24] = col[o].flatten(2); X[:, 0, :, 32] = torch.rand(M, 32, generator=g) * .8 + .2; w = torch.full((M, 1, 32, 4), .01); w[:, 0].scatter_(2, (o == good[:, None, None]).float().argmax(2, keepdim=True), .97); return X, w
    return dream
def knows(th, col, good):
    X = lesson(col, good)(0)[0]; q = nights.beats(J, OP, named(th), X, J.fresh(M, 32, opts=OP)).softmax(3)[:, 0]; ix = torch.stack([(X[:, 0, :, :24].view(M, 32, 3, 8) - col[good][:, None, None]).abs().sum(3).argmin(2)], 2); return q.gather(2, ix)[..., 0].mean(1)
th = th0.expand(M, -1).clone(); held = torch.arange(M) % 2 == 0; goods = [torch.randint(0, 3, (C,), generator=g).repeat_interleave(2) for _ in see]; f = lambda x: '%.2f / %.2f' % (float(x[held].mean()), float(x[~held].mean()))
with torch.no_grad(): print('before, chance of the wanted thing (held / not held):', *[f(knows(th, c, w)) for c, w in zip(see, goods)])
for n, (c, w) in enumerate(zip(see, goods)):
    t1 = time.time(); a, b = nights.night(J, OP, named, th, T, lesson(c, w), 60, float(os.environ.get('RATE', 1e-4)), walk=None); t2 = time.time(); nights.hold(J, OP, named, th, T, lesson(c, w), int(os.environ.get('MOMENTS', 128)), float(os.environ.get('WEIGHT', 1)), which=held, g=g); t3 = time.time()
    with torch.no_grad(): print(f'night {n + 1}: miss {float(a.mean()):.2f} -> {float(b.mean()):.2f}, {t2 - t1:.0f} s, holding {t3 - t2:.0f} s | wanted thing of night 1, 2, 3 (held / not held):', *[f(knows(th, c_, w_)) for c_, w_ in zip(see, goods)], '| way gone', f((th - th0).norm(dim=1)), flush=True)
torch.save(dict(th=th, held=held), ME + 'kt/hold_check.pt')
