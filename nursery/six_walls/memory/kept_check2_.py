"""(seat 기억) kept.py: the same steps as Walk until hold() is called; what holding costs; and does it hold, where a later night really undoes an earlier one (a lamp is on, one of three words is heard: which thing is meant; three new words a night, the same three things)?      python kept_check.py COPIES"""
import os, sys, time, torch; C = int(sys.argv[1]); os.environ.update(CPU='1', CUDA_VISIBLE_DEVICES='-1'); os.chdir('WORK/nursery'); sys.dont_write_bytecode = True; sys.path[:0] = ['fast9', '.', 'gates', 'body', 'night/live']; sys.argv = ['x', '-']
import plain_5 as J, infant2, eye8; torch.set_num_threads(2); exec(open('../memory_seat/kept.py', encoding='utf-8').read()); OP = 1901858568; P0 = J.load(['out/snap/one5_yIL892ADGHKNPRJm_4286_u300.pt']); M = 2 * C; LR = float(os.environ.get('LR', 1e-4)); COL = eye8.look(torch.tensor([[1., .1, .1], [.1, .2, 1.], [1., .9, .1]]))
new = lambda m: {k: v.expand(m, *v.shape[1:]).clone().requires_grad_(v.is_floating_point()) for k, v in P0.items()}
def words(g, W): x = torch.randn(W, max(9, 3 * int(os.environ.get('NIGHTS', 3))), 8, generator=g); x[..., 6:] = 0; return 1.4 * torch.nn.functional.normalize(x, dim=2)      # nine words a world, three a night (six numbers wide, as the ear of the child tells them)
def ask(P, w, m, n, g): o = torch.rand(m, n, 3, generator=g).argsort(2); k = torch.randint(0, 3, (m, n), generator=g); return J.beat(P, COL[o], torch.rand(m, n, generator=g) * .8 + .2, torch.ones(m, n), w[torch.arange(m)[:, None], k], torch.zeros(m, n, 17), J.fresh(m, n, opts=OP), OP)[0], (o == k[..., None]).float().argmax(2)
a, b = new(4), new(4); wa, wb = Walk(a, LR), Kept(b, LR); w = words(torch.Generator().manual_seed(1), 4)[:, :3]
for s in range(8):
    for p_, o_ in ((a, wa), (b, wb)): lg, t = ask(p_, w, 4, 16, torch.Generator().manual_seed(50 + s)); o_.zero_grad(); torch.nn.functional.cross_entropy(lg.flatten(0, 1), t.flatten(), reduction='none').view(4, 16).mean(1).sum().backward(); o_.step()
print('eight steps: links apart at most', max(float((a[k] - b[k]).abs().max()) for k in a), '| moved', max(float((a[k] - P0[k]).abs().max()) for k in a if a[k].requires_grad), flush=True)
g = torch.Generator().manual_seed(int(os.environ.get('SEED', 9))); P = new(M); opt = Kept(P, LR); w = words(g, C).repeat_interleave(2, 0); held = torch.arange(M) % 2 == 0; f = lambda x: '%.2f / %.2f' % (float(x[held].mean()), float(x[~held].mean()))
@torch.no_grad()
def knows(n): lg, t = ask(P, w[:, 3 * n:3 * n + 3], M, 60, torch.Generator().manual_seed(77 + n)); q = lg.softmax(2); return q.gather(2, t[..., None])[..., 0].mean(1) / q[..., :3].sum(2).mean(1)
print('before: of the touches, to the called one (held / not held; lot .33):', *[f(knows(n)) for n in range(int(os.environ.get('NIGHTS', 3)))], flush=True)
NIGHTS, STAY = int(os.environ.get('NIGHTS', 3)), float(os.environ.get('STAY', 0))      # STAY: in as many dreams again words never heard are said, and there the empty mind is to go on doing what it did when it lay down (how much this counts beside the day's); for the copies `held` only, in place of the holding
def strange(P, x, was=None): o, bl, wd = x; lg = J.beat(P, COL[o], bl, torch.ones(M, 32), wd, torch.zeros(M, 32, 17), J.fresh(M, 32, opts=OP), OP)[0]; return lg.softmax(2).detach() if was is None else -(was * lg.log_softmax(2)).sum(2).mean(1)
AGAIN = int(os.environ.get('AGAIN', 0))      # of the 32 dreams of a step so many are names of earlier nights, said again, with what they mean; for the copies `held`
def mixed(P, n, g): o = torch.rand(M, 32, 3, generator=g).argsort(2); k = 3 * n + torch.randint(0, 3, (M, 32), generator=g); old = torch.randint(0, 3 * n, (M, 32), generator=g); k = torch.where((torch.arange(32)[None] < AGAIN) & held[:, None], old, k); return J.beat(P, COL[o], torch.rand(M, 32, generator=g) * .8 + .2, torch.ones(M, 32), w[torch.arange(M)[:, None], k], torch.zeros(M, 32, 17), J.fresh(M, 32, opts=OP), OP)[0], (o == (k % 3)[..., None]).float().argmax(2)
for n in range(NIGHTS):
    t0 = time.time(); v = w[:, 3 * n:3 * n + 3]; P1 = {k: v_.detach().clone() for k, v_ in P.items()}
    for s in range(int(os.environ.get('STEPS', 60))):
        lg, t = ask(P, v, M, 32, g) if not (AGAIN and n) else mixed(P, n, g); opt.zero_grad(); loss = torch.nn.functional.cross_entropy(lg.flatten(0, 1), t.flatten(), reduction='none').view(M, 32).mean(1)
        if STAY: x = (torch.rand(M, 32, 3, generator=g).argsort(2), torch.rand(M, 32, generator=g) * .8 + .2, words(g, M * 4)[:, :8].reshape(M, 32, 8)); was = strange(P1, x); loss = loss + STAY * strange(P, x, was) * held
        loss.sum().backward(); opt.step()
    t1 = time.time()
    def lean(j): lg = ask(P, v, M, 1, g)[0][:, 0].log_softmax(1); return lg.gather(1, torch.multinomial(lg.detach().exp(), 1, generator=g))[:, 0]
    (None if STAY or AGAIN else opt.hold(lean, 128, float(os.environ.get('WEIGHT', 1)), which=held)); print(f'night {n + 1}: {t1 - t0:.0f} s, holding {time.time() - t1:.0f} s | names of night 1, 2, 3:', *[f(knows(k)) for k in range(NIGHTS)], flush=True)
