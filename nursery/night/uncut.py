"""one unbroken life through all kinds of childhood, arms side by side: does the lasting part cost skill in rooms never seen?
ARMS='asis;empty;night' PAT=..SEED.. VISITS=32 PER=4 POOL=10 python night/uncut.py        rooms of 64 looks, a night after every PER visits; right share by visit (every visit all sixteen kinds stand side by side and the lives change places); the acts of each arm are its own, the rooms are the same"""
import sys, os, time; sys.path[:0] = ['night', 'fast9', '.', 'gates', 'body', 'tmp']; sys.argv = ['x', '-']
import torch, anyroom as Y, night; J, DEV = Y.J, Y.DEV
torch.cuda.set_per_process_memory_fraction(float(os.environ.get('GB', 4)) / (torch.cuda.get_device_properties(0).total_memory / 2 ** 30))
V, PER, POOL, PAT, LIFE = int(os.environ.get('VISITS', 32)), int(os.environ.get('PER', 4)), int(os.environ.get('POOL', 10)), os.environ['PAT'], int(os.environ.get('LIFE', 731000)); C = os.environ.get('CHILD', 'yIL892ADGHKNPRJm'); OP = 1901858568
ar = night.use(J); names = os.environ['ARMS'].split(';'); S = len(ar); fresh0, beat0 = J.fresh, J.beat; g = torch.Generator(device=DEV).manual_seed(LIFE); p = J.load([PAT.replace('SEED', str(s)) for s in (4283, 4284, 4285, 4286)] * S); last = [None]; t0 = time.time(); rows = []
def b_(*x, **k): o = beat0(*x, **k); last[0] = o[3]; return o
def f_(m, k, dt=torch.float32, opts=0):
    if last[0] is None: return fresh0(m, k, dt, opts)
    st = list(last[0]); last[0] = None; q = torch.randperm(k, generator=g, device=DEV)
    for j in range(len(st)): x = st[j]; st[j] = None; st[j] = x[:, q]; del x
    return tuple(st)
J.beat, J.fresh = b_, f_
with torch.no_grad():
    for v in range(V):
        r = Y.lives(p, [(k, POOL) for k in C], OP, LIFE + v, True, floors=(.2,)); rows.append(torch.stack([r[k][0] for k in C]))      # kinds, births
        if (v + 1) % PER == 0: last[0] = J.night(last[0])
X = torch.stack(rows)      # visits, kinds, births
f = lambda v: ' '.join('%.3f' % float(x) for x in v); parts = [(0, PER)] + [(a, b) for a, b in ((PER, 16), (16, 32), (32, 64), (64, 128)) if b <= V and a < b]
print(time.strftime('%F %H:%M'), 'life', LIFE, '| lives a kind', POOL, '| rooms', V, 'a night after every', PER, '| cells', os.environ.get('CELLS', 4096), 'winners', os.environ.get('WIN', 51), '| stays', os.environ.get('STAYS', .8), '|', PAT)
for j, nm in enumerate(names):
    x = X[:, :, 4 * j:4 * j + 4]; print(f'{nm:28s}', ' | '.join(f'rooms {a + 1}-{b}: {f(x[a:b].mean((0, 1)))} mean {float(x[a:b].mean()):.3f}' for a, b in parts))
base = X[V // 2:, :, :4].mean((0, 2)); print('second half by kind   ', ' '.join('%5s' % k for k in C))
for j, nm in enumerate(names): y = X[V // 2:, :, 4 * j:4 * j + 4].mean((0, 2)); print(f'{nm:22s}', ' '.join('%5.2f' % float(z) for z in (y if j == 0 else y - base)))
print('seconds', round(time.time() - t0), 'GPU GB', round(torch.cuda.max_memory_allocated() / 2 ** 30, 2))
