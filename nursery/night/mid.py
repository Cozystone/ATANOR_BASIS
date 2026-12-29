"""Any old gate, sat by a child that has already lived (12-29 23:20).
ARMS=<one arm of night.py> PAT=..SEED.. VISITS=32 PER=4 POOL=30 python night/mid.py SCRIPT ARGS        (SCRIPT ARGS exactly as without it)
The life before: VISITS rooms of 64 looks out of the sixteen kinds of childhood (kinds and lives drawn as in bench/uncut.py: every visit all kinds stand side by side and the lives change places), nothing emptied at the doors, a night after every PER visits.
After that J.fresh gives, at the start of any life in the gate, one of those lived states of the very brain that sits there.  The twin whose memory is wiped at every look gets an empty head, as ever.  Rooms C E S J and the swapped hands are never lived beforehand.
CORE=new: the thinking core and the last look start empty, only what is kept in links is carried in.   VISITS=0: newborn, the gate as ever.   prints how the life itself went (right share per visit)"""
import sys, os, time, runpy; sys.path[:0] = ['night', 'fast9', '.', 'gates', 'body', 'tmp']; a = sys.argv[1:]; sys.argv = ['x', '-']
import torch, anyroom as Y, night; J, E, DEV = Y.J, Y.E, Y.DEV
torch.cuda.set_per_process_memory_fraction(float(os.environ.get('GB', 6)) / (torch.cuda.get_device_properties(0).total_memory / 2 ** 30))
V, PER, POOL, CORE, PAT, LIFE = int(os.environ.get('VISITS', 32)), int(os.environ.get('PER', 4)), int(os.environ.get('POOL', 30)), os.environ.get('CORE', 'keep'), os.environ['PAT'], int(os.environ.get('LIFE', 730000)); C = os.environ.get('CHILD', 'yIL892ADGHKNPRJm'); OP = 1901858568; ORDER = (4283, 4284, 4285, 4286)
ar = night.use(J); assert len(ar) == 1; load0, fresh0, beat0 = J.load, J.fresh, J.beat; now = list(range(4)); since = [9, False, 0]; pool = None; g = torch.Generator(device=DEV).manual_seed(LIFE)
if V:
    p = load0([PAT.replace('SEED', str(s)) for s in ORDER]); last = [None]; t0 = time.time(); rows = []
    def b_(*x, **k): o = beat0(*x, **k); last[0] = o[3]; return o
    def f_(m, k, dt=torch.float32, opts=0):
        if last[0] is None: return fresh0(m, k, dt, opts)
        st = last[0]; last[0] = None; q = torch.randperm(k, generator=g, device=DEV); return tuple(x[:, q] for x in st)
    J.beat, J.fresh = b_, f_
    with torch.no_grad():
        for v in range(V):
            r = Y.lives(p, [(k, POOL) for k in C], OP, LIFE + v, True, floors=(.2,)); rows.append(torch.stack([r[k][0] for k in C]).mean(0))
            if (v + 1) % PER == 0: last[0] = J.night(last[0])
    pool = last[0]; J.beat, J.fresh = beat0, fresh0; torch.cuda.empty_cache(); at = [x for x in (0, 3, 7, 15, 31, 63, 127, 255) if x < V]
    print('LIFE BEFORE', ar[0], '|', V, 'rooms,', V // PER, 'nights, core', CORE, '| right at visit', ' | '.join('%d: %s' % (x + 1, ' '.join('%.2f' % float(y) for y in rows[x])) for x in at), '| %.0f s' % (time.time() - t0), flush=True)
def load(files): now[:] = [next(j for j, s in enumerate(ORDER) if str(s) in f) for f in files]; return load0(files)
def fresh(M, n, dt=torch.float32, opts=0):
    if pool is None or M != len(now): return fresh0(M, n, dt, opts)
    if since[0] == 0 or (since[1] and since[2] < 64): since[0], since[1] = 0, True; return fresh0(M, n, dt, opts)      # asked again before a look was lived: the wiped twin, for the 64 looks of its life
    since[:] = [0, False, 0]; q = torch.randint(0, pool[0].shape[1], (n,), generator=g, device=DEV); st = [x[now][:, q] for x in pool]
    if CORE == 'new': z = fresh0(M, n, dt, opts); st[0], st[2] = z[0], z[2]
    return tuple(st)
def beat(*x, **k): since[0] += 1; since[2] += 1; return beat0(*x, **k)
J.load, J.fresh, J.beat = load, fresh, beat; sys.argv = a; runpy.run_path(a[0], run_name='__main__')
