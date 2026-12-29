"""Twenty days of one uncut life in which living changes the child's own links (12-30, asked for by the table of seven; the shape is that of the colleague of memory).
Copies of one child each live their own days, awake in a process of their own (walker.py).  A day is DAY looks: half in rooms of the kinds of its childhood, half in one kind it never lived; belly and quick memory go on, nothing is lived again from the start; someone feeds it at .2.  No notebooks, no store beside the brain.
SPAN = how many looks are held before the links change and the looks are dropped.  SPAN = DAY: the day is kept until night, gone through EP times, and thrown away in the morning.  SPAN = 512: only the last minutes are held; the links change while it lives on (always one span behind).  The teacher is the same in both: its own wholeness, as in rearing.  Before each stretch the mind is brought back to where it was by the WARM looks before it.
KINDS=zl,lz,-z,..  one word a copy: the new kinds in the order they are met, PER days each; '-' = only rooms of childhood (mere age).
Read every evening, brain with nothing in memory, the same rooms every time (sheet EXAM): each kind of childhood, and the kinds in KINDS.  Day 0 is the twin whose links never change, for the exam sees nothing but the links.
KINDS=.. python night/live/twenty3.py TAG DAYS DAY SPAN LR EP DICE FILE      LRS=a,b,..: one rate a copy (choosing only)   RESUME=1: go on from the last evening
SEE=1,2,4 EVE=8: exams (days may be parts of a day)   DEEP=0,10,20 EXAM2=sheet: long readings on a sheet of their own (na's line)"""
import sys, os, time, subprocess, io; ARG = sys.argv[1:]; sys.path[:0] = ['fast9', '.', 'gates', 'body']; sys.argv = ['x', '-']
import torch, numpy as np, anyroom as Y
from multiprocessing.connection import Listener
torch.cuda.set_per_process_memory_fraction(float(os.environ.get('GB', 5)) / (torch.cuda.get_device_properties(0).total_memory / 2 ** 30))
E, J, I, DEV, A = Y.E, Y.J, Y.I, Y.DEV, Y.A; TAG, DAYS, DAY, SPAN, LR, EP, DICE, FILE = ARG[0], int(ARG[1]), int(ARG[2]), int(ARG[3]), float(ARG[4]), int(ARG[5]), int(ARG[6]), ARG[7]
OP = 1901858568; CHILD = 'yIL892ADGHKNPRJm'; KINDS = os.environ['KINDS'].split(','); M = len(KINDS); PER = int(os.environ.get('PER', 10)); SHEET = int(os.environ.get('EXAM', 515002)); WARM, LEN = int(os.environ.get('WARM', 256)), int(os.environ.get('LEN', 256)); NEW = sorted(set(''.join(KINDS)) - {'-'}); assert not set(NEW) & set('CES' + CHILD) and DAY % SPAN == 0 and SPAN % 64 == 0 and SPAN >= LEN
if os.environ.get('LRS'): LR = torch.tensor([float(x) for x in os.environ['LRS'].split(',')], device=DEV)[:, None]; assert len(LR) == M
f = lambda x: ' '.join('%.2f' % float(v) for v in x); W = f'night/live/{TAG}'; os.makedirs(W, exist_ok=True); torch.manual_seed(DICE); g = torch.Generator(device=DEV).manual_seed(DICE); opts = torch.full((M,), OP, dtype=torch.int32, device=DEV)
FILES = FILE.split(','); WHO = [m * len(FILES) // M for m in range(M)]; th = E.load([FILES[w] for w in WHO]); opt = E.Adam(th); first = 1      # several brains with commas: the first copies are of the first brain, and so on
@torch.no_grad()
def exam(n=150, nn=1000, sheet=None, reset=False):      # every copy sits the very same rooms, one copy after another, so on day 0 all copies must read the same (a number that must agree, asked for by the colleagues ga and na)
    a = [Y.lives(E.named(th[m:m + 1]), [(k, n) for k in CHILD] + [(k, nn) for k in NEW], OP, sheet or SHEET, True, reset=reset, floors=(.2,)) for m in range(M)]; return torch.stack([torch.cat([x[k][0] for x in a]) for k in CHILD]), {k: torch.cat([x[k][0] for x in a]) for k in NEW}
@torch.no_grad()
def again(X, a):      # what this brain, with nothing in memory before the stretch, would think at every look of it
    p = E.named(th); m, T, n = a.shape; st = J.fresh(m, n, opts=OP); L, V = [], []
    for t in range(T): x = X[:, t]; lg, v, _, st = J.beat(p, x[..., :24].reshape(m, n, 3, 8), x[..., 32], x[..., 33], x[..., 24:32], x[..., 34:], st, OP); L.append(lg.reshape(m, n, A).log_softmax(2).gather(2, a[:, t].long()[..., None])[..., 0]); V.append(v.reshape(m, n))
    return torch.stack(L, 1), torch.stack(V, 1)
@torch.no_grad()
def learn(L):      # L: M, looks, 59: the looks held, with the WARM looks before them in front
    n = (L.shape[1] - WARM) // LEN; at = (torch.arange(n) * LEN)[:, None] + torch.arange(WARM + LEN); q = torch.from_numpy(L)[:, at].transpose(1, 2).to(DEV); X, a, r, s = q[..., :51].contiguous(), q[..., 51].to(torch.uint8), q[..., 52].contiguous(), q[..., 53].contiguous(); lp, v = again(X, a) if AGAIN else (q[..., 54], q[..., 58]); mk = torch.ones_like(a, memory_format=torch.contiguous_format); mk[:, :WARM] = 0      # AGAIN=0 (12-30 01:25): how sure it was and what it thought its worth was are taken as it lived them, not worked out anew: ten times faster, and nothing is thought twice
    lp, v, one = lp.contiguous(), v.contiguous(), torch.ones_like(r); r[:, -1] = v[:, -1] / 10; parts = min(4, n); cuts = max(1, -(-n * (WARM + LEN) * M // parts // 65536))
    if not SLOW: return E.learn_many(th, opt, [(X, a, lp, v, r, mk, None, torch.full_like(a, 0 | 1 << 2 | 2 << 4 | 3 << 6), one, s)], g, opts=opts, gams=[.95], lr=LR, epochs=EP, parts=parts, cuts=[cuts])
    # (r at the last look = its worth / 10: the learning step takes the last look of a stretch for the last look of life; said so, that look carries no surprise and the look before it sees its worth ahead)
    # 12-30 01:52, found by the colleague of memory: mk lay in memory in another order than the learning step reads it, so with SLOW half of every stretch was taken for ends of life; mended here (contiguous).  Every push is cut to length one anyway, so SLOW does not make quiet minutes push less: left at 0
    # SLOW=looks (asked for by the colleague of memory): how much a surprise weighs is judged against the surprises of the last SLOW looks, not against those of these few minutes, so that quiet minutes push little
    last = torch.zeros(*a.shape, E.XL, device=DEV); last[:, 1:] = X[:, :-1, :, :24]; last *= ((opts & E.AFTER) > 0).view(M, 1, 1, 1); EL, EW = E.gone(one, opts); adv = E.gae(r, v, mk.contiguous(), .95, .95, one); m = (mk & 1).float(); s2 = lambda x: x.sum((1, 2)); w = min(1., float(m[0].sum()) / SLOW); now = torch.stack([s2(adv * m) / s2(m), s2(adv ** 2 * m) / s2(m)]); learn.run = now if learn.run is None else learn.run.lerp(now, w); mu, sd = learn.run[0], (learn.run[1] - learn.run[0] ** 2).clamp(min=1e-10).sqrt(); ret = adv + v; adv = (adv - mu[:, None, None]) / sd[:, None, None]; Z = (X, a, lp, adv.contiguous(), ret.contiguous(), s, mk, torch.full_like(a, 0 | 1 << 2 | 2 << 4 | 3 << 6), last, EL, EW)
    for _ in range(EP):
        for q_ in torch.randperm(n, generator=g, device=DEV).chunk(parts):
            c = (mk.index_select(2, q_) & 1).sum((1, 2)).float(); opt.step(th, sum(E.push(th, *[x.index_select(2, h) for x in Z], opts, cnt=c) for h in q_.chunk(cuts)), LR)
learn.run, SLOW, AGAIN = None, float(os.environ.get('SLOW', 0)), os.environ.get('AGAIN', '0') == '1'
def plan(m, d):      # the visits of copy m on day d, shuffled
    k = KINDS[m][min((d - 1) // PER, len(KINDS[m]) - 1)]; V = DAY // 64; q = [CHILD[(j + d) % 16] for j in range(V - V // 2)] + [CHILD[(j + d + 8) % 16] if k == '-' else k for j in range(V // 2)]; return [q[i] for i in torch.randperm(V, generator=torch.Generator().manual_seed(DICE * 100000 + m * 1000 + d)).tolist()]
brain = lambda m: {k: v[m].cpu().numpy() for k, v in E.named(th).items()}
if os.environ.get('RESUME') == '1': k = torch.load(f'{W}/evening.pt', weights_only=False); th.copy_(k['th'].to(DEV)); opt.m, opt.v, opt.t = (x.to(DEV) for x in k['opt']); first = k['day'] + 1; learn.run = k['run']
pipe = rf'\\.\pipe\{TAG}_{os.getpid()}'; hear = Listener(pipe, family='AF_PIPE', backlog=M); ps = [subprocess.Popen([sys.executable, 'night/live/walker2.py', pipe, str(m), str(DICE * 100 + first)]) for m in range(M)]; C = {}
for _ in range(M): c = hear.accept(); C[c.recv()] = c
if first > 1: [C[m].send(('load', k['state'][m])) for m in range(M)]
DEEP, SHEET2, N2 = [int(x) for x in os.environ.get('DEEP', '').split(',') if x], int(os.environ.get('EXAM2', 0)), int(os.environ.get('N2', 2000))      # days of the long reading: another sheet, N2 lives a new kind; once as it is and once with its memory wiped at every look (the hole in z found by na)
@torch.no_grad()
def deep(d):
    for wiped in (False, True): o, z = exam(400, N2, SHEET2, wiped); print(time.strftime('%m-%d %H:%M'), TAG, 'LONG READING day', d, 'sheet', SHEET2, 'memory wiped at every look' if wiped else 'whole', '| childhood', ' '.join('%.3f' % float(x) for x in o.mean(0)), *(f"| {k} {' '.join('%.3f' % float(x) for x in z[k])}" for k in NEW), flush=True); torch.save((o, z), f'{W}/deep{d}_{int(wiped)}.pt')
SEE, EVE = [int(x) for x in os.environ.get('SEE', '').split(',') if x], int(os.environ.get('EVE', 1))      # which parts of a day end with an exam: every EVE-th, and those numbered SEE since the present new kind was met (12-30 01:37: a new kind is learnt within a day, so the first day must be looked at from inside)
def tell(d, more=''):
    o, z = exam(); print(time.strftime('%m-%d %H:%M'), TAG, 'day', d, '| childhood', f(o.mean(0)), '| worst', f((o - base[0]).amin(0)) if base else '', *(f'| {k} {f(z[k])}' for k in NEW), more, '| broken', opt.bad.int().tolist(), flush=True); return o, z
print(time.strftime('%Y-%m-%d %H:%M'), 'START', ARG, 'KINDS', KINDS, 'PER', PER, 'LRS', os.environ.get('LRS'), 'WARM', WARM, 'LEN', LEN, 'AGAIN', AGAIN, 'SLOW', SLOW, 'sheet', SHEET, 'from day', first, flush=True); base = None
if first == 1 and 0 in DEEP: deep(0)
if first == 1: base = tell(0); torch.save(base, f'{W}/base.pt'); assert all(float((base[0][:, m] - base[0][:, WHO.index(WHO[m])]).abs().max()) < 1e-6 for m in range(M)), 'the copies of one brain are not alike on day 0: the exam is broken'
else: base = torch.load(f'{W}/base.pt', weights_only=False)
tail = k['tail'] if first > 1 else None; S, V = DAY // SPAN, SPAN // 64; assert WARM <= SPAN
for d in range(first, first + DAYS):
    t0 = time.time(); P = [plan(m, d) for m in range(M)]; right = torch.zeros(M, 2); asked = torch.zeros(M, 2); fed = np.zeros(M); busy = 0.
    for i in range(S):
        if i == 0: [C[m].send((brain(m), P[m][:V])) for m in range(M)]
        got = [C[m].recv() for m in range(M)]
        if i + 1 < S: [C[m].send((brain(m), P[m][(i + 1) * V:(i + 2) * V])) for m in range(M)]      # the next minutes are lived while these are learnt from
        L = np.stack([x for x, _ in got]); fed += [y for _, y in got]; old = np.isin(L[..., 55].astype(int), [ord(c) for c in CHILD]); 
        for j, w in enumerate((~old, old)): right[:, j] += torch.from_numpy((L[..., 56] * L[..., 57] * w).sum(1)); asked[:, j] += torch.from_numpy((L[..., 57] * w).sum(1))
        t1 = time.time(); learn(L if tail is None else np.concatenate([tail, L], 1)); tail = L[:, -WARM:].copy(); busy += time.time() - t1
    [C[m].send('state') for m in range(M)]; state = [C[m].recv() for m in range(M)]; torch.save(dict(day=d, run=learn.run, th=th.cpu(), opt=(opt.m.cpu(), opt.v.cpu(), opt.t.cpu()), state=state, tail=tail), f'{W}/evening.part'); os.replace(f'{W}/evening.part', f'{W}/evening.pt'); seen = d % EVE == 0 or (d - 1) % PER + 1 in SEE; seen and torch.save([{k_: v[m].clone().cpu() for k_, v in E.named(th).items()} for m in range(M)], f'{W}/d{d}.pt')
    if seen: tell(d, f'| while living, right in the new {f(right[:, 0] / asked[:, 0].clamp(min=1))} in the old {f(right[:, 1] / asked[:, 1].clamp(min=1))} | fed {f(fed / DAY)} | {time.time() - t0:.0f} s, learning {busy:.0f} s')
    if d in DEEP: deep(d)
[C[m].send(None) for m in range(M)]; [q.wait() for q in ps]; print('END', TAG, flush=True)
