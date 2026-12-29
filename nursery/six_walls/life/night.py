"""seat life, 12-30 02:40, on home_room.py.  Processor only.  Does a day lived with changing links last through a still night?
The brains and the last moment of copies that lived (and learnt) at home in '=' (home_life.py TAG): food always goes round one way, drawn once for each copy.
Every copy is taken LIVES times from its last moment.  Then one of three:
  now    today begins at once (thinking emptied by a nap)
  night  HOURS in which nothing moves, naps as at home, then today
  links  today begins with both memories newborn: only the links can know
Today food goes round as it did yesterday for half of the lives, the other way for the other half; nothing in view tells it.  Links do not change any more.
Read: when food has run out, is the first OTHER thing the hand tries the one that feeds now?  (.50: knows nothing.)  Yesterday is seen in the difference of the two halves.
python night.py TAG PART HOURS LIVES SEED [copy,copy,..]          BIRTH=file in the environment: that brain instead of the grown ones (the same memories, links of birth)"""
import sys, os, time; TAG, PART, HRS, N, SEED = sys.argv[1], int(sys.argv[2]), float(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5]); ONLY = [int(x) for x in sys.argv[6].split(',')] if len(sys.argv) > 6 else None; HERE = os.path.dirname(os.path.abspath(__file__)); os.chdir('WORK/nursery'); sys.path[:0] = [HERE + '/next', 'fast9', '.', 'body']; sys.argv = ['x', '-']
import torch, home_room as H, plain_5 as J, infant2 as I; assert 'next' in H.__file__
torch.set_num_threads(int(os.environ.get('THREADS', 3))); torch.set_grad_enabled(False); OP = 1901858568; B = torch.load(f'{HERE}/{TAG}/d{PART}.pt', map_location='cpu', weights_only=False); S = torch.load(os.environ.get('STATE', f'{HERE}/{TAG}_state.pt'), map_location='cpu', weights_only=False); arms = torch.load(f'{HERE}/{TAG}/now.pt', map_location='cpu', weights_only=False)['arms']; assert S['part'] == PART, (S['part'], PART)
WHO = [m for m, a in enumerate(arms) if a.startswith('=') and (ONLY is None or m in ONLY)]; M = len(WHO); birth = {k: v[0].float() for k, v in J.load([os.environ['BIRTH']]).items()} if os.environ.get('BIRTH') else None; P = {k: torch.stack([(birth if birth is not None else B[m])[k].float() for m in WHO]) for k in B[WHO[0]]} if birth is None or set(birth) >= set(B[WHO[0]]) else None; assert P is not None, 'the brain of birth lacks some links'
n = M * N; rep = lambda x: x.repeat_interleave(N, 0); at = [next(v for (t_, j), v in S['homes'].items() if j == m) for m in WHO]; same = (torch.arange(n) % N) < N // 2; t0 = time.time()
def home(seed):
    w = I.WORLDS['='](n, torch.Generator().manual_seed(seed), True); w.floor, w.harm = .2, 1.
    for x in ('role', 'o', 'k', 'mean', 'heard', 'met', 'quiet'): setattr(w, x, rep(torch.stack([a[x] for a in at])))
    w.store = rep(S['store'][WHO]).float(); return w
def live(w, st, felt, T, tally=None):
    ev = lambda x: x.view(M, N, *x.shape[1:]).float()
    for t in range(T):
        w.sense(); st = H.napped(st, w.nap.view(M, N)); look = w.look.clone(); lg, _, _, st = J.beat(P, ev(look), ev(w.store), ev(w.lamp), ev(w.sound), ev(felt), st, OP); a = lg.reshape(n, 4).argmax(1); e = w.step(a)[1]; felt = J.felt_of(look, e, a, w.savour, torch.ones(n))
        if tally is not None and t + 1 in (600, 1800, 3600): tally.append((w.asked.clone(), w.hit.clone()))
    return st, felt
st0 = tuple(x[WHO].repeat_interleave(N, 1) if x.shape[1] == 1 else None for x in S['st']); assert all(x is not None for x in st0); felt0 = rep(S['felt'][WHO]); nap = lambda st: (torch.zeros_like(st[0]), *st[1:])
print(time.strftime('%F %T'), TAG, 'part', PART, 'night', HRS, 'hours,', N, 'lives a copy', '| links of birth' if birth is not None else '', flush=True)
for way in ('now', 'links', 'night'):
    w = home(SEED); st, felt = nap(st0), felt0.clone()
    if way == 'links': st, felt = J.fresh(M, N, opts=OP), torch.zeros(n, 17)
    if way == 'night': k = w.haz.clone(); w.haz[:] = 0; st, felt = live(w, st, felt, int(HRS * 3600) // 300 * 300); w.haz = k; st = nap(st)
    w.k = torch.where(same, w.k, 3 - w.k); w.asked[:], w.hit[:], w.gone[:] = 0, 0, False; T = []; live(w, st, felt, 3600, T); T = [(torch.zeros(n), torch.zeros(n))] + [(a.float(), h.float()) for a, h in T]
    for j, span in enumerate(('0-10 min ', '10-30 min', '30-60 min')):
        a, h = T[j + 1][0] - T[j][0], T[j + 1][1] - T[j][1]; A, B_ = a.view(M, N), h.view(M, N); s_, r_ = same.view(M, N)[0], ~same.view(M, N)[0]; f = lambda q: B_[:, q].sum(1) / A[:, q].sum(1).clamp(min=1); d = f(s_) - f(r_)
        print(f"  {way:5s} {span} | order as yesterday / turned round, a copy: {' '.join('%.2f/%.2f' % (x, y) for x, y in zip(f(s_).tolist(), f(r_).tolist()))} | all: {float(f(s_).mean()):.3f} / {float(f(r_).mean()):.3f}, difference {float(d.mean()):+.3f} (standard error over {M} copies {float(d.std() / M ** .5) if M > 1 else 0:.3f})", flush=True)
print('   copies:', ' '.join(f"{arms[m]} (copy {m}, round {int(at[i]['k'])})" for i, m in enumerate(WHO)), f'| {time.time() - t0:.0f} s')
