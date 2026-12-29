"""seat maker, 12-30 06:52: how many names does ONE sheet of the ear hold when every saying is another person's?  numpy only, no brain.  A life has S tables with three things each (3, 6, 9, 12, 24 names), visits go round the tables, 64 looks each, two rounds; as in sheets_np.py .6 of the looks touch a thing and its name is said at the next look by one of 60 people never met.
Asked: (1) back at a table, before anything is touched there: called for one of its three things, which does the sheet point at?  (2) in the middle of a visit (look 32), three calls for every life.  Nothing is written while called."""
import numpy as np, time, sys; H = 'WORK/maker/'; t0 = time.time(); r = np.random.default_rng(11); N, T = 200, 64; ix = np.arange(N)
q = np.load(H + 'ear/voices_one.npz'); ln = np.load(H + 'ear/one_ear.npz'); ok = q['ok'] & np.isin(q['who'], q['exam_people']); rows = [np.where((q['word'] == w) & ok)[0] for w in range(int(q['word'].max()) + 1)]; rows = [x for x in rows if len(x) >= 10]; Z8 = 1.4 * q['z']; X = q['shape'] - ln['mean']; X = 1.4 * X / np.linalg.norm(X, axis=1, keepdims=True)
e = np.load(H + 'eye/codes_e2_eye_t21.pt.npz'); FZ, FL = e['z'].astype(np.float32), e['l'].astype(int); GOOD = np.where(FL.min(1) >= 12)[0]; n1 = lambda x: x / np.sqrt((x * x).sum(-1, keepdims=True) + .01); two = lambda x: (n1(x)[..., :, None] * n1(x)[..., None, :]).reshape(*x.shape[:-1], -1); cube = lambda x: (two(x)[..., :, None] * n1(x)[..., None, :]).reshape(*x.shape[:-1], -1)
class One:
    def __init__(s, name, cells=two, step=.2, lam=None, keep=.999, D=8, out=0.): s.__dict__.update(name=name, cells=cells, step=step, lam=lam, kp=keep, D=D, out=out); s.c_ = cells(np.zeros((1, 8), np.float32)).shape[1]
    def birth(s): s.Q = np.zeros((N, s.D, s.c_), np.float32); s.P = np.tile(np.eye(s.c_, dtype=np.float32) / s.lam, (N, 1, 1)) if s.lam else None
    def write(s, felt, snd, on):
        u = s.cells(felt) * on[:, None]; err = snd - (s.Q @ u[..., None])[..., 0]
        if s.lam: Pu = (s.P @ u[..., None])[..., 0]; k = Pu / (1 + (u * Pu).sum(1, keepdims=True)); s.P -= k[:, :, None] * Pu[:, None]; s.P += s.out * u[:, :, None] * u[:, None]
        else: k = s.step * u
        s.Q = s.Q * s.kp + err[:, :, None] * (k * on[:, None])[:, None]
    def ask(s, look, snd): own = np.einsum('ndc,nkc->nkd', s.Q, s.cells(look)); return (n1(own) * n1(snd)[:, None]).sum(2)
LIST = [One('a fifth a hearing (as it is)'), One('a fifth, 128 numbers', D=128), One('sure, 128, nothing less sure again', lam=1., keep=1., D=128), One('sure, 128, a heard address less sure by .1', lam=1., keep=1., D=128, out=.1), One('sure, 128, by .03', lam=1., keep=1., D=128, out=.03), One('sure, 8 numbers, by .1', lam=1., keep=1., out=.1)]
print(len(rows), 'words;', len(GOOD), 'scenes', flush=True)
for S in (3, 4, 8):
    [s.birth() for s in LIST]; f = GOOD[np.stack([r.permutation(len(GOOD))[:S] for _ in range(N)])]; word = r.random((N, len(rows))).argsort(1)[:, :3 * S].reshape(N, S, 3) if 3 * S <= len(rows) else None; P1, P8 = np.zeros((N, S, 3, 128)), np.zeros((N, S, 3, 8)); back = np.zeros((len(LIST) + 2, 4)); mid = np.zeros_like(back); nb = np.zeros(4); rounds = max(2, 4 // S)
    if word is None: print('too few words for', S); continue
    say = lambda w: np.array([rows[a][r.integers(len(rows[a]))] for a in w])
    def ask(tab, base, into, rd):
        for k in range(3):
            rec = say(word[ix, tab, k]); o = r.random((N, 3)).argsort(1); look = base[ix[:, None], o]
            for j, s in enumerate(LIST): into[j, rd] += (o[ix, s.ask(look, Z8[rec] if s.D == 8 else X[rec]).argmax(1)] == k).sum()
            for j, (P, y) in enumerate(((P8, Z8), (P1, X))): p = P[ix, tab]; into[len(LIST) + j, rd] += (((p / np.maximum(np.linalg.norm(p, axis=2, keepdims=True), 1e-9)) * y[rec][:, None]).sum(2).argmax(1) == k).sum()
    for rd in range(rounds):
        for tab in range(S):
            sc = f[:, tab]; end = FL[sc].min(1) - 1; at = (r.random(N) * (end + 1)).astype(int); felt, met = np.zeros((N, 8), np.float32), np.full(N, -1); food = r.integers(0, 3, N); view = lambda: FZ[sc[:, None], np.arange(3)[None], at[:, None]]
            if rd: ask(tab, view(), back, rd)
            for t in range(T):
                x = np.abs(at + r.integers(-4, 5, N)); at = np.maximum(np.where(x > end, 2 * end - x, x), 0); base = view(); on = met >= 0; rec = say(word[ix, tab, np.maximum(met, 0)])
                for s in LIST: s.write(felt, (Z8[rec] if s.D == 8 else X[rec]) * on[:, None], on.astype(np.float32))
                P1[ix[on], tab, met[on]] += X[rec][on]; P8[ix[on], tab, met[on]] += Z8[rec][on]; g = r.random(N); food = np.where(r.random(N) < 1 / 21, (food + r.integers(1, 3, N)) % 3, food); met = np.where(g < .36, food, np.where(g < .48, (food + 1) % 3, np.where(g < .6, (food + 2) % 3, -1))); felt = np.where((met >= 0)[:, None], base[ix, np.maximum(met, 0)], 0.).astype(np.float32)
                if t == 32: ask(tab, base, mid, rd)
        nb[rd] = N * 3 * S
    print(f'--- {3 * S} names on {S} tables, {rounds} rounds | {time.time() - t0:.0f} s', flush=True)
    for name, b, m in zip([s.name for s in LIST] + ['mean by one who knows which is which, 8', '   the same, 128 numbers'], back, mid): print(f'{name:42s} middle of a visit, by rounds ' + ' '.join(f'{m[k] / nb[k]:.2f}' for k in range(rounds)) + '   back at the table, nothing touched yet ' + ' '.join(f'{b[k] / nb[k]:.2f}' for k in range(1, rounds)), flush=True)
