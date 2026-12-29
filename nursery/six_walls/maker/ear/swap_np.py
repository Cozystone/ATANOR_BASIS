"""seat maker, 12-30 06:56: how soon does ONE sheet of the ear follow when names change?  numpy only.  As many_np.py: S tables of three things, two rounds; then at every table two of the three things swap names.  Asked for one of the two that were swapped, after so many more hearings of names at that table (each saying another person's).  Two choices matter: the new name's thing, or the old one."""
import numpy as np, time; H = 'WORK/maker/'; t0 = time.time(); r = np.random.default_rng(12); N, T = 200, 64; ix = np.arange(N)
q = np.load(H + 'ear/voices_one.npz'); ln = np.load(H + 'ear/one_ear.npz'); ok = q['ok'] & np.isin(q['who'], q['exam_people']); rows = [np.where((q['word'] == w) & ok)[0] for w in range(int(q['word'].max()) + 1)]; rows = [x for x in rows if len(x) >= 10]; Z8 = 1.4 * q['z']; X = q['shape'] - ln['mean']; X = 1.4 * X / np.linalg.norm(X, axis=1, keepdims=True)
e = np.load(H + 'eye/codes_e2_eye_t21.pt.npz'); FZ, FL = e['z'].astype(np.float32), e['l'].astype(int); GOOD = np.where(FL.min(1) >= 12)[0]; n1 = lambda x: x / np.sqrt((x * x).sum(-1, keepdims=True) + .01); two = lambda x: (n1(x)[..., :, None] * n1(x)[..., None, :]).reshape(*x.shape[:-1], -1)
class One:      # out: every hearing the certainty fades by so much (P grows), so that the new counts more than the old ; top: never less sure than at birth
    def __init__(s, name, step=.2, lam=None, keep=.999, D=8, out=0.): s.__dict__.update(name=name, step=step, lam=lam, kp=keep, D=D, out=out)
    def birth(s): s.Q = np.zeros((N, s.D, 64), np.float32); s.P = np.tile(np.eye(64, dtype=np.float32) / s.lam, (N, 1, 1)) if s.lam else None
    def write(s, felt, snd, on):
        u = two(felt) * on[:, None]; err = snd - (s.Q @ u[..., None])[..., 0]
        if s.lam:
            Pu = (s.P @ u[..., None])[..., 0]; k = Pu / (1 + (u * Pu).sum(1, keepdims=True)); s.P -= k[:, :, None] * Pu[:, None]
            if s.out: s.P += s.out * u[:, :, None] * u[:, None]      # what was just heard is a little less sure again: only this address, not the others
        else: k = s.step * u
        s.Q = s.Q * s.kp + err[:, :, None] * (k * on[:, None])[:, None]
    def ask(s, look, snd): own = np.einsum('ndc,nkc->nkd', s.Q, two(look)); return (n1(own) * n1(snd)[:, None]).sum(2)
LIST = [One('a fifth a hearing (as it is)'), One('a fifth, 128 numbers', D=128), One('knows what it knows, 128', lam=1., keep=1., D=128), One('the same, a heard address less sure by .02', lam=1., keep=1., D=128, out=.02), One('by .05', lam=1., keep=1., D=128, out=.05), One('by .1', lam=1., keep=1., D=128, out=.1), One('by .2', lam=1., keep=1., D=128, out=.2), One('by .1, eight numbers', lam=1., keep=1., out=.1)]; AT = (0, 4, 8, 16, 32, 64, 128)
for S in (1, 3, 4):
    [s.birth() for s in LIST]; f = GOOD[np.stack([r.permutation(len(GOOD))[:S] for _ in range(N)])]; word = r.random((N, len(rows))).argsort(1)[:, :3 * S].reshape(N, S, 3); say = lambda w: np.array([rows[a][r.integers(len(rows[a]))] for a in w]); back = np.zeros(len(LIST)); nb = 0; after = np.zeros((len(LIST), len(AT))); still = np.zeros((len(LIST), len(AT))); heard = np.zeros(len(AT)); na = 0
    def ask(tab, base, into, ks, j_):
        for k in ks:
            rec = say(word[ix, tab, k]); o = r.random((N, 3)).argsort(1); look = base[ix[:, None], o]
            for j, s in enumerate(LIST): into[(j,) + j_] += (o[ix, s.ask(look, Z8[rec] if s.D == 8 else X[rec]).argmax(1)] == k).sum()
    for rd in range(3):
        for tab in range(S):
            sc = f[:, tab]; end = FL[sc].min(1) - 1; at = (r.random(N) * (end + 1)).astype(int); felt, met = np.zeros((N, 8), np.float32), np.full(N, -1); view = lambda: FZ[sc[:, None], np.arange(3)[None], at[:, None]]; n_ = np.zeros(N)
            if rd: ask(tab, view(), back, range(3), ()); nb += 3 * N
            if rd == 2: word[:, tab] = word[:, tab][:, [1, 0, 2]]
            for t in range(T if rd < 2 else 2 * T + 60):
                x = np.abs(at + r.integers(-4, 5, N)); at = np.maximum(np.where(x > end, 2 * end - x, x), 0); base = view(); on = met >= 0; rec = say(word[ix, tab, np.maximum(met, 0)])
                for s in LIST: s.write(felt, (Z8[rec] if s.D == 8 else X[rec]) * on[:, None], on.astype(np.float32))
                n_ += on; met = np.where(r.random(N) < .6, r.integers(0, 3, N), -1); felt = np.where((met >= 0)[:, None], base[ix, np.maximum(met, 0)], 0.).astype(np.float32)
                if rd == 2:
                    for a, x_ in enumerate(AT):
                        if t == int(x_ / .6) + (x_ > 0): ask(tab, base, after, (0, 1), (a,)); ask(tab, base, still, (2,), (a,)); heard[a] += n_.mean() / S
    print(f'--- {3 * S} names, {S} tables | after so many hearings since the swap: ' + ' '.join(f'{x:.0f}' for x in heard) + f' | {time.time() - t0:.0f} s')
    for s, b, a, c in zip(LIST, back, after, still): print(f'{s.name:44s} back at a table {b / nb:.2f} | swapped: goes to the new one ' + ' '.join(f'{x / (2 * N * S):.2f}' for x in a) + ' | the one that kept its name ' + ' '.join(f'{x / (N * S):.2f}' for x in c), flush=True)
