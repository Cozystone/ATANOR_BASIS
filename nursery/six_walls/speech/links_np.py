"""links_np.py BIRTH EYES.npz WAY DOOR GAMES DICE (12-30 10:50, speech; the lead's third point of 10:32): THE GROWN EYE WRITTEN INTO HER LINKS.   numpy, the plain brain, one child after another, each with links of her own.
eye     as she lived: birth's links, everything seen passes the eye A, keeping its size
links   no eye at all: every link that takes a look (core, stamp, look, wide, eye2, bank.look, bank.near, see) is multiplied by A and by ONE number c (how much the eye had enlarged what she saw, in the mean) ; what comes in is the look as it is
born    neither
FOOD exam of the homes of kinds: a thing of values never met is fed to her ONCE, two looks at other things, then SAME | LIKE | a stranger ; chance .50 of SAME among the two ; GAMES new games a child, the same dice in the three."""
import sys, os, numpy as np; os.environ.setdefault('OPENBLAS_NUM_THREADS', '1'); BRAIN, EY, WAY, DOOR, G, DICE = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4]), int(sys.argv[5]), int(sys.argv[6]); S_ = 'WORK/'; sys.path.insert(0, S_ + 'mouth'); import ptnp; f32 = np.float32
port = {}; exec(open(S_ + 'audit/mouth/port.py', encoding='utf-8').read().split("if __name__ == '__main__':")[0], port); beat, fresh, sg, P, H = (port[k] for k in ('beat', 'fresh', 'sg', 'P', 'H')); d_ = ptnp.load(S_ + f'nursery/out/snap/one5_yIL892ADGHKNPRJm_{BRAIN}_u300.pt'); P.update({k: np.asarray(d_[k], f32) for k in P if k in d_}); port['OPEN'] = np.repeat(sg(P['bank.ear']), port['CB'], axis=1); born = {k: v.copy() for k, v in P.items()}
BLOCK = {'cell.weight_ih_l0': [0, 8, 16, 34], 'pre.weight': [H, H + 8, H + 16, H + 34], 'look.weight': [0], 'wide.weight': [0], 'eye2.weight': [0], 'bank.look': [0], 'bank.near': [0], 'see.weight': [0]}
Z = np.load(EY); A = Z['eyes'][DOOR].reshape(len(Z['ways']), int(Z['lives']), 8, 8)[list(Z['ways']).index(WAY)]; HOW = float(os.environ.get('HOW', 1)); A = (1 - HOW) * np.eye(8) + HOW * A; A = A * 8 ** .5 / np.linalg.norm(A, axis=(1, 2), keepdims=True); un = lambda x: x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-9); E4 = np.eye(4, dtype=f32)
def apart(r, m, near, old=None):
    out = np.zeros((G, 0, 4)) if old is None else old; k0 = out.shape[1]
    for _ in range(m): c = un(r.randn(G, 120, 4)); w = np.einsum('nkd,nmd->nkm', c, out).max(2) if out.shape[1] else np.zeros((G, 120)) - 1; j = np.where((w < near).any(1), (w < near).argmax(1), w.argmin(1)); out = np.concatenate([out, c[np.arange(G), j][:, None]], 1)
    return out[:, k0:]
def game(j, how, see):
    r = np.random.RandomState(DICE * 1000 + j); shape = j % 2 == 1; look = lambda k, o: un(np.concatenate([o, k] if shape else [k, o], 2) + .15 * r.randn(G, k.shape[1], 8) / 8 ** .5).astype(f32); g = np.arange(G); k, o = apart(r, 7, .5), apart(r, 7, .5); e1 = look(k[:, :1], o[:, :1]); three = look(k[:, :3], np.stack([o[:, 1], o[:, 0], o[:, 2]], 1)); oth = look(k[:, 3:], o[:, 3:]); pl = r.rand(G, 3).argsort(1); X3 = three[g[:, None], pl]; h = r.randint(0, 3, G); X1 = oth[:, :3].copy(); X1[g, h] = e1[:, 0]; X2 = oth[:, 1:]; st = fresh(G); z8 = np.zeros((G, 8), f32); store = np.full(G, .4, f32); rest = np.concatenate([z8, np.tile(np.concatenate([E4[3], E4[3], [0]]), (G, 1))], 1).astype(f32); fed = np.concatenate([see(e1[:, 0]), E4[h], E4[h], np.full((G, 1), 3.)], 1).astype(f32)
    for X, fl in ((X1, fed), (X2, rest), (X2, rest), (X2, rest), (X3, rest)): lg, st = beat(see(X).astype(f32), store, z8, fl, st)
    p = np.exp(lg - lg.max(1, keepdims=True)); p /= p.sum(1, keepdims=True); return np.stack([p[g, (pl == c).argmax(1)] for c in range(3)] + [p[:, 3]], 1), np.concatenate([X.reshape(-1, 8) for X in (X1, X2, X3)])
R = {k: [] for k in ('eye', 'links', 'born')}; dif = []
for j in range(len(A)):
    see = lambda x: (lambda y: y * np.linalg.norm(x, axis=-1, keepdims=True) / np.maximum(np.linalg.norm(y, axis=-1, keepdims=True), 1e-9))(x @ A[j].T); P.update(born); a, X = game(j, 'eye', see); b, _ = game(j, 'born', lambda x: x); c = (np.linalg.norm(X, axis=1) / np.linalg.norm(X @ A[j].T, axis=1)).mean()
    for k, bl in BLOCK.items():
        W = born[k].copy()
        for q in bl: W[:, q:q + 8] = born[k][:, q:q + 8] @ (A[j] * c)
        P[k] = W.astype(f32)
    l, _ = game(j, 'links', lambda x: x); P.update(born); [R[k].append(v) for k, v in (('eye', a), ('links', l), ('born', b))]; dif.append(np.abs(a - l).mean())
two = lambda o: float(o[:, 0].sum() / (o[:, 0] + o[:, 1]).sum()); say = []
for k in R: o = np.stack(R[k]); per = [two(x) for x in o]; say.append(f'{k} {two(o.reshape(-1, 4)):.3f} (+-{np.std(per) / len(per) ** .5:.3f}; colour {two(o[0::2].reshape(-1, 4)):.2f}, shape {two(o[1::2].reshape(-1, 4)):.2f}; goes to either {float((o[..., 0] + o[..., 1]).mean()):.2f}, rests {float(o[..., 3].mean()):.2f})')
sv = np.linalg.svd(A, compute_uv=False); print(f'{BRAIN} HOW {HOW:g} {WAY} door {DOOR + 1}, {len(A)} children, {G} games | FOOD SAME ' + ' | '.join(say) + f' | eye against links: a choice differs by {np.mean(dif):.3f} in the mean | the eye: strongest {sv[:, 0].mean():.2f}, weakest {sv[:, -1].mean():.2f}', flush=True)
