"""makes kinds_life11.py out of kinds_life10.py:
`half` (na's finding, 12-30 11:09: a half-moved eye loses nothing of childhood): all the lessons go into the eye A as before, but she looks through (birth + A), so that what is closed is never wholly closed.
MEAN: what the kind is made of after every turn of the world (SWAPS homes): ''  the two halves, back and forth | eight  any four of eight directions, never the same four twice in a life | new  a wholly new turning of the eight numbers every time, nothing shared (ga's test, 11:00)."""
s = open('kinds_life10.py', encoding='utf-8').read()
def one(a, b, c=1):
    global s; assert s.count(a) == c, (s.count(a), a[:90]); s = s.replace(a, b)
one("TRUE_ = has('true');", "TRUE_ = has('true'); HALF = has('half'); MEAN = E('MEAN', ''); eff = lambda L: np.where(HALF.reshape(-1, *[1] * (L.ndim - 1)), (np.eye(8) + L) * 8 ** .5 / np.linalg.norm(np.eye(8) + L, axis=(-2, -1), keepdims=True), L);")
one("def look(k, o): x = np.where(shape_is[:, None, None], np.concatenate([o, k], 2), np.concatenate([k, o], 2)); return", """r2 = np.random.RandomState(SEED + 5); IDX = np.where(shape_is[:, None], [4, 5, 6, 7, 0, 1, 2, 3], np.arange(8)[None]); import itertools; C70 = np.array(list(itertools.combinations(range(8), 4))); ORD = np.stack([r2.permutation(70) for _ in range(N)])
def rel(m): a = C70[ORD[:, m % 70]]; return np.stack([np.concatenate([x, [d for d in range(8) if d not in set(x)]]) for x in a])
if MEAN == 'eight': IDX = rel(0)
def look(k, o):
    v = np.concatenate([k, o], 2); x = np.zeros_like(v); np.put_along_axis(x, np.broadcast_to(IDX[:, None], v.shape), v, 2); return""")
s = s.replace("; return un1(np.einsum('nij,nmj->nmi', TURN, x)", "; return un1(np.einsum('nij,nmj->nmi', TURN, x)")
one("z = un1(np.einsum('nkij,nj->nki', B['Lk'], tx.astype(float)));", "z = un1(np.einsum('nkij,nj->nki', eff(B['Lk']), tx.astype(float)));")
one("B['Lk'] = Lk; B['L'] = Lk[i, h9]", "B['Lk'] = Lk; B['L'] = np.where(TRUE_[:, None, None], B['L'], eff(Lk[i, h9]))")
one("    global kinds, others, word, X6, O6, shape_is\n    if h_ == SWAP or SWAPS and h_ % SWAPS == 0: shape_is = ~shape_is\n", """    global kinds, others, word, X6, O6, shape_is, IDX, TURN
    if h_ == SWAP or SWAPS and h_ % SWAPS == 0:
        if MEAN == 'eight': IDX = rel(h_ // SWAPS)
        elif MEAN == 'new': TURN = np.linalg.qr(r2.randn(N, 8, 8))[0]
        else: shape_is = ~shape_is; IDX = np.where(shape_is[:, None], [4, 5, 6, 7, 0, 1, 2, 3], np.arange(8)[None])
""")
one("si_ = same(shape_is.astype(float)); half_ = np.concatenate([np.repeat(1 - si_[:, None], 4, 1), np.repeat(si_[:, None], 4, 1)], 1);", "half_ = np.zeros((N, 8)); np.put_along_axis(half_, IDX[:, :4], 1., 1); half_ = same(half_);")
one("HALF = has('half');", "HALF = has('half'); STRANGE = has('strange');")      # na, 11:16: an eye moved just as far, but in another life: put before her at the exam only
one("            B = {a: cp(b) for a, b in keep.items()}; B['pend']", "            B = {a: cp(b) for a, b in keep.items()}\n            if STRANGE.any():\n                for q_ in ('L', 'Lk'): v_ = B[q_].reshape(M, N, *B[q_].shape[1:]); B[q_] = np.where(STRANGE.reshape(-1, *[1] * (B[q_].ndim - 1)), np.roll(v_, 1, 1).reshape(B[q_].shape), B[q_])\n            B['pend']")
s = s.replace('mouth/klife10_', 'mouth/klife11_'); one("turns at every {SWAPS} homes,", "turns at every {SWAPS} homes ({MEAN or 'two halves'}),")
open('kinds_life11.py', 'w', encoding='utf-8').write(s)
