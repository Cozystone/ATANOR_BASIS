"""price_way.py LIVES HOUSES SEED (12-30 11:48 KST, speech, asked by the lead at 11:43): THE LAW OF THE EYE, ASKED OF "HOW".   No brain, no card.
The law: a quick sheet guesses what will come ; what it guessed wrong is written into it at once, and is laid back through it, a little, upon the slow links in front of it: here those links are WHAT SHE ASKS WITH (the key).
x = what she sees and feels now (the thing's look 8 ; where it is 3 ; did her hand just slide off it 1 ; how full 1 ; what she did a look ago 3) and what she does (again | rests | another thing: 3), nineteen numbers.   y = did it open, what did it taste like.
House      one way opens its glasses: again | rest | another thing first (by lot).  Everything else is new at every glass.   Between two glasses BUSY looks of other life: things that lie open, touched or not: they feed or do not, whatever the way of the house is.
Hand       at a glass she does what she guesses will open it (the best of three guesses ; when they are nearly alike, by lot) until it opens.
sheet      cells: x by itself (every number times every other, and one), STAY of it stays a look, a new thing is written wholly, a known one a fifth (as her ear's sheet).
key        A, 19 by 19 (or half: birth + A), a life.   still: it never changes.
Read       right at the first go, at the 2nd to 4th glass of a house (chance .33 ; a note "do again what opened the last one": 1.00), by how many houses were lived.   The first glass of a house: .33 for everybody.
yoked      her glasses open after a number of goes by lot, whatever she does: then no way is right, and "right" is what opened the glass before"""
import sys, os, numpy as np; N, H, SEED = (int(x) for x in sys.argv[1:4]); i = np.arange(N); un = lambda x: x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-9); NZ, NS = int(os.environ.get('NZ', 0)), float(os.environ.get('NS', 1.5)); D = 19 + NZ; BUSY, GL = int(os.environ.get('BUSY', 8)), int(os.environ.get('GLASSES', 4)); E3 = np.eye(3)
def run(eta=.1, stay=.999, half=True, quad=True, yoked=False, acts=1., given=False):
    noise = lambda: NS * un(r.randn(N, NZ)) if NZ else np.zeros((N, 0))
    r = np.random.RandomState(SEED); A = np.tile(np.eye(D), (N, 1, 1)); C = (D + 1) ** 2 if quad else D + 1; Q = np.zeros((N, 2, C)); right = np.zeros((H, GL)); goes = np.zeros((H, GL)); par = []
    Gv = np.diag(np.array([0.] * 11 + [2.] + [0.] * 4 + [2.] * 3 + [0.] * NZ)); eff = lambda: np.tile(Gv, (N, 1, 1)) if given else (lambda B: B * D ** .5 / np.linalg.norm(B, axis=(1, 2), keepdims=True))(A + np.eye(D)) if half else A
    def cell(z): c = np.concatenate([z, np.ones(z.shape[:-1] + (1,))], -1) / 2 ** .5; return (c[..., :, None] * c[..., None, :]).reshape(z.shape[:-1] + (C,)) if quad else c
    def see(x): return un(np.einsum('nij,n...j->n...i', eff(), x))
    def learn(x, y, on):
        nonlocal A, Q
        z = see(x); u = cell(z); p = np.einsum('nqc,nc->nq', Q, u); e = (y - p) * on[:, None]
        if quad: Qm = Q.reshape(N, 2, D + 1, D + 1); c_ = np.concatenate([z, np.ones((N, 1))], 1) / 2 ** .5; b = np.einsum('nq,nqjk,nk->nj', e, Qm + Qm.transpose(0, 1, 3, 2), c_)[:, :D] / 2 ** .5
        else: b = np.einsum('nqc,nq->nc', Q, e)[:, :D] / 2 ** .5
        b = b - z * (z * b).sum(1, keepdims=True); xu = un(x)
        if eta: A = A + eta * b[:, :, None] * xu[:, None]; A = A * D ** .5 / np.linalg.norm(A, axis=(1, 2), keepdims=True)
        kn = 1 - np.minimum(np.abs(e).max(1), 1); Q = stay * Q + (.2 + .8 * (1 - kn))[:, None, None] * e[:, :, None] * u[:, None]
    for h in range(H):
        law = r.randint(0, 3, N); Q *= 0; did = r.randint(0, 3, N); lastopen = np.full(N, -1)
        for g in range(GL):
            for _ in range(BUSY):      # other life: a thing lies open ; touched: food or not ; rested: nothing
                a = r.randint(0, 3, N); food = r.rand(N) < .4; x = np.concatenate([un(r.randn(N, 8)), E3[r.randint(0, 3, N)], np.zeros((N, 1)), r.rand(N, 1), E3[did], acts * E3[a], noise()], 1); y = np.stack([np.zeros(N), (food & (a != 1)) * 1.], 1); learn(x, y, np.ones(N)); did = a
            shut = np.ones(N, bool); clock = r.randint(1, 4, N); first = np.zeros(N); n_ = np.zeros(N); s = np.concatenate([un(r.randn(N, 8)), E3[r.randint(0, 3, N)], np.ones((N, 1)), r.rand(N, 1)], 1); nz = noise()
            for go in range(6):
                X = np.stack([np.concatenate([s, E3[did], acts * np.tile(E3[a], (N, 1)), nz], 1) for a in range(3)], 1); q = np.einsum('nc,nkc->nk', Q[:, 0], cell(see(X))) + .05 * r.randn(N, 3); a = q.argmax(1); ok = (a == law) if not yoked else (go + 1 >= clock); ok = ok & shut
                if go == 0: first = (a == (law if not yoked else lastopen)) * 1.
                learn(X[i, a], np.stack([ok * 1., ok * 1.], 1), shut * 1.); n_ += shut; lastopen = np.where(ok, a, lastopen); did = np.where(shut, a, did); shut &= ~ok
            right[h, g] = first.mean(); goes[h, g] = n_.mean()
        w = np.linalg.norm(eff(), axis=1); par.append([w[:, :8].mean(), w[:, 8:11].mean(), w[:, 11].mean(), w[:, 12].mean(), w[:, 13:16].mean(), w[:, 16:19].mean(), w[:, 19:].mean() if NZ else 0])
    return right, goes, np.array(par)
f = lambda v: ' '.join('%.2f' % x for x in v)
if __name__ == '__main__':
    print(f'{N} lives, {H} houses of {GL} glasses, {BUSY} looks of other life before each, dice {SEED}'); cut = [0, 1, 2, 4, 8, 16, 32, 64]; cut = [c for c in cut if c < H] + [H]
    for nm, kw in [q for q in (('key learns .1', dict()), ('key learns .3', dict(eta=.3)), ('key still', dict(eta=0)), ('yoked, key learns .1', dict(yoked=True)), ('act said softly, .1', dict(acts=.4)), ('act said softly, .3', dict(acts=.4, eta=.3)), ('act said softly, still', dict(acts=.4, eta=0)), ('the key given', dict(given=True, eta=0))) if not os.environ.get('ONLY') or q[0] in os.environ['ONLY'].split('|')]:
        R, G, P = run(**kw); print(f'{nm:26s} right at the first go, glasses 2 to {GL}, houses {" ".join(f"{a + 1}-{b}" for a, b in zip(cut, cut[1:]))}: ' + f([R[a:b, 1:].mean() for a, b in zip(cut, cut[1:])]) + ' | first glass ' + f([R[a:b, 0].mean() for a, b in zip(cut, cut[1:])]) + ' | goes ' + f([G[a:b, 1:].mean() for a, b in zip(cut, cut[1:])]) + f' | how much counts in the end: look {P[-1][0]:.2f} place {P[-1][1]:.2f} slid {P[-1][2]:.2f} belly {P[-1][3]:.2f} before {P[-1][4]:.2f} act {P[-1][5]:.2f} the rest {P[-1][6]:.2f}', flush=True)
