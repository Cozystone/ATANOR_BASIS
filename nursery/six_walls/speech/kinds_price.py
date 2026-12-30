"""kinds_price.py (12-30 09:47, speech): do names teach her WHAT COUNTS AS THE SAME?   No mind, no brain; numpy.
A home has kinds.  A look (8 numbers) is made of two halves, turned by a turn drawn anew for every home: one half says the kind, the other is anybody's guess (as a cup may be red or blue).  Which half is the kind nobody can know at birth: it is drawn by lot.
She lives with names: every touch of a thing is named (the kind's name), the thing is each time another one of its kind.  The word calls up the picture it has so far (a fifth a hearing); what she sees less that picture is what does not matter:  P <- P - (P d)(P d)' / (1 + d' P d), P at birth 1 / AL.  She compares looks through the square root of P.
exam   a NEW kind: one of it is given once (named, or it fed her).  Then three lie there: another one of that kind | one that is like the first in the other half | a stranger.  Which is nearest?
ways   born (never changes) | names | looks only (d = look less the mean of all looks: no names) | names of the other home (there the other half was the kind)"""
import sys, time, numpy as np; N, SEED = int(sys.argv[1]), int(sys.argv[2]); t0 = time.time(); un = lambda x: x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-9); KIND, NOISE = 6, .15; rs = np.random.RandomState(SEED); A = [0, 1, 2, 3, 5, 8, 12, 20, 40, 80, 160]
far = lambda k: un(rs.randn(N, k, 4))
turn = np.linalg.qr(rs.randn(N, 8, 8))[0]; kinds = far(KIND)
def look(k, o): return un(np.einsum('nij,nj->ni', turn, np.concatenate([k, o], 1)) + NOISE * rs.randn(N, 8) / 8 ** .5)      # k: the half that is the kind, o: the other
def other(): return un(rs.randn(N, 4))
def exam(P):
    w, v = np.linalg.eigh(P); L = np.einsum('nij,nj,nkj->nik', v, np.sqrt(np.maximum(w, 0)), v); see = lambda x: un(np.einsum('nij,nj->ni', L, x)); hit = np.zeros(3)
    for _ in range(20): k, o = other(), other(); a = see(look(k, o)); c = np.stack([see(look(k, other())), see(look(other(), o)), see(look(other(), other()))], 1); hit += np.bincount(np.einsum('nd,ncd->nc', a, c).argmax(1), minlength=3)
    return hit / hit.sum()
for AL in (.3, 1., 3.):
    print(f'birth worth {AL:g}: right one | the one like it in the other half | the stranger, after so many named touches (six kinds in all): {A}')
    for way in ('born', 'names', 'looks only', 'names of the other home'):
        P = np.repeat(np.eye(8)[None] / AL, N, 0); R, cnt, mu = np.zeros((N, KIND, 8)), np.zeros((N, KIND)), np.zeros((N, 8)); out = []; i = np.arange(N); flip = way == 'names of the other home'
        for t in range(A[-1] + 1):
            if t in A: out.append(exam(P))
            j = rs.randint(0, KIND, N); o = other(); x = look(o, kinds[i, j]) if flip else look(kinds[i, j], o); d = x - R[i, j] if way != 'looks only' else x - mu; seen = cnt[i, j] > 0 if way != 'looks only' else np.full(N, t > 0); R[i, j] += np.where(cnt[i, j] > 0, .2, 1.)[:, None] * (x - R[i, j]); cnt[i, j] += 1; mu += (x - mu) / (t + 1)
            if way != 'born': Pd = np.einsum('nij,nj->ni', P, d) * seen[:, None]; P = P - Pd[:, :, None] * Pd[:, None] / (1 + (d * Pd).sum(1))[:, None, None]
        o = np.array(out); print(f"  {way:24s} " + ' '.join('%.2f' % x for x in o[:, 0]) + ' | ' + ' '.join('%.2f' % x for x in o[:, 1]) + ' | ' + ' '.join('%.2f' % x for x in o[[0, -1], 2]), flush=True)
print(f'{time.time() - t0:.0f} s')
