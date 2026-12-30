"""ear_grow.py (12-30 09:40, speech): is the tenth name quicker than the first?  REAL voices (Google Speech Commands v2, 35 words, 160 people; 128 numbers a word, nothing learnt).  No brain yet: the ear alone.
She lives with names, one after another; each is heard HE times, by HE different people, while the thing lies in her hand: so she knows which hearings are one name.  What differs between two hearings of ONE name means nothing here: the ear grows deaf to it, by one law
      P <- P - (P d)(P d)' / (1 + d' P d) ,   d = what she hears less what she expected of this name ,   P at birth = 1 / (AL x usual size)       (AL: how many hearings the birth is worth)
Then a NEW name is given ONCE by a person never heard before, together with two (or nine) other new ones, and another person never heard before calls one of them: which?
ways   born: nothing grows      heard: she grows deaf to whatever varies in all she hears (no names needed)      named: the law above
       person: she was raised where a name belongs to the PERSON who speaks, whatever the word (the same law; d = less what she expected of this person)
exams  words: the same word by another person      persons: the same person with another word
python ear_grow.py LIVES SEED   env HE AL HUM (a hum in the room: so much noise in a few of the 128, drawn for each home)"""
import os, sys, time, numpy as np; t0 = time.time(); N, SEED = int(sys.argv[1]), int(sys.argv[2]); E = os.environ.get; HE, HUM = int(E('HE', 8)), float(E('HUM', 0)); ALS = [float(x) for x in E('AL', '5,20,80').split(',')]; G = int(E('G', 300)); KS = [0, 1, 2, 3, 5, 8, 12, 18, 23]
V = np.load('WORK/maker/ear/voices_one.npz'); ok = V['ok']; X, W, P_ = V['shape'][ok].astype(np.float64), V['word'][ok].astype(int), V['who'][ok].astype(int); X = X / np.sqrt((X ** 2).mean()); at = np.full((35, P_.max() + 1), -1); at[W, P_] = np.arange(len(W)); un = lambda x: x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-9)
full = np.where((at >= 0).sum(0) >= 25)[0]; print(f'{len(X)} hearings, {len(full)} people who said most words')
def ask(Z, idx, rs, by, g):      # idx: rows (the thing that is named) x columns (who or what varies) of hearings; g things to choose from
    r, c = idx.shape; hit = tot = 0; T = np.stack([rs.permutation(r)[:g] for _ in range(G)]); C = np.stack([rs.permutation(c)[:g + 1] for _ in range(G)]); a = idx[T, C[:, :g]]; q = idx[T[:, 0], C[:, g]]; good = (a >= 0).all(1) & (q >= 0); s = np.einsum('ngd,nd->ng', Z[a[good]], Z[q[good]]); return (s.argmax(1) == 0).mean()
def grow(diffs, al):      # the law, one difference after another
    A = np.eye(128) * al + diffs.T @ diffs; return np.linalg.cholesky(np.linalg.inv(A) * al)      # the same as the law step by step
R = {}
for l in range(N):
    rs = np.random.RandomState(SEED * 1000 + l); ws, ps = rs.permutation(35), rs.permutation(full); lw, xw, lp, xp = ws[:23], ws[23:], ps[:len(ps) // 2], ps[len(ps) // 2:]; H = HUM * rs.randn(len(X), 6) @ (np.eye(128)[rs.permutation(128)[:6]]) if HUM else 0.; Y = X + H; iw, ip = at[np.ix_(xw, xp)], at[np.ix_(xw, xp)].T
    seqw = [[at[w, p] for p in rs.permutation(lp) if at[w, p] >= 0][:HE] for w in lw]; seqp = [[at[w, p] for w in rs.permutation(lw) if at[w, p] >= 0][:HE] for p in lp[:25]]
    def diffs(seq, k):
        d = []
        for s in seq[:k]: x = Y[s]; m = np.cumsum(x, 0)[:-1] / np.arange(1, len(s))[:, None]; j = np.arange(1, len(s)); d.append((x[1:] - m) * np.sqrt(j / (j + 1))[:, None])
        return np.concatenate(d) if d else np.zeros((0, 128))
    for k in KS:
        hw = np.concatenate([Y[s] for s in seqw[:k]]) if k else np.zeros((0, 128)); mu = hw.mean(0) if k else Y[np.concatenate(seqw)].mean(0) * 0 + X.mean(0); hp = np.concatenate([Y[s] for s in seqp[:k]]) if k else hw; mp = hp.mean(0) if k else mu
        for al in ALS:
            for name, L, m in (('born', None, mu), ('heard', grow(hw - mu, al) if k else None, mu), ('named', grow(diffs(seqw, k), al) if k else None, mu), ('person', grow(diffs(seqp, k), al) if k else None, mp)):
                if name == 'born' and al != ALS[0]: continue
                Z = un((Y - m) @ L) if L is not None else un(Y - m); r2 = np.random.RandomState(SEED * 1000 + l + 7); R.setdefault((name, al), {}).setdefault(k, []).append([ask(Z, iw, r2, 'w', 3), ask(Z, iw, r2, 'w', 10), ask(Z, ip, r2, 'p', 3), ask(Z, ip, r2, 'p', 10)])
print(f"{N} homes, {HE} hearings a name, hum {HUM:g} | a new name given once, then called by another person: right of 3 / of 10 (words), right of 3 / of 10 (persons), after so many names lived with: {KS} | {time.time() - t0:.0f} s")
for (name, al), d in sorted(R.items()):
    M = np.array([np.mean(d[k], 0) for k in KS]); s = np.std(np.array(d[KS[-1]]) - np.array(R[('born', ALS[0])][KS[-1]]), 0) / N ** .5; print(f"{name:7s} birth worth {al:3g} | words of 3: {' '.join('%.3f' % x for x in M[:, 0])} | of 10: {' '.join('%.3f' % x for x in M[:, 1])} | persons of 3: {' '.join('%.3f' % x for x in M[:, 2])} | of 10: {' '.join('%.3f' % x for x in M[:, 3])} | +- {s[1]:.3f} {s[3]:.3f}")
