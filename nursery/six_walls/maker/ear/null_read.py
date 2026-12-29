# numbers only: what the reader's four sets of codes say (his file audit/senses/cut_codes.npz, read, not changed)
import numpy as np
q = np.load('WORK/audit/senses/cut_codes.npz'); w_, p_ = q['word'], q['who']; print({k: q[k].shape for k in q}, 'people', len(set(p_)))
def three(A, B, n=12000, seed=2, other=True):
    r = np.random.default_rng(seed); by = [np.where(w_ == w)[0] for w in range(24)]; ok = [w for w in range(24) if len(by[w]) >= 5]; h, own, oth = [], [], []
    while len(h) < n:
        a = r.permutation(ok)[:3]; i = r.choice(by[a[0]]); m = by[a[0]][(p_[by[a[0]]] != p_[i]) if other else (by[a[0]] != i)]
        if not len(m): continue
        j = r.choice(m); o = [r.choice(by[x]) for x in a[1:]]; v = [float(B[j] @ A[x]) for x in (i, *o)]; h.append(v[0] > max(v[1:])); own.append(v[0]); oth += v[1:]
    return f'right of three {np.mean(h):.3f}   likeness to its own {np.mean(own):.2f}, to others {np.mean(oth):.2f}'
Z, L, N, NL = q['again'], q['letters'], q['false'], q['false_letters']
print('true, scissors           ', three(Z, Z)); print('true, letters only       ', three(L, L)); print('false, scissors          ', three(N, N)); print('false first, true again  ', three(N, Z)); print('true first, false again  ', three(Z, N)); print('false, letters only      ', three(NL, NL)); print('scissors first, letters again', three(Z, L))
