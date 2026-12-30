"""makes kinds_life9.py out of kinds_life8.py: `eyes`: three eyes, born alike.   At every touch each guesses with its own quick sheet ; she looks with the one that has guessed best of late (mean over some 20 touches, another is taken only if it is better by a twentieth), and only the one she looks with is corrected.  Nothing tells her that the world has turned.   `quick`: the step is .3, not .1.   SWAPS=k: at every k-th home the other half of a look becomes the kind (Harlow's many reversals ; ga's test)."""
s = open('kinds_life8.py', encoding='utf-8').read()
def one(a, b):
    global s; assert s.count(a) == 1, (s.count(a), a[:90]); s = s.replace(a, b)
one("WORTH = has('worth')", "WORTH = has('worth'); EYES3 = has('eyes'); STEP = np.where(has('quick'), .3, ETA); KE = 3 if EYES3.any() else 1; SWAPS = int(E('SWAPS', 0)); LT, MAR = float(E('LT', .95)), float(E('MAR', 1.05))")
one("vg=np.full(n, .04))      # all she carries", "vg=np.full(n, .04), Lk=np.tile(np.eye(8), (n, KE, 1, 1)), Nk=np.zeros((n, KE, 9, 8)), tr=np.zeros((n, KE)), hot=np.zeros(n, int))      # all she carries")
a = s.index("        z = see(tx).astype(float); hear = "); b = s.index("    d = np.where(LOOKS[:, None], tx - B['mu'], tx - pic)")
s = s[:a] + """        hear = np.concatenate([np.repeat(w[:, None], 8, 1), np.ones((n, 1), bool)], 1) * gs[:, None]; want = np.concatenate([y / 1.4 * wn[:, None] ** .5, np.where((WORTH | NORM)[:, None], fl[:, 8:9] / 3 / np.sqrt(np.maximum(B['tv'], .02))[:, None], 1.4 * fl[:, 8:9] / 3)], 1); z = un1(np.einsum('nkij,nj->nki', B['Lk'], tx.astype(float))); er = (want[:, None] - np.einsum('nkqd,nkd->nkq', B['Nk'], z)) * hear[:, None]
        B['tr'] = np.where(gs[:, None], LT * B['tr'] + (1 - LT) * (er ** 2).sum(2), B['tr']); B['hot'] = np.where(EYES3 & gs & (B['tr'][i, B['hot']] > B['tr'].min(1) * MAR), B['tr'].argmin(1), B['hot']); h9 = B['hot']; zh = z[i, h9]; bk = np.einsum('nqd,nq->nd', B['Nk'][i, h9], er[i, h9]); bk -= zh * (zh * bk).sum(1, keepdims=True); A_ = B['Lk'][i, h9] + STEP[:, None, None] * bk[:, :, None] * tx[:, None]; Lk = B['Lk'].copy(); Lk[i, h9] = A_ * 8 ** .5 / np.linalg.norm(A_, axis=(1, 2), keepdims=True); B['Lk'] = Lk; B['L'] = Lk[i, h9]
        B['Nk'] = np.where((PALE & gs)[:, None, None, None], .95, 1.) * B['Nk'] + .8 * er[..., None] * z[:, :, None]
""" + s[b:]
one("on=np.zeros((n, 8)), N=np.zeros((n, 9, 8)), T=np.zeros((n, 8))); X6", "on=np.zeros((n, 8)), Nk=np.zeros((n, KE, 9, 8)), T=np.zeros((n, 8))); X6")
one("    if h_ == SWAP: shape_is = ~shape_is\n", "    if h_ == SWAP or SWAPS and h_ % SWAPS == 0: shape_is = ~shape_is\n")
s = s.replace('mouth/klife8_', 'mouth/klife9_'); one("kinds of two faces {PAIR} |", "kinds of two faces {PAIR}, turns at every {SWAPS} homes |")
s += "\njson.dump(dict(hot=[0]), open(os.devnull, 'w'))\n"; open('kinds_life9.py', 'w', encoding='utf-8').write(s)
