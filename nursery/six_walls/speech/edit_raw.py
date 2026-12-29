import ast, os
f = 'load_np.py'; s = open(f, encoding='utf-8').read()
def r(a, b, k=1):
    global s; assert s.count(a) == k, (a[:90], s.count(a)); s = s.replace(a, b)
r("PRICE=.02: what a word costs, in wholeness", """RAW=1 (the life seat, 07:06): THE HOME NO LONGER TELLS HER EAR WHICH WORD IT IS.  Till now what is usual in a voice was the mean of the words' own running means, one mean a word number, kept by the home.  Now a sound reaches her as it is, less only what was usual in childhood (M0); the sheet holds such sounds; and what is usual is read off the sheet itself: three quarters of the mean of what belongs to the three things in view.  At birth the sheet is empty and only childhood is taken off      RAW=2: the same, held slowly (a hundredth a look), so that it is the mean over all things lately seen, not only over the three now in view
PRICE=.02: what a word costs, in wholeness""")
r("NEWS, NEWS2, FITS = ", "RAW = int(E('RAW', 0)); UQ = np.zeros((n, 8)); NEWS, NEWS2, FITS = ")
r("def fits(y):", """def usual(lk):      # what is usual in a voice, read off her own sheet: no word numbers
    if not RAW: return np.zeros((n, 8))
    m_ = .75 * np.einsum('ndc,njc->njd', QE, cells(lk)).mean(1)
    if RAW == 2: UQ[:] = UQ + .01 * (m_ - UQ); return UQ.copy()
    return m_
def fits(y):""")
r("return un(x - OFF()) * on[:, None]", "return (x - M0 if RAW else un(x - OFF())) * on[:, None]")
# hearing: the brain gets the sound less what is usual; the sheet gets it as it is
r("so = ear(said).astype(f32); own = ~others & (v0 > 0); snd = (so + un(y0 + 1e-9) * own[:, None]).astype(f32);", "so = ear(said).astype(f32); own = ~others & (v0 > 0); U_ = usual(look); snd = ((so if not RAW else un(so - U_ + 1e-9) * others[:, None]) + un(y0 + 1e-9) * own[:, None]).astype(f32); raw_ = so if RAW else snd;")
r("QE = (QE * KQ_ + ((snd - (QE @ uq[..., None])[..., 0])", "QE = (QE * KQ_ + ((raw_ - (QE @ uq[..., None])[..., 0])")
r("def heed(k, lk, y): return np.maximum((us(np.einsum('ndc,njc->njd', QE[k], cells(lk))) *", "def heed(k, lk, y): return np.maximum((us(np.einsum('ndc,njc->njd', QE[k], cells(lk)) - U_[k][:, None]) *")
r("def news(y, own_): return (y - (QE @ cells(felt[:, :8])[..., None])[..., 0] * (np.abs(felt[:, :8]).sum(1) > 0)[:, None]) *", "def news(y, own_): return (y - (un((QE @ cells(felt[:, :8])[..., None])[..., 0] - U_ + 1e-9) if RAW else (QE @ cells(felt[:, :8])[..., None])[..., 0]) * (np.abs(felt[:, :8]).sum(1) > 0)[:, None]) *")
r("q_ = lambda x: np.maximum((us(np.einsum('ndc,njc->njd', QE, cells(x))) *", "q_ = lambda x: np.maximum((us(np.einsum('ndc,njc->njd', QE, cells(x)) - U_[:, None]) *")
r("m = np.where(REC[:, None], (QE @ cells(look[i, j])[..., None])[..., 0],", "m = np.where(REC[:, None], (QE @ cells(look[i, j])[..., None])[..., 0] - U_,")
ast.parse(s); open(f + '.new', 'w', encoding='utf-8', newline='\n').write(s); os.replace(f + '.new', f); print('ok')
