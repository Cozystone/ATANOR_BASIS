"""Is it one memory?  (12-30 06:00, speech; the reader's eighth point, and the lead's)      python oneness.py mirror|sheet LIVES LOOKS SEED
Lives as in life_np.py (heard; quiet home).  At the end, for each life and each of her three things, two questions from a copy of her as she is:
   SAYS   would the word she says for it be its name (among the twelve words; by the mirror / by the sheet we hung)
   COMES  when it is called, does she go to it (share of her leaning to the three things)
then her brain's memory is let go little by little (all of its traces times 1, .7, .5, .3, .1, 0) and both are asked again.
One memory: they fall together, and what a child cannot say is what she would not come to.  Two memories: one stands while the other falls."""
import os, sys; NAMES = sys.argv[1]; os.environ.update(NAMES=NAMES, FIRM='.2', TAG='oneness_' + NAMES, GR='heard,yoked'); NAMES == 'mirror' and os.environ.update(FEEL='five'); sys.argv = ['x', 'home'] + sys.argv[2:]
exec(open('WORK/mouth/life_np.py', encoding='utf-8').read()); m = N; print()
def ask(sts, SS):
    W = unit(W12[h_]); fl = np.zeros((m, 17), f32); fl[:, 11] = fl[:, 15] = 1.; O6 = np.array(list(itertools.permutations(range(3)))); B_ = base[h_]; to = np.zeros((m, 12, 3))
    for oo in O6:
        oo = np.repeat(oo[None], m, 0); lk = B_[np.arange(m)[:, None], oo]; q_ = np.repeat(np.arange(m), 12); port['LAMP'] = 1.; lg, _ = beat(lk[q_], np.ones(m * 12, f32), W12[h_].reshape(-1, 8), fl[q_], tuple(x[h_][q_] for x in sts)); port['LAMP'] = 0.; p = np.exp(lg - lg.max(1, keepdims=True)); p /= p.sum(1, keepdims=True); to += np.stack([(p[:, :3] * (oo[q_] == k)).sum(1) for k in range(3)], 1).reshape(m, 12, 3) / 6
    sh = to / to.sum(2, keepdims=True); says = sh.argmax(1) == np.arange(3) if NAMES == 'mirror' else np.stack([(lambda c: (c.argmax(1) == k) & (c.max(1) > .6))(np.einsum('nd,nkd->nk', unit((SS[h_] @ cells(B_[:, k])[..., None])[..., 0] + 1e-9), W)) for k in range(3)], 1); comes = np.stack([to[:, k, k] for k in range(3)], 1); goes = np.stack([sh[:, k, k] for k in range(3)], 1); return says.astype(float), comes, goes
for keep_ in (1., .7, .5, .3, .1, 0.):
    says, comes, goes = ask(tuple(x * keep_ for x in st), S); hi = says > .5; same = float(np.corrcoef(says.ravel(), goes.ravel())[0, 1]) if 0 < hi.mean() < 1 else float('nan'); print(f'{NAMES:6s} her memory times {keep_:3.1f} | says its name {says.mean():.2f} | goes to the called one, of her leaning to the three {goes.mean():.2f} (lot .33), comes at all {comes.mean():.2f} | names she can say: goes there {goes[hi].mean() if hi.any() else float("nan"):.2f}, names she cannot say: {goes[~hi].mean() if (~hi).any() else float("nan"):.2f} | together (r) {same:.2f}')
