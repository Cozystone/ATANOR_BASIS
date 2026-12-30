"""price_ear.py LIVES HOMES SEED (12-30 10:50, speech): THE SAME LAW FOR THE EAR, WITH THE VOICES OF REAL PEOPLE.   No brain: what could a learner get?
voices  speech_commands, one word a sound, 128 numbers (8 moments of 16 bands ; maker/ear/voices_one.npz `shape`) ; 18 words and the other people for living, 17 words and 60 people never met for the exam.
home    six things (looks of 8 numbers), six words ; at every touch somebody says the word of the thing in her hand, every time another person ; 64 touches ; at the door all is new and the quick sheet empty.
law     she guesses from the sound, with the quick sheet of this home, what she will find in her hand ; S <- .95 S + .8 e z' ; A <- A + ETA (S' e less its share along z) x' ; |A| kept.  z = A x to length one.  A is 128 by 128, at birth it changes nothing.
exam    three (six) things of a new home are named ONCE each by three (six) strangers in words she never heard ; then a further stranger says one of the words: which thing?  chance .33 (.17)
twins   names | loose: the sound goes with a thing by lot | deaf: ear as born"""
import sys, numpy as np; N, HOMES, SEED = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]); ETAS = [float(x) for x in (sys.argv[4] if len(sys.argv) > 4 else '.1,.3').split(',')]; r0 = np.random.RandomState(7); un = lambda x: x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-9)
Z = np.load('WORK/maker/ear/voices_one.npz'); ok = Z['ok']; X = Z['shape'][ok].astype(np.float64); W, P = Z['word'][ok], Z['who'][ok]; EW, EP = Z['exam_words'], Z['exam_people']; live = ~np.isin(W, EW) & ~np.isin(P, EP); ex = np.isin(W, EW) & np.isin(P, EP); mu = X[live].mean(0); sd = X[live].std(0); FORM = sys.argv[5] if len(sys.argv) > 5 else 'raw'; X = un((X - mu) / (sd if FORM == 'flat' else 1.)); LW = [w for w in np.unique(W[live])]; pool = {w: np.where(live & (W == w))[0] for w in LW}; epool = {w: np.where(ex & (W == w))[0] for w in np.unique(W[ex])}; D = X.shape[1]
print(f'{len(LW)} words to live with ({live.sum()} sounds, {len(np.unique(P[live]))} people), {len(epool)} words for the exam ({ex.sum()} sounds, {len(np.unique(P[ex]))} people) | {FORM}', flush=True)
def things(r, k): return un(r.randn(N, k, 8))
def exam(A, r, K, G=40):
    hit = 0.; ws = [w for w in epool if len(epool[w]) > 3]
    for _ in range(G):
        pick = np.stack([r.choice(len(ws), K, False) for _ in range(N)]); once = np.stack([[r.choice(epool[ws[q]]) for q in row] for row in pick]); j = r.randint(0, K, N); call = np.array([r.choice(epool[ws[pick[n, j[n]]]]) for n in range(N)]); same = P[call] == P[once[np.arange(N), j]]; z = un(np.einsum('nij,nkj->nki', A, X[once])); q = un(np.einsum('nij,nj->ni', A, X[call])); hit += ((np.einsum('nki,ni->nk', z, q).argmax(1) == j) & ~same).sum() / max(1, (~same).sum())
    return hit / G
def life(twin, eta):
    r = np.random.RandomState(SEED); A = np.repeat(np.eye(D)[None], N, 0); out = [(0, exam(A, np.random.RandomState(99), 3), exam(A, np.random.RandomState(98), 6))]; i = np.arange(N)
    for h in range(1, HOMES + 1):
        wd = np.stack([r.choice(len(LW), 6, False) for _ in range(N)]); T = things(r, 6); S = np.zeros((N, 8, D))
        for t in range(64):
            k = r.randint(0, 6, N); s = k if twin == 'names' else r.randint(0, 6, N); x = X[[r.choice(pool[LW[wd[n, s[n]]]]) for n in range(N)]]; y = T[i, k]; z = np.einsum('nij,nj->ni', A, x); z = un(z); e = y - np.einsum('nqd,nd->nq', S, z); b = np.einsum('nqd,nq->nd', S, e); b -= z * (z * b).sum(1, keepdims=True); A = A + eta * b[:, :, None] * x[:, None]; A *= (D ** .5 / np.linalg.norm(A, axis=(1, 2)))[:, None, None]; S = .95 * S + .8 * e[:, :, None] * z[:, None]
        if h in (1, 2, 4, 8, 12, 16, 24, 32, 48): out.append((h, exam(A, np.random.RandomState(99), 3), exam(A, np.random.RandomState(98), 6)))
    return out
for eta in ETAS:
    for tw in ('names', 'loose'): print(f'step {eta:g} {tw:6s} | homes: three things, six things | ' + '  '.join('%d: %.2f %.2f' % q for q in life(tw, eta)), flush=True)
