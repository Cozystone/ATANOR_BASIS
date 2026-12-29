"""seat maker, 12-30, wall 4: single words out of real people's reading (LibriSpeech dev-clean: 40 people, 5.4 hours, already on this disk).  A tool for making the sounds, not a part of the child.
The text says which words are in a sentence and in what order, not when.  Guess the time by the letters; then let all sayings of one word find what they have in common: again and again each saying moves and stretches its window (within half a second) to where it is most like the mean of the others.
Check: a saying is put to the word whose mean (made of OTHER people only) is nearest; how often is that right?   python cut.py  -> words.npz"""
import glob, collections, os, sys, time, numpy as np, soundfile as sf
sys.path.insert(0, 'WORK/nursery/body'); import ear as E
HERE = os.path.dirname(os.path.abspath(__file__)) + '/'; ROOT = 'D:/atanor_data/LibriSpeech/dev-clean/'; LEAST, PEOPLE, ROUNDS = 8, 6, 5; t0 = time.time()
T = {}
for f in glob.glob(ROOT + '*/*/*.trans.txt'):
    for l in open(f): k, w = l.split(' ', 1); T[k] = w.split()
c = collections.Counter(w for v in T.values() for w in v); spk = collections.defaultdict(set); [spk[w].add(k.split('-')[0]) for k, v in T.items() for w in v]
def vowels(w): return sum(x in 'AEIOUY' and (i == 0 or w[i - 1] not in 'AEIOUY') for i, x in enumerate(w))
WORDS = [w for w, n in c.most_common() if n >= LEAST and len(spk[w]) >= PEOPLE and len(w) >= 5 and vowels(w) >= 2]; ID = {w: i for i, w in enumerate(WORDS)}; print(len(WORDS), 'words')
def bands(x): x = np.append(x[0], x[1:] - .95 * x[:-1]).astype(np.float32); n = 1 + (len(x) - 512) // 160; i = np.arange(512)[None] + 160 * np.arange(n)[:, None]; return np.log((np.abs(np.fft.rfft(x[i] * np.hanning(512).astype(np.float32), axis=1)) ** 2) @ E.BANK.T + 1e-6).astype(np.float32)
occ, BAND = [], {}      # word, person, file, guessed middle and length (in frames of 10 ms)
for k, ws in T.items():
    if not any(w in ID for w in ws): continue
    a, b, _ = k.split('-'); b_ = bands(sf.read(f'{ROOT}{a}/{b}/{k}.flac')[0]); BAND[k] = b_; l = b_.max(1); on = l > np.percentile(l, 98) - 6.5; cum = np.cumsum(on) / on.sum(); wt = np.array([len(w) + 1.5 for w in ws]); end = np.cumsum(wt) / wt.sum(); st = end - wt / wt.sum()
    for w, s, e in zip(ws, st, end):
        if w in ID: i, j = np.searchsorted(cum, s), np.searchsorted(cum, e); occ.append((ID[w], int(a), k, (i + j) / 2, 6 * len(w) + 8.))
print(len(occ), 'sayings', round(time.time() - t0), 's', flush=True); DUR = (24, 29, 35, 42, 50, 60, 72); W = np.array([o[0] for o in occ]); WHO = np.array([o[1] for o in occ])
def shapes(B, starts, d):      # many windows of one length at once -> shapes (8 parts x 16 bands), each frame's loudness taken off
    c_ = np.concatenate([np.zeros((1, 16), np.float32), np.cumsum(B - B.mean(1, keepdims=True), 0)]); e = starts[:, None] + np.linspace(0, d, 9)[None].astype(int); y = (c_[e[:, 1:]] - c_[e[:, :-1]]) / np.diff(e, axis=1)[..., None]; y = y - .5 * y.mean(1, keepdims=True); y = y.reshape(len(starts), -1); return y / np.maximum(np.linalg.norm(y, axis=1, keepdims=True), .3)
def windows(j):
    w, a, k, mid, d0 = occ[j]; B = BAND[k]; S, P, V = [], [], []; l = B.max(1); top = np.percentile(l, 90); cl = np.concatenate([[0], np.cumsum(l)])
    for d in DUR:
        s = np.arange(max(0, int(mid - d / 2 - 55)), min(len(B) - d - 1, int(mid - d / 2 + 56)), 2)
        if len(s): S.append(shapes(B, s, d)); P.append(np.stack([s, np.full(len(s), d)], 1)); V.append(-.06 * ((s + d / 2 - mid) / 45) ** 2 - .12 * (np.log(d / d0) / .4) ** 2 + .012 * np.minimum((cl[s + d] - cl[s]) / d - top, 0))
    return np.concatenate(S).astype(np.float32), np.concatenate(P), np.concatenate(V).astype(np.float32)
first = [windows(j) for j in range(0, len(occ), 9)]; base = np.stack([c_[0][c_[2].argmax()] for c_ in first]).mean(0); Y = np.zeros((len(occ), 128), np.float32); AT = np.zeros((len(occ), 2), int)
for w in range(len(WORDS)):
    i = np.where(W == w)[0]; cand = [windows(j) for j in i]; pick = [c_[2].argmax() for c_ in cand]
    for it in range(ROUNDS):
        m = np.stack([c_[0][p] for c_, p in zip(cand, pick)]) - base; tot = m.sum(0); new = []
        for n, (C, P, V) in zip(m, cand): t = tot - n; t = t / np.linalg.norm(t); new.append(((C - base) @ t + V).argmax())
        pick = new
    Y[i] = np.stack([c_[0][p] for c_, p in zip(cand, pick)]); AT[i] = np.stack([c_[1][p] for c_, p in zip(cand, pick)])
print('cut', round(time.time() - t0), 's', flush=True); Z = Y - Y.mean(0); Z /= np.linalg.norm(Z, axis=1, keepdims=True); hit = np.zeros(len(occ), bool); big = np.array([(W == w).sum() >= 20 for w in range(len(WORDS))])
for a in set(WHO): tr = WHO != a; M = np.stack([Z[tr & (W == w)].mean(0) for w in range(len(WORDS))]); M /= np.linalg.norm(M, axis=1, keepdims=True); hit[~tr] = (Z[~tr] @ M.T).argmax(1) == W[~tr]
good = np.array([hit[W == w].mean() for w in range(len(WORDS))]); print('put to the right one of', len(WORDS), 'words by the means of other people: %.3f' % hit.mean(), '| words said 20 times or more:', int(big.sum()), '%.3f' % hit[big[W]].mean())
wav = np.zeros((len(occ), 14000), np.int16); n_ = np.zeros(len(occ), int); BUF = {}
for j, (w, a, k, _, _) in enumerate(occ):
    if k not in BUF: BUF = {k: sf.read(f"{ROOT}{k.split('-')[0]}/{k.split('-')[1]}/{k}.flac", dtype='int16')[0]}
    s, d = AT[j]; x = BUF[k][max(0, s * 160 - 320):s * 160 + d * 160 + 640][:14000]; wav[j, :len(x)] = x; n_[j] = len(x)
np.savez_compressed(HERE + 'words.npz', wav=wav, n=n_, word=W, who=WHO, good=good, names=np.array(WORDS)); print('kept', len(occ), round(time.time() - t0), 's | best cut of the often said:', ' '.join(f'{WORDS[w]}:{good[w]:.2f}({(W == w).sum()})' for w in np.where(big)[0][np.argsort(-good[big])][:40]))
