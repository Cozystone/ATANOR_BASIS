"""Babbling that sinks into sounds she has heard (12-30 05:50, speech): can the list of familiar sounds go, and one overlaid set of links stand in its place?   python babble.py
Links L: 128 numbers of a sound <- 1500 cells ; a cell is a chance mixture of the sound's own 128 numbers, the strongest 60 answer.  Every heard word lays itself on L by what was not foretold.  No places, no list, no word count.
Babble: a chance sound, thought over a few times (sound -> cells -> what L says -> cells ...), until it stands still.  How often is that a word she has heard, which ones, how evenly?   Beside it: chance (a random sound's likeness to the nearest word)."""
import os, sys, glob, re, time, numpy as np, importlib.util as U; S_ = 'WORK/'; q = U.spec_from_file_location('speech_ear', S_ + 'nursery/body/ear.py'); Ea = U.module_from_spec(q); q.loader.exec_module(Ea); rs = np.random.RandomState(1); u = lambda x: x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-9); t0 = time.time()
R = np.stack([np.stack([Ea.shape(Ea.load(f)) for f in sorted(glob.glob(S_ + f'nursery/body/ear/v2_w{w}_p*.wav'))]) for w in range(12)]); ME = R.mean((0, 1)); X = u(R - ME); W = u(X.mean(1)); print('likeness of two recordings of one word', round(float(np.mean([X[w, a] @ X[w, b] for w in range(12) for a in range(9) for b in range(a)])), 2), ', of two words', round(float(np.mean([W[a] @ W[b] for a in range(12) for b in range(a)])), 2), 'at most', round(float(max(W[a] @ W[b] for a in range(12) for b in range(a))), 2))
C, K = 1500, 60; B = rs.randn(C, 128) / 128 ** .5
def code(x): a = x @ B.T; th = -np.partition(-a, K, axis=-1)[..., K:K + 1]; c = np.maximum(a - th, 0); return u(c)
for name, share in (('all twelve as often', np.ones(12) / 12), ('three names, nine others seldom', np.r_[np.ones(3) * .25, np.ones(9) * .25 / 9]), ('three names only', np.r_[np.ones(3) / 3, np.zeros(9)])):
    for heard in (30, 300, 3000):
        L = np.zeros((128, C))
        for t in range(heard): w = rs.choice(12, p=share); x = X[w, rs.randint(9)]; c = code(x); L += .2 * np.outer(x - L @ c, c)
        y = u(rs.randn(2000, 128))
        for _ in range(8): y = u(code(y) @ L.T + 1e-9 * rs.randn(2000, 128))
        cs = y @ W.T; j = cs.argmax(1); good = cs.max(1) > .8; print(f'{name:32s} heard {heard:5d}: a babble ends as one word (likeness over .8) {good.mean():.2f}, likeness {cs.max(1).mean():.2f} | words that come up {len(set(j[good]))}, the share of each', np.round(np.bincount(j[good], minlength=12) / max(good.sum(), 1), 2).tolist(), f'{time.time() - t0:.0f}s')
