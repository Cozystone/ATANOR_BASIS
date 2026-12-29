"""A throat for her: from the shape of a word as her own ear keeps it (16 bands of pitch height by 8 parts of the word, 128 numbers) to a sound wave at 16000 a second.  (12-30, speech)
No recording is played back, no pretrained part, no dictionary: a glottal buzz at a child's pitch and a little breath noise, shaped second by second by the bands.  What the ear throws away (how loud, how long, the usual colour of voices) is filled in with what is usual.
Then she listens to herself: the difference between what she meant and what she hears is added to what she means, a few times (as a babbling child does)."""
import os, sys, wave; import numpy as np
NURSERY = 'WORK/nursery'
if __name__ == '__main__': os.chdir(NURSERY)
sys.path[:0] = [NURSERY + '/body']; import ear as Ea
SR, HOP, WIN = 16000, 160, 512; EDGE = np.linspace(2595 * np.log10(1 + 150 / 700), 2595 * np.log10(1 + 6500 / 700), 18)[1:-1]; FM = 2595 * np.log10(1 + np.fft.rfftfreq(WIN, 1 / SR) / 700)
def raw(x):      # the shape before it is brought to length one, and what the ear throws away
    b = Ea.bands(x); l = b.max(1); on = np.where(l > max(l.max() - 7, np.percentile(l, 10) + 1.5))[0]; b = b[on[0]:on[-1] + 1]; loud = b.mean(1); b = b - b.mean(1, keepdims=True); usual = b.mean(0); b = b - usual * .5; t = np.linspace(0, len(b), 9); y = np.stack([b[int(a):max(int(a) + 1, int(c))].mean(0) for a, c in zip(t, t[1:])]); return y, usual, loud, len(b)
class Throat:
    def __init__(s, usual, size, pitch=200., frames=45, seed=0): s.usual, s.size, s.pitch, s.frames, s.rng = usual, size, pitch, frames, np.random.default_rng(seed)
    def sing(s, y):      # y: 8 x 16, length one
        T = s.frames; Y = y.reshape(8, 16) * s.size; c = (np.arange(8) + .5) * T / 8; tt = np.arange(T); B = np.stack([np.interp(tt, c, Y[:, k]) for k in range(16)], 1) + .5 * s.usual; env = np.minimum(1, np.minimum((tt + 1) / 5, (T - tt) / 9)); B = B + 3. * np.log(env + 1e-3)[:, None] * .5; return s.sing_frames(B)
    def sing_frames(s, B):      # frames x 16 bands (log energy) -> sound
        T = len(B); n = T * HOP + WIN; f0 = s.pitch * (1.06 - .16 * np.linspace(0, 1, n)); ph = np.cumsum(f0) / SR; buzz = np.diff(np.floor(ph), prepend=0.) * 12.; air = s.rng.standard_normal(n) * .35; out = np.zeros(n); wt = np.zeros(n); w = np.hanning(WIN)
        for t in range(T):
            seg = slice(t * HOP, t * HOP + WIN); lb = np.interp(FM, EDGE, B[t]); hi = 1 / (1 + np.exp(-(np.fft.rfftfreq(WIN, 1 / SR) - 3200) / 500)); E = np.fft.rfft(buzz[seg] * w) * (1 - .8 * hi) + np.fft.rfft(air[seg] * w) * (.15 + hi); mag = np.exp(lb / 2); pre = np.abs(1 - .95 * np.exp(-2j * np.pi * np.arange(WIN // 2 + 1) / WIN)); wid = np.interp(FM, EDGE, np.exp(-.5 * np.log(Ea.BANK.sum(1) + 1e-6))); X = E * mag * wid / (pre + .05); X[FM < EDGE[0] - 60] *= .05; out[seg] += np.fft.irfft(X, WIN) * w; wt[seg] += w ** 2
        x = out / (wt + 1e-3); x = x[HOP:-HOP]; x = .5 * x / np.abs(x).max(); hush = lambda: 1e-4 * s.rng.standard_normal(int(.2 * SR)); return np.concatenate([hush(), x, hush()])
    def learn(s, target, tries=6, rate=.7):      # means, sings, hears herself, corrects
        m = target.copy(); best = None; log = []
        for k in range(tries):
            x = s.sing(m); h = Ea.shape(x); c = float(h @ target) if h is not None else -1.; log.append(round(c, 3)); best = (c, x) if best is None or c > best[0] else best; m = m + rate * (target - (h if h is not None else 0)); m = m / np.linalg.norm(m)
        return best[1], best[0], log
def save(f, x): w = wave.open(f, 'wb'); w.setnchannels(1); w.setsampwidth(2); w.setframerate(SR); w.writeframes((np.clip(x, -1, 1) * 32767).astype(np.int16).tobytes()); w.close()
if __name__ == '__main__':
    import glob, re; HERE = os.path.dirname(os.path.abspath(__file__)); D = [(int(re.search(r'_w(\d+)_', f)[1]), f) for f in sorted(glob.glob('body/ear/v2_w*_p*.wav'))]; X = [(w, Ea.load(f)) for w, f in D]; R = [raw(x) for _, x in X]; usual = np.mean([r[1] for r in R], 0); size = np.mean([np.linalg.norm(r[0]) for r in R]); print('recordings', len(X), 'usual size of a word', round(float(size), 1), 'frames', np.mean([r[3] for r in R]).round(1)); Y = np.stack([Ea.shape(x) for _, x in X]); W = np.array([w for w, _ in X]); mean = np.stack([Y[W == k].mean(0) for k in range(12)]); every = Y.mean(0); th = Throat(usual, size)
    def nearest(h):
        if h is None: return -1
        v = (mean - every) @ (h - every); return int((v / np.linalg.norm(mean - every, axis=1)).argmax())
    print('ruler: recordings themselves told apart by nearest word', round(float(np.mean([nearest(y) == w for y, w in zip(Y, W)])), 3)); ok0 = ok1 = 0
    for k in range(12):
        t = mean[k] / np.linalg.norm(mean[k]); x0 = th.sing(t); h0 = Ea.shape(x0); x1, c1, log = th.learn(t); h1 = Ea.shape(x1); a, b = nearest(h0) == k, nearest(h1) == k; ok0 += a; ok1 += b; e = lambda h: 0. if h is None else float((h - every) @ (t - every) / np.linalg.norm(h - every) / np.linalg.norm(t - every)); print(k, 'first try', round(e(h0), 2), a, '| after hearing herself', round(e(h1), 2), b, log, '| in her eight numbers', round(float((lambda p, q: p @ q / np.linalg.norm(p) / np.linalg.norm(q))(((every if h1 is None else h1) - every + 1e-9) @ Ea.MIX[:, :8], (t - every) @ Ea.MIX[:, :8])), 2))
        save(os.path.join(HERE, f'own_w{k}.wav'), x1)
    print('of twelve words understood by her own ear: first try', ok0, 'after hearing herself', ok1)
