"""An ear for gate 13 (12-25): sound at 16000 a second -> a word as eight numbers, like the words of the nursery.  No pretrained parts, no dictionary: sixteen bands of pitch height (like the cochlea), loudness taken off, the stretch that sounds cut into eight equal parts, and a fixed random mixing.  Two sayings of one word should land close, two words apart."""
import numpy as np, wave
SR, BANDS, PARTS = 16000, 16, 8
def _bank():
    mel = lambda f: 2595 * np.log10(1 + f / 700); inv = lambda m: 700 * (10 ** (m / 2595) - 1); e = inv(np.linspace(mel(150), mel(6500), BANDS + 2)); f = np.fft.rfftfreq(512, 1 / SR); return np.stack([np.clip(np.minimum((f - a) / (b - a), (c - f) / (c - b)), 0, None) for a, b, c in zip(e, e[1:], e[2:])])
BANK = _bank(); MIX = np.linalg.qr(np.random.default_rng(1).standard_normal((BANDS * PARTS, BANDS * PARTS)))[0]
def bands(x): x = np.append(x[0], x[1:] - .95 * x[:-1]); n = 1 + max(0, len(x) - 512) // 160; w = np.hanning(512); return np.log(np.stack([BANK @ np.abs(np.fft.rfft(x[i * 160:i * 160 + 512] * w)) ** 2 for i in range(n)]) + 1e-6)
def shape(x):      # -> the word's shape in sound (128 numbers), or None if nothing was said
    if len(x) < 1600: return None
    b = bands(x); l = b.max(1); on = np.where(l > max(l.max() - 7, np.percentile(l, 10) + 1.5))[0]
    if len(on) < 8: return None
    b = b[on[0]:on[-1] + 1]; b = b - b.mean(1, keepdims=True); b = b - b.mean(0) * .5; t = np.linspace(0, len(b), PARTS + 1); y = np.stack([b[int(a):max(int(a) + 1, int(c))].mean(0) for a, c in zip(t, t[1:])]); y = y.ravel(); return y / np.linalg.norm(y)
class Ear:      # grows used to the voices it has heard: what all words share is taken off, so that differences stand out (a running mean, nothing else is learnt)
    def __init__(s, size=1.4): s.m, s.n, s.size = np.zeros(BANDS * PARTS), 0, size
    def hear(s, x, learn=True):
        y = shape(x)
        if y is None: return None
        if learn: s.n += 1; s.m += (y - s.m) / s.n
        return y - s.m * (s.n >= 3)
def load(f): w = wave.open(f); return np.frombuffer(w.readframes(w.getnframes()), np.int16) / 32768.
if __name__ == '__main__':
    import glob, re; D = [(int(re.search(r'_w(\d+)', f)[1]), re.search(r'_w\d+_(.*).wav', f)[1], load(f)) for f in sorted(glob.glob('body/ear/v0_*.wav'))]; Y = [(w, k, shape(x)) for w, k, x in D]; Y = [y for y in Y if y[2] is not None]; V = np.stack([y[2] for y in Y]); W = np.array([y[0] for y in Y]); print(len(Y), 'sayings,', len(set(W)), 'words'); rng = np.random.default_rng(0)
    for dim in (128, 32, 16, 8):
        v = (V - V.mean(0)) @ MIX[:, :dim]; v = v / np.linalg.norm(v, axis=1, keepdims=True); S = v @ v.T; same = S[(W[:, None] == W) & ~np.eye(len(W), dtype=bool)]; diff = S[W[:, None] != W]; hit = []
        for _ in range(3000): a, b = rng.choice(10, 2, replace=False); i = rng.choice(np.where(W == a)[0], 2, replace=False); j = rng.choice(np.where(W == b)[0]); hit.append(S[i[0], i[1]] > S[i[0], j])
        print(f'numbers {dim:3d}: the same word said again {same.mean():.2f} (lowest tenth {np.quantile(same, .1):.2f}), two words {diff.mean():.2f} (highest tenth {np.quantile(diff, .9):.2f}); told apart after one hearing {np.mean(hit):.3f}')
