"""Another listener for her sound (12-30, speech): not her ear.  Ordinary speech measures (cepstra, time bent to fit) against recordings of ANOTHER voice, which she never heard.  Chance among twelve .083, among her three names .33.
python judge.py sung      the twelve words sung from one single hearing each | python judge.py calls FILE..   """
import os, sys; os.environ['OMP_NUM_THREADS'] = '2'; HERE = os.path.dirname(os.path.abspath(__file__)); FILES = [os.path.abspath(f) for f in sys.argv[2:]]; os.chdir('WORK/nursery'); sys.path[:0] = [HERE, 'body']
import numpy as np, glob, re, ear as Ea, voice as Vo; from scipy.fft import dct
MEL = lambda f: 2595 * np.log10(1 + f / 700); INV = lambda m: 700 * (10 ** (m / 2595) - 1)
def fb(K=26): e = INV(np.linspace(MEL(80), MEL(7600), K + 2)); f = np.fft.rfftfreq(512, 1 / 16000); return np.stack([np.clip(np.minimum((f - a) / (b - a), (c - f) / (c - b)), 0, None) for a, b, c in zip(e, e[1:], e[2:])])
FB = fb()
def cep(x):
    x = np.append(x[0], x[1:] - .97 * x[:-1]); n = 1 + (len(x) - 400) // 160; w = np.hamming(400); P = np.stack([np.abs(np.fft.rfft(x[i * 160:i * 160 + 400] * w, 512)) ** 2 for i in range(n)]); l = np.log(P.sum(1) + 1e-9); on = np.where(l > l.max() - 9)[0]; c = dct(np.log(P @ FB.T + 1e-8), axis=1, norm='ortho')[on[0]:on[-1] + 1, 1:13]; return (c - c.mean(0)) / (c.std(0) + 1e-6)
def dtw(a, b):
    D = np.sqrt(((a[:, None] - b[None]) ** 2).sum(2)); n, m = D.shape; C = np.full((n + 1, m + 1), np.inf); C[0, 0] = 0
    for i in range(1, n + 1):
        for j in range(1, m + 1): C[i, j] = D[i - 1, j - 1] + min(C[i - 1, j], C[i, j - 1], C[i - 1, j - 1])
    return C[n, m] / (n + m)
G = lambda v: [(int(re.search(r'_w(\d+)_', f)[1]), f) for f in sorted(glob.glob(f'body/ear/{v}_w*_p*.wav'))]
BOOK = [(w, cep(Ea.load(f))) for w, f in G('v1')]
def judge(x, among=range(12)): c = cep(x); d = {w: np.sort([dtw(c, b) for k, b in BOOK if k == w])[:3].mean() for w in among}; return min(d, key=d.get)
if __name__ == '__main__':
    V2 = G('v2'); three = [0, 1, 3]
    if sys.argv[1] == 'sung':
        R = [Vo.raw(Ea.load(f)) for _, f in V2]; th = Vo.Throat(np.mean([r[1] for r in R], 0), float(np.mean([np.linalg.norm(r[0]) for r in R]))); one = V2[::3]; print('ruler, recordings of the voice she grew up with:', round(float(np.mean([judge(Ea.load(f)) == w for w, f in one])), 2), 'of', len(one), '| among her three names', round(float(np.mean([judge(Ea.load(f), three) == w for w, f in one if w in three])), 2), flush=True); hit = [(w, judge(th.sing(Ea.shape(Ea.load(f))))) for w, f in one]; print('sung by her throat from one hearing:', round(float(np.mean([a == b for a, b in hit])), 2), '| among her three names', round(float(np.mean([judge(th.sing(Ea.shape(Ea.load(f))), three) == w for w, f in one if w in three])), 2), '| confused', sorted(set((a, b) for a, b in hit if a != b)))
    else: print([(os.path.basename(f), ['moloo', 'keeto', '-', 'bola'][judge(Ea.load(f), three)], judge(Ea.load(f))) for f in FILES])
