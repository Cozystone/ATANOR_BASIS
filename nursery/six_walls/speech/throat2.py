"""Where does her throat lose what a stranger needs?  (12-30, after ga)  The same throat, fed with more and less than her ear keeps; a stranger = knows only the other voice (v1)."""
import os, sys; os.environ['OMP_NUM_THREADS'] = '2'; HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.argv = ['x', 'none']
import judge2 as Q, numpy as np, voice as Vo, ear as Ea; V2 = Q.Q.G('v2'); R = [Vo.raw(Ea.load(f)) for _, f in V2]; U, Z = np.mean([r[1] for r in R], 0), float(np.mean([np.linalg.norm(r[0]) for r in R])); three = [0, 1, 3]
def inner(x):      # the sounding stretch: every frame, sixteen bands, mean loudness of the frame taken off / kept apart
    b = Ea.bands(x); l = b.max(1); on = np.where(l > max(l.max() - 7, np.percentile(l, 10) + 1.5))[0]; b = b[on[0]:on[-1] + 1]; return b
def sing(B, loud=None, pitch=200., seed=0):      # B: frames x 16 (log energy); the throat of voice.py, but every frame given
    th = Vo.Throat(U, Z, pitch=pitch, frames=len(B), seed=seed); return th.sing_frames(B)
def parts(x, frames=None, how='line', loud=False, k=8):
    b = inner(x); m = b.mean(1, keepdims=True); c = b - (0 if loud else m); T = len(b); t = np.linspace(0, T, k + 1); y = np.stack([c[int(a):max(int(a) + 1, int(e))].mean(0) for a, e in zip(t, t[1:])]); F_ = frames or T; at = (np.arange(k) + .5) * F_ / k; tt = np.arange(F_); return np.stack([np.interp(tt, at, y[:, j]) for j in range(16)], 1) if how == 'line' else y[np.minimum((tt * k / F_).astype(int), k - 1)]
def env(B): T = len(B); tt = np.arange(T); return B + 1.5 * np.log(np.minimum(1, np.minimum((tt + 1) / 5, (T - tt) / 9)) + 1e-3)[:, None]
WAYS = {'the recording itself': lambda x: x, 'every frame, loudness kept': lambda x: sing(inner(x)), 'every frame, loudness lost': lambda x: sing(env(inner(x) - inner(x).mean(1, keepdims=True))), '8 parts, true length, loudness kept': lambda x: sing(parts(x, loud=True)), '8 parts, true length, loudness lost': lambda x: sing(env(parts(x))), '8 parts, 45 frames': lambda x: sing(env(parts(x, 45))), '8 parts, 62 frames (now)': lambda x: sing(env(parts(x, 62))), '8 parts as steps, 45': lambda x: sing(env(parts(x, 45, 'step'))), '16 parts, 45': lambda x: sing(env(parts(x, 45, k=16)))}
if __name__ == '__main__':
    for name, f in WAYS.items():
        hit3, hit12 = {w: [] for w in three}, []
        for w, p in V2:
            c = Q.Q.cep(f(Ea.load(p)))
            if w in three: hit3[w].append(Q.near(c, Q.Q.BOOK, three) == w)
            hit12.append(Q.near(c, Q.Q.BOOK, range(12)) == w)
        print(f'{name:38s} a stranger, among her three names: moloo {np.mean(hit3[0]):.2f} keeto {np.mean(hit3[1]):.2f} bola {np.mean(hit3[3]):.2f} | among twelve {np.mean(hit12):.2f} (of {len(hit12)})', flush=True)
