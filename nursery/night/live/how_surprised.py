"""How much is there to learn from, before anybody divides by it? (12-30 04:55, lead, wall 1)
The learning rule divides the day's surprise (advantage) by its own spread, minute for minute, and the step by the size of the last pushes: a day with nothing in it pushes the brain as hard as a day full of news.
Here one brain that does not learn lives side by side at home, in its childhood's rooms and in new ones; read: the raw spread of the surprise (reward x 10, as the engine reckons it), over the same pieces of 256 looks as in flock_life.py."""
import sys, os, subprocess, numpy as np, time
from multiprocessing.connection import Listener
H = 'WORK/life_home'; os.environ.update(SAY='WORK/nursery/tmp/surprised', PART='6144')
import torch; torch.set_num_threads(2)
FILE = sys.argv[1]; HOME, CHILD, NEW = '^', 'yIL892ADGHKNPRJm', 'kprw'; KIND = [HOME] * 4 + ['old'] * 4 + list(NEW); M = len(KIND)
Z = torch.load(FILE, map_location='cpu', weights_only=False); brain = {k: np.repeat(v.numpy()[None], M, 0) for k, v in Z.items()}; print('links shape check', {k: v.shape for k, v in list(brain.items())[:2]}, flush=True)
pipe = rf'\\.\pipe\surp_{os.getpid()}'; hear = Listener(pipe, family='AF_PIPE'); ps = subprocess.Popen([sys.executable, H + '/home_flock.py', pipe, str(M), '77', '3']); C = hear.accept(); assert C.recv() == 'up'
rg = np.random.default_rng(5); out = []; t0 = time.time()
for part in range(int(sys.argv[2])):
    C.send((brain, [''.join(HOME if k == HOME else CHILD[rg.integers(16)] if k == 'old' else k for k in KIND) for _ in range(16)])); L, fed = C.recv(); out.append(L)      # 16 visits = 1,024 looks
C.send(None); ps.wait(); L = np.concatenate(out, 1); r, v = L[..., 52] * 10, L[..., 58]; T = r.shape[1]; g = lam = .95; adv = np.zeros_like(r); a = np.zeros(M)
for s in range(0, T, 256):
    e = min(s + 256, T); a = np.zeros(M); nxt = v[:, e - 1]
    for t in range(e - 1, s - 1, -1): d = (0 if t == e - 1 else r[:, t] + g * nxt - v[:, t]); a = d + g * lam * a; adv[:, t] = a; nxt = v[:, t]
adv = adv.reshape(M, -1, 256)[:, :, :-1]; sd = np.sqrt(((adv - adv.mean(2, keepdims=True)) ** 2).mean(2)); print(f'{T} looks a copy, {time.time() - t0:.0f} s')
for m, k in enumerate(KIND): print(f'{k:4s} spread of the raw surprise {sd[m].mean():.4f} (pieces from {sd[m].min():.4f} to {sd[m].max():.4f}) | reward x10: mean {r[m].mean():+.4f}, spread {r[m].std():.4f} | rests {np.mean(L[m, :, 51] == 3):.2f} | belly {L[m, :, 32].mean():.2f}')
q = {k: np.mean([sd[m].mean() for m in range(M) if (KIND[m] if KIND[m] in (HOME, 'old') else 'new') == k]) for k in (HOME, 'old', 'new')}; print('home', round(q[HOME], 4), 'childhood', round(q['old'], 4), 'new', round(q['new'], 4), '| home against new: one', round(q['new'] / q[HOME], 1), 'th')
