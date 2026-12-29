# are the twins of home_flock_twins.py in one and the same world until their own hands differ?  (no learning, two calls of eight visits)
import os, sys, subprocess, time, torch, numpy as np; from multiprocessing.connection import Listener
d = 'WORK/life_home/'; os.makedirs(d + 'twtry', exist_ok=True); pipe = r'\\.\pipe\twtry_%d' % os.getpid(); env = dict(os.environ, TWINS='8', KEEPD='1', SAY=d + 'twtry', PART='1024'); hear = Listener(pipe, family='AF_PIPE'); ps = subprocess.Popen([sys.executable, d + 'home_flock_twins.py', pipe, '16', '71', '3'], env=env); C = hear.accept(); assert C.recv() == 'up'
z = torch.load('out/snap/one5_yIL892ADGHKNPRJm_4286_u300.pt', map_location='cpu', weights_only=True); brain = {k: np.stack([v.float().numpy()] * 16) for k, v in z.items()}; t0 = time.time(); L = []
for v in (['"' * 16, 'y' * 16, '"' * 16, '8' * 16, '"' * 16, 'G' * 16, '"' * 16, 'm' * 16], ['"' * 16] * 8): C.send((brain, v)); L.append(C.recv()[0])
C.send(None); ps.wait(); L = np.concatenate(L, 1); print('looks', L.shape, f'{(time.time() - t0) / L.shape[1] * 1000:.1f} ms a look')
for w in range(2):
    first, ok = [], []
    for j in range(1, 8): a, b = L[w * 8], L[w * 8 + j]; t = int(np.argmax(a[:, 51] != b[:, 51])); first.append(t); ok.append(bool((a[:t + 1, :51] == b[:t + 1, :51]).all()))
    print('world', w, 'first look at which the hands differ', first, '| everything seen, heard and felt until then the same:', ok)
s = torch.load(d + 'twtry/s1.pt', weights_only=False); print('plays (red blue yellow) of every copy', s['plays'].long().tolist(), '| memory', [tuple(x.shape) for x in s['st']])
