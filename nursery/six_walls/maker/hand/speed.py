import time, numpy as np, arms as A, find as Fd, changed as Ch, hand as Hd, torch
L = np.load(Hd.EYE + 'l2_pic.npy', mmap_mode='r'); a = A.Arms(16, 5, cloth=True); r = a.r; P = a.places(16); laps = [Fd.cloth(r, L) for _ in range(16)]; sk = [[L[i, j, 1] for j in range(3)] for i in range(16)]
def t(name, f, k): q = time.time(); [f(i) for i in range(k)]; print(f'{name:40s} {(time.time() - q) / k * 1000:.1f} ms', flush=True)
a.picture(P[0], sk[0]); t('lay a cloth', lambda i: a.lay(laps[i % 16]), 100); t('picture, no new skins', lambda i: a.picture(P[i % 16]), 100); t('picture with new skins', lambda i: a.picture(P[i % 16], sk[i % 16]), 100)
def one(i): import mujoco; mujoco.mj_setState(a.m, a.show, a.state(P[i % 16]), A.STATE); mujoco.mj_forward(a.m, a.show)
t('   of it: putting the state', one, 100); t('   scene only', lambda i: a.see_.update_scene(a.show, 'head'), 100); t('   render only', lambda i: a.see_.render(), 100)
b = a.picture(P[0], sk[0]); c = a.picture(P[1], sk[0]); t('what changed', lambda i: Ch.gone(b, c), 50); t('stretch of 16 bodies', lambda i: a.stretch(P, np.zeros(16, int), np.zeros((16, 3)), True), 20); f = Fd.Find(); torch.set_num_threads(4); x = torch.from_numpy(np.stack([b] * 16)); t('finder on 16 pictures, processor', lambda i: f(x), 10); print('shadow size', a.m.vis.quality.shadowsize, 'samples', a.m.vis.quality.offsamples)
