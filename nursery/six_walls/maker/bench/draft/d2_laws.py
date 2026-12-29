# One reach in four is made in vain at the place where the last one was made in vain.  Two LAWS of a body (the measure of the arm moves by the miss; a place just gone to stands out less for a while) against two RULES written by hand (the ceiling) and the old way.  The brain alone, nobody calls; exam films; bodies of 32 minutes, still; the same sixteen bodies in every way; two tables.
import torch; torch.set_num_threads(3)
import sys, os, time, gc, numpy as np
for x_ in gc.get_objects():
    if type(x_).__name__ == 'Renderer':
        try: x_.close(); print('an old drawer shut', flush=True)
        except BaseException as e_: print('could not shut', repr(e_)[:80])
x_ = None; gc.collect(); import plain_5 as J, infant2 as I; sys.modules.pop('body', None); import body
G_ = globals(); DICE, VISITS, each, SET = (G_.get(k, d) for k, d in (('DICE', 43), ('VISITS', 2), ('each', 4), ('SET', {}))); [setattr(body, k, v) for k, v in SET.items()]; WAYS = ['the old way', 'two rules (ceiling)', 'mend the arm', 'wear the place', 'both laws']; BIRTH = [4283, 4284, 4285, 4286]; M, n = 4, len(WAYS) * each; N = M * n; way = np.tile(np.repeat(np.arange(len(WAYS)), each), M); m = torch.load(body.HERE + 'body_g5.pt', map_location='cpu', weights_only=False)['n']
B = body.Body(N, DICE, grown='body_g5.pt', who=[(i % each + i // n * each) % m for i in range(N)], cap=1, pairs=1); B.frozen = True; B.retry, B.mend, B.wear = way == 1, np.isin(way, (2, 4)), np.isin(way, (3, 4)); OP = 1901858568; p = J.load([f'out/snap/one5_yIL892ADGHKNPRJm_{b}_u300.pt' for b in BIRTH]); g = torch.Generator().manual_seed(DICE); ev = lambda x: x.view(M, n, *x.shape[1:]).float(); st, felt, store, t0 = J.fresh(M, n, opts=OP), torch.zeros(N, 17), torch.full((N,), .5), time.time(); T = B.room('9'); print('lives', N, 'bodies in the file', m, SET, flush=True); LOG, so_ = [], B.so
def so(i, h, p, q, to, seen, arm):
    S_ = body.Hd.spot(np.stack([z_[None, i, 1 + a:3 + a] for a in B.arms.q], 1))[0]; D_ = np.where(on_[i], np.linalg.norm(S_ - p, axis=1), 999.); k = int(D_.argmin()); LOG.append([w.visit, w.t, i, *p, int(arm), q is not None, *(seen if seen is not None else (np.nan,) * 2), *(S_[k] if D_[k] < 900 else (np.nan,) * 2)]); so_(i, h, p, q, to, seen, arm)
B.so = so
for v in range(VISITS):
    w = T(N, g, True); w.floor, w.harm, w.room, w.wide, w.store = .2, 1., '#', n, store.clone(); eat = np.zeros((4, len(WAYS)))
    for t in range(64):
        w.sense(); z_, on_ = w.z.copy(), w.on.copy(); lk, sto, al = w.look.clone(), w.store.float().clone(), w.alive.clone(); hush = (w.lamp <= 0).float(); lg, _, _, st = J.beat(p, ev(lk), ev(sto), ev(torch.zeros(N)), ev(w.sound.float() * hush[:, None]), ev(felt), st, OP, el=torch.full((M, n), w.took)); a = lg.reshape(N, 4).argmax(1); r, e, *_ = w.step(a); x = w.savour.float(); felt = J.felt_of(lk, e, a, x, al.float())
        for k in range(len(WAYS)): eat[t // 16, k] += (x.numpy()[way == k] / .3).mean() / 16
    store = w.store.float()
    for k, nm in enumerate(WAYS): c = {q: z[way == k] for q, z in w.count.items()}; s_ = {q: z.sum() for q, z in c.items()}; print(f"table {v + 1} {nm:20s} | belly's gain a look, by quarters {' '.join(f'{z:.2f}' for z in eat[:, k])} mean {eat[:, k].mean():.3f} | touches something {s_['touched'] / s_['reached']:.3f}, goes to a true thing {s_['real'] / s_['reached']:.3f} and meets that one first {s_['landed'] / s_['real']:.3f} | sees of the things there {s_['found'] / s_['there']:.3f}, of what it takes for things are {s_['found'] / s_['taken']:.3f} | {time.time() - t0:.0f} s", flush=True)
L = np.array(LOG, float); np.savez_compressed(body.HERE + f'vain_{DICE}.npz', L=L, way=way, ways=np.array(WAYS)); print('written', L.shape)
for k, nm in enumerate(WAYS):
    q = L[way[L[:, 2].astype(int)] == k]; miss = q[:, 6] == 0; real = np.hypot(q[:, 9] - q[:, 3], q[:, 10] - q[:, 4]) < 15; f_ = np.isfinite(q[:, 7]); off = np.hypot(q[:, 7] - q[:, 3], q[:, 8] - q[:, 4]); rep = n_ = 0
    for i in np.unique(q[:, 2]):
        a = q[q[:, 2] == i]; prev = None
        for x in a:
            if prev is not None and prev[0] == x[0] and prev[6] == 0 and np.hypot(*(prev[3:5] - x[3:5])) < 12: rep += 1
            prev = x
    print(f'{nm:20s} | reaches {len(q)}, in vain {miss.mean():.3f}, straight again where the last was in vain {rep / len(q):.3f} | of the vain ones: a true thing stood there {real[miss].mean():.2f}; fingers seen on something hard {f_[miss].mean():.2f}, then beside the place meant by (dots, median) {np.nanmedian(off[miss & real]) if (miss & real & f_).any() else np.nan:.0f} where a thing stood, {np.nanmedian(off[miss & ~real]) if (miss & ~real & f_).any() else np.nan:.0f} where none did')
