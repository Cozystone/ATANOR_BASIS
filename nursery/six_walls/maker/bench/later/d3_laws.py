# d2 once more with other dice and other tables: the old way, the two rules written by hand (the ceiling), the two laws (mend the arm, wear the place), and the laws with the same mark on the arm that went in vain.  Each life's own belly is kept, so that the difference can be told with its uncertainty.
import torch; torch.set_num_threads(3)
import sys, os, time, gc, numpy as np
for x_ in gc.get_objects():
    if type(x_).__name__ == 'Renderer':
        try: x_.close(); print('an old drawer shut', flush=True)
        except BaseException as e_: print('could not shut', repr(e_)[:80])
x_ = None; gc.collect(); import plain_5 as J, infant2 as I; sys.modules.pop('body', None); import body
G_ = globals(); DICE, VISITS, each, SET = (G_.get(k, d) for k, d in (('DICE', 47), ('VISITS', 2), ('each', 6), ('SET', {}))); [setattr(body, k, v) for k, v in SET.items()]; WAYS = ['the old way', 'two rules (ceiling)', 'both laws', 'both laws, arm marked too']; BIRTH = [4283, 4284, 4285, 4286]; M, n = 4, len(WAYS) * each; N = M * n; way = np.tile(np.repeat(np.arange(len(WAYS)), each), M); m = torch.load(body.HERE + 'body_g5.pt', map_location='cpu', weights_only=False)['n']
B = body.Body(N, DICE, grown='body_g5.pt', who=[(i % each + i // n * each) % m for i in range(N)], cap=1, pairs=1); B.frozen = True; B.retry, B.mend, B.wear, B.tire = way == 1, way >= 2, way >= 2, way == 3; OP = 1901858568; p = J.load([f'out/snap/one5_yIL892ADGHKNPRJm_{b}_u300.pt' for b in BIRTH]); g = torch.Generator().manual_seed(DICE); ev = lambda x: x.view(M, n, *x.shape[1:]).float(); st, felt, store, t0 = J.fresh(M, n, opts=OP), torch.zeros(N, 17), torch.full((N,), .5), time.time(); T = B.room('9'); print('lives', N, 'bodies in the file', m, SET, flush=True); LOG, so_, OWN = [], B.so, np.zeros((VISITS, 64, N))
def so(i, h, p, q, to, seen, arm):
    S_ = body.Hd.spot(np.stack([z_[None, i, 1 + a:3 + a] for a in B.arms.q], 1))[0]; D_ = np.where(on_[i], np.linalg.norm(S_ - p, axis=1), 999.); k = int(D_.argmin()); LOG.append([w.visit, w.t, i, *p, int(arm), q is not None, *(seen if seen is not None else (np.nan,) * 2), *(S_[k] if D_[k] < 900 else (np.nan,) * 2)]); so_(i, h, p, q, to, seen, arm)
B.so = so
for v in range(VISITS):
    w = T(N, g, True); w.floor, w.harm, w.room, w.wide, w.store = .2, 1., '#', n, store.clone()
    for t in range(64):
        w.sense(); z_, on_ = w.z.copy(), w.on.copy(); lk, sto, al = w.look.clone(), w.store.float().clone(), w.alive.clone(); hush = (w.lamp <= 0).float(); lg, _, _, st = J.beat(p, ev(lk), ev(sto), ev(torch.zeros(N)), ev(w.sound.float() * hush[:, None]), ev(felt), st, OP, el=torch.full((M, n), w.took)); a = lg.reshape(N, 4).argmax(1); r, e, *_ = w.step(a); x = w.savour.float(); felt = J.felt_of(lk, e, a, x, al.float()); OWN[v, t] = x.numpy() / .3
    store = w.store.float(); base = OWN[v].mean(0)[way == 0]
    for k, nm in enumerate(WAYS): c = {q: z[way == k] for q, z in w.count.items()}; s_ = {q: z.sum() for q, z in c.items()}; y = OWN[v].mean(0)[way == k]; print(f"table {v + 1} {nm:26s} | belly's gain a look {y.mean():.3f} (sure to {y.std() / len(y) ** .5:.3f}), by birth {' '.join(f'{z:.2f}' for z in y.reshape(M, each).mean(1))}, more than the old way in {(y > base).mean():.2f} of lives | touches something {s_['touched'] / s_['reached']:.3f}, goes to a true thing {s_['real'] / s_['reached']:.3f} and meets that one first {s_['landed'] / s_['real']:.3f} | sees of the things there {s_['found'] / s_['there']:.3f}, of what it takes for things are {s_['found'] / s_['taken']:.3f} | {time.time() - t0:.0f} s", flush=True)
np.savez_compressed(body.HERE + f'vain_{DICE}.npz', L=np.array(LOG, float), way=way, ways=np.array(WAYS), own=OWN.astype(np.float32)); y = OWN.mean((0, 1)); print('both tables | ' + ' | '.join(f'{nm} {y[way == k].mean():.3f}' + (f' (more than the old way {(y[way == k] - y[way == 0]).mean():+.3f}, sure to {(y[way == k] - y[way == 0]).std() / (M * each) ** .5:.3f})' if k else '') for k, nm in enumerate(WAYS)))
