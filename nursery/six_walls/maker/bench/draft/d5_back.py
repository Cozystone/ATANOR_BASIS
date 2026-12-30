# 10:55: p1_rank.py found that of the things the eye loses, .69 are held off by the law of looking back that WE gave (a place just reached for stands out less, 4 of about 5, fading by .94 a look: half of it is left after eleven looks, 14 seconds).  In people looking back is held off for one to three seconds (Posner and Cohen 1984; Klein 2000).  So: the same law, gone sooner: .80 a look (three looks, 4 s), .60 (one look and a half, 1.7 s), or not at all.  Places kept, arm mended, other tables and dice.
# LINES BEFORE: the law gone sooner is taken if she finds .03 more of what is there (now about .84) and no more than .03 more of her reaches go in vain ; the belly (sure to about .03) must not fall by more than .02.  I expect .60: found .89, in vain .17.
import torch; torch.set_num_threads(3)
import sys, os, time, gc, numpy as np
for x_ in gc.get_objects():
    if type(x_).__name__ == 'Renderer':
        try: x_.close(); print('an old drawer shut', flush=True)
        except BaseException as e_: print('could not shut', repr(e_)[:80])
x_ = None; gc.collect(); import plain_5 as J, infant2 as I; sys.modules.pop('body', None); import body
G_ = globals(); DICE, VISITS, each, SET = (G_.get(k, d) for k, d in (('DICE', 75), ('VISITS', 2), ('each', 6), ('SET', {}))); [setattr(body, k, v) for k, v in SET.items()]; WAYS = ['held off .94 a look (now)', 'held off .80', 'held off .60', 'not held off']; BIRTH = [4283, 4284, 4285, 4286]; M, n = 4, len(WAYS) * each; N = M * n; way = np.tile(np.repeat(np.arange(len(WAYS)), each), M); m = torch.load(body.HERE + 'body_g5.pt', map_location='cpu', weights_only=False)['n']
B = body.Body(N, DICE, grown='body_g5.pt', who=[(i % each + i // n * each) % m for i in range(N)], cap=1, pairs=1); B.frozen = True; B.mend, B.wear, B.seats = True, way < 3, True; B.laws = dict(FADE=np.array([.94, .80, .60, .60])[way]); OP = 1901858568; p = J.load([f'out/snap/one5_yIL892ADGHKNPRJm_{b}_u300.pt' for b in BIRTH]); g = torch.Generator().manual_seed(DICE); ev = lambda x: x.view(M, n, *x.shape[1:]).float(); st, felt, store, t0 = J.fresh(M, n, opts=OP), torch.zeros(N, 17), torch.full((N,), .5), time.time(); T = B.room('9'); print('lives', N, 'bodies in the file', m, SET, flush=True); LOG, so_, OWN = [], B.so, np.zeros((VISITS, 64, N))
def so(i, h, p, q, to, seen, arm):
    S_ = body.Hd.spot(np.stack([z_[None, i, 1 + a:3 + a] for a in B.arms.q], 1))[0]; D_ = np.where(on_[i], np.linalg.norm(S_ - p, axis=1), 999.); k = int(D_.argmin()); LOG.append([w.visit, w.t, i, *p, int(arm), q is not None, *(seen if seen is not None else (np.nan,) * 2), *(S_[k] if D_[k] < 900 else (np.nan,) * 2)]); so_(i, h, p, q, to, seen, arm)
B.so = so
for v in range(VISITS):
    w = T(N, g, True); w.floor, w.harm, w.room, w.wide, w.store = .2, 1., '#', n, store.clone()
    for t in range(64):
        w.sense(); z_, on_ = w.z.copy(), w.on.copy(); lk, sto, al = w.look.clone(), w.store.float().clone(), w.alive.clone(); hush = (w.lamp <= 0).float(); lg, _, _, st = J.beat(p, ev(lk), ev(sto), ev(torch.zeros(N)), ev(w.sound.float() * hush[:, None]), ev(felt), st, OP, el=torch.full((M, n), w.took)); a = lg.reshape(N, 4).argmax(1); r, e, *_ = w.step(a); x = w.savour.float(); felt = J.felt_of(lk, e, a, x, al.float()); OWN[v, t] = x.numpy() / .3
    store = w.store.float(); base = OWN[v].mean(0)[way == 0]
    for k, nm in enumerate(WAYS): c = {q: z[way == k] for q, z in w.count.items()}; s_ = {q: z.sum() for q, z in c.items()}; y = OWN[v].mean(0)[way == k]; print(f"table {v + 1} {nm:26s} | belly's gain a look {y.mean():.3f} (sure to {y.std() / len(y) ** .5:.3f}), by birth {' '.join(f'{z:.2f}' for z in y.reshape(M, each).mean(1))}, more than the old way in {(y > base).mean():.2f} of lives | touches something {s_['touched'] / s_['reached']:.3f}, goes to a true thing {s_['real'] / s_['reached']:.3f} and meets that one first {s_['landed'] / s_['real']:.3f} | sees of the things there {s_['found'] / s_['there']:.3f}, of what it takes for things are {s_['found'] / s_['taken']:.3f} | {time.time() - t0:.0f} s", flush=True)
Q = np.array(LOG, float); [print(f'{nm:26s} | reaches {int((way[Q[:, 2].astype(int)] == k).sum())}, in vain {1 - Q[way[Q[:, 2].astype(int)] == k, 6].mean():.3f}') for k, nm in enumerate(WAYS)]; np.savez_compressed(body.HERE + f'back_{DICE}.npz', L=np.array(LOG, float), way=way, ways=np.array(WAYS), own=OWN.astype(np.float32)); y = OWN.mean((0, 1)); print('both tables | ' + ' | '.join(f'{nm} {y[way == k].mean():.3f}' + (f' (more than the old way {(y[way == k] - y[way == 0]).mean():+.3f}, sure to {(y[way == k] - y[way == 0]).std() / (M * each) ** .5:.3f})' if k else '') for k, nm in enumerate(WAYS)))

if os.environ.get('LAST') != '0': open('WORK/maker/bench/two_in/stop', 'w').write('x')
sys.modules.pop('body', None)
