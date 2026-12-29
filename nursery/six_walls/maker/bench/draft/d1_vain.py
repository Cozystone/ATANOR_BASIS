# Does it help to try another way where the last reach changed nothing, and to give a place up after three ways in vain (body.py, 08:10)?  Every other life the old way; the brain alone, no calls; exam films; body of 32 minutes, still; two tables.
import torch; torch.set_num_threads(3)
import sys, os, time, gc, numpy as np
for x_ in gc.get_objects():
    if type(x_).__name__ == 'Renderer':
        try: x_.close(); print('an old drawer shut', flush=True)
        except BaseException as e_: print('could not shut', repr(e_)[:80])
x_ = None; gc.collect(); import plain_5 as J, infant2 as I; sys.modules.pop('body', None); import body
G_ = globals(); DICE, VISITS, n, ASIDE = (G_.get(k, d) for k, d in (('DICE', 43), ('VISITS', 2), ('n', 16), ('ASIDE', .08))); body.ASIDE = ASIDE; BIRTH = [4283, 4284, 4285, 4286]; M = 4; N = M * n; m = torch.load(body.HERE + 'body_g5.pt', map_location='cpu', weights_only=False)['n']
B = body.Body(N, DICE, grown='body_g5.pt', who=[(i // 2) % m for i in range(N)], cap=1, pairs=1); B.frozen = True; B.retry = np.arange(N) % 2 == 0; OP = 1901858568; p = J.load([f'out/snap/one5_yIL892ADGHKNPRJm_{b}_u300.pt' for b in BIRTH]); g = torch.Generator().manual_seed(DICE); ev = lambda x: x.view(M, n, *x.shape[1:]).float(); st, felt, store, t0 = J.fresh(M, n, opts=OP), torch.zeros(N, 17), torch.full((N,), .5), time.time(); T = B.room('9'); print('aside', ASIDE, '| lives', N, flush=True)
for v in range(VISITS):
    w = T(N, g, True); w.floor, w.harm, w.room, w.wide, w.store = .2, 1., '#', n, store.clone(); eat = np.zeros((4, 2)); run = np.zeros((4, 2))
    for t in range(64):
        w.sense(); lk, sto, al = w.look.clone(), w.store.float().clone(), w.alive.clone(); hush = (w.lamp <= 0).float(); lg, _, _, st = J.beat(p, ev(lk), ev(sto), ev(torch.zeros(N)), ev(w.sound.float() * hush[:, None]), ev(felt), st, OP, el=torch.full((M, n), w.took)); a = lg.reshape(N, 4).argmax(1); r, e, *_ = w.step(a); x = w.savour.float(); felt = J.felt_of(lk, e, a, x, al.float())
        for k in (0, 1): eat[t // 16, k] += (x.numpy()[k::2] / .3).mean() / 16
    store = w.store.float()
    for k, nm in ((0, 'tries another way'), (1, 'the old way')): c = {q: z[k::2] for q, z in w.count.items()}; print(f"table {v + 1} {nm:18s} | belly's gain a look by quarters {' '.join(f'{z:.2f}' for z in eat[:, k])} | {body.tale([c], N // 2)[len('called, meets the right one first '):][:640]} | {time.time() - t0:.0f} s", flush=True)
