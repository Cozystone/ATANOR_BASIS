# Tables to be examined at after a lived day (09:55): film scenes that no brain has met at any table (exam_ films; the eye learnt on others), the present body and the taught eye, dice 61, the four births as they were born, nobody speaks.  Only what the eye saw is kept: maker/day/unseen.npz (table_day.py plays it back).
import torch; torch.set_num_threads(3)
import sys, os, time, gc, importlib.util as U, numpy as np
for x_ in gc.get_objects():
    if type(x_).__name__ == 'Renderer':
        try: x_.close(); print('an old drawer shut', flush=True)
        except BaseException as e_: print('could not shut', repr(e_)[:80])
x_ = None; gc.collect(); S0 = 'WORK/'; sys.path.append(S0 + 'maker/day')
import plain_5 as J, infant2 as I; sys.modules.pop('body', None); import body, bank_np
N, DICE, FILMS, OUT_ = [globals().get(k, d) for k, d in (('N_', 192), ('DICE_', 61), ('FILMS_', 'exam_'), ('OUT_', 'unseen'))]; M, n = 4, N // 4; m = torch.load(body.HERE + 'body_g5.pt', map_location='cpu', weights_only=False)['n']; B = body.Body(N, DICE, grown='body_g5.pt', who=[i % m for i in range(N)], cap=1, pairs=1, exam=FILMS); B.frozen = True; B.mend = B.wear = True; B.eye = body.Eyes(N, torch.load(S0 + 'maker/eye/eyes_turn.pt', weights_only=True, map_location='cpu')['tables, same = same thread']); B.eye.eval(); B.talk = None
OP = 1901858568; p = J.load([f'out/snap/one5_yIL892ADGHKNPRJm_{b}_u300.pt' for b in (4283, 4284, 4285, 4286)]); g = torch.Generator().manual_seed(DICE); ev = lambda x: x.view(M, n, *x.shape[1:]).float(); st, felt, t0 = J.fresh(M, n, opts=OP), torch.zeros(N, 17), time.time(); w = B.room('9')(N, g, True); w.floor, w.harm, w.room, w.wide = .2, 1., '#', n; L_, Q_, NB_, f3 = [], [], [], w.f3.copy()
for t in range(64):
    w.sense(); lk, al = w.look.clone(), w.alive.clone(); st_ = J.beat(p, ev(lk), ev(w.store), ev(torch.zeros(N)), ev(torch.zeros(N, 8)), ev(felt), st, OP, el=torch.full((M, n), w.took)); st = st_[3]; a = st_[0].reshape(N, 4).argmax(1); L_.append(lk.numpy().copy()); Q_.append(w.near.copy()); NB_.append(w.nb.copy()); r, e, *_ = w.step(a); felt = J.felt_of(lk, e, a, w.savour.float(), al.float())
print(body.tale([w.count], N)[:560], f'| {time.time() - t0:.0f} s', flush=True); L, Q = bank_np.cut(np.stack(L_), np.stack(Q_), np.stack(NB_)); np.savez_compressed(S0 + f'maker/day/{OUT_}.npz', look=L.astype(np.float16), near=Q, film=f3); print('written', OUT_, L.shape, 'things found', np.mean([(Q == k).any(2).mean() for k in range(3)]).round(3), 'films', len(np.unique(f3)), flush=True)
