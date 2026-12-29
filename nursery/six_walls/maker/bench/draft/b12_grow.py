# (and what made something happen is done again, 06:10) bodies grow up at the table where things stay and keep one picture of the bare cloth (body.py of 06:00): the home child's brain, untouched, one mind and one belly all through, between two visits a room of childhood.  N lives side by side, each its own newborn body.
import sys, os, time, importlib, numpy as np, torch
import plain_5 as J, infant2 as I; sys.modules.pop('body', None); import body; HERE = body.HERE; N, VISITS, SEED, TAG = 4, 36, 11, 'g5'; CHILD = 'yIL892ADGHKNPRJm'
t0 = time.time(); B = body.Body(N, SEED); print(f'body made in {time.time() - t0:.1f} s | words to live with {len(B.talk[False][1])} (sayings a word {int(B.talk[False][1].min())} to {int(B.talk[False][1].max())}), for exams {len(B.talk[True][1])}', flush=True)
I.WORLDS['#'] = B.room('9'); OP = 1901858568; p = J.load(['out/snap/one5_yIL892ADGHKNPRJm_4286_u300.pt']); g = torch.Generator().manual_seed(SEED); st, felt, store = J.fresh(1, N, opts=OP), torch.zeros(N, 17), torch.full((N,), .6); ev = lambda x: x.view(1, N, *x.shape[1:]).float(); few = []
for v in range(VISITS):
    if os.path.exists(HERE + '../bench/leave'): print('left early, asked to', flush=True); break
    for k in ('#', CHILD[v % 16]):
        w = I.WORLDS[k](N, g, False); w.floor, w.harm, w.room, w.wide, w.store = .2, 1., k, 1, store.clone(); t = time.time()
        for q in range(64):
            w.sense(); el = torch.full((1, N), float(getattr(w, 'took', 1.))); snd = w.sound.float() if torch.is_tensor(w.sound) else torch.zeros(N, 8); lamp = w.lamp.float() if torch.is_tensor(w.lamp) else torch.zeros(N); lk, sto, al = w.look.clone(), w.store.float().clone(), w.alive.clone(); lg, val, _, st = J.beat(p, ev(lk), ev(sto), ev(lamp), ev(snd), ev(felt), st, OP, el=el); a = torch.multinomial(lg.reshape(N, 4).softmax(1), 1, generator=g)[:, 0]; r, e, *_ = w.step(a); felt = J.felt_of(lk, e, a, (w.savour if hasattr(w, 'savour') else r).float(), al.float())
        store = w.store.float()
        if k == '#':
            took = (time.time() - t) / 64 * 1000; t = time.time(); B.learn(30); few.append(w.count)
            if (v + 1) % 3 == 0 or v == VISITS - 1: print(f"visit {v + 1:3d} ({(v + 1) * 64 * 1.24 / 60:.0f} min at the table) | {body.tale(few, N)} | moved by somebody {sum(c['shifted'].sum() for c in few) / (len(few) * N):.1f} a visit | pictures {B.nx.tolist()} pairs {B.ne.tolist()} ready {B.ready.tolist()} | a look {took:.0f} ms, practising {time.time() - t:.1f} s | belly {float(store.mean()):.2f}", flush=True); few = []; torch.save(B.keep(True), HERE + f'body_{TAG}.pt')
