# a smoke test of the table as one outing in a flock: six copies, a part of them at the table at a time, the rest in rooms of childhood; how long a look takes, do the right bodies grow?
import sys, os, time, importlib, numpy as np, torch
os.environ.update(COPIES='6', PRACTISE='20', BODIES='WORK/maker/hand/flock_bodies.pt'); os.environ.pop('GROWN', None)
import plain_5 as J, infant2 as I; [sys.modules.pop(k, None) for k in ('body', 'table_room')]; import table_room as TR; M, OP = 6, 1901858568; p = {k: v.repeat(M, *[1] * (v.dim() - 1)) for k, v in J.load(['out/snap/one5_yIL892ADGHKNPRJm_4286_u300.pt']).items()}; g = torch.Generator().manual_seed(1); st, store, felt = J.fresh(M, 1, opts=OP), torch.full((M,), .5), torch.zeros(M, 17); r_ = np.random.default_rng(3)
for v in range(8):
    ks = [('탁' if r_.random() < (.8 if i < 3 else .2) else 'yIL892ADGHKNPRJm'[r_.integers(16)]) for i in range(M)]; ws = []; t0 = time.time()
    for k in sorted(set(ks)): ix = torch.tensor([i for i, x in enumerate(ks) if x == k]); w = I.WORLDS[k](len(ix), g, False); hasattr(w, 'bodies') and w.bodies(ix); w.floor, w.harm, w.room, w.wide, w.store = .2, 1., k, 1, store[ix].clone(); ws.append((ix, w))
    held = 0
    for t in range(64):
        look, snd, lamp, sto, al, el = torch.zeros(M, 3, 8), torch.zeros(M, 8), torch.zeros(M), torch.zeros(M), torch.zeros(M), torch.ones(M)
        for ix, w in ws:
            w.sense(); look[ix] = w.look.float(); sto[ix] = w.store.float(); al[ix] = w.alive.float(); el[ix] = float(getattr(w, 'took', 1.))
            if torch.is_tensor(w.sound): snd[ix] = w.sound.float()
            if torch.is_tensor(w.lamp): lamp[ix] = w.lamp.float()
        lg, v_, _, st = J.beat(p, look[:, None], sto[:, None], lamp[:, None], snd[:, None], felt[:, None], st, OP, el=el[:, None]); a = torch.multinomial(lg.reshape(M, 4).softmax(1), 1, generator=g)[:, 0]; s, e = torch.zeros(M), torch.zeros(M, dtype=torch.long)
        for ix, w in ws: r, e_, ok, pr, _ = w.step(a[ix]); e[ix] = e_; s[ix] = (w.savour if hasattr(w, 'savour') else r).float(); held += int((ok.float() < 0).sum())
        felt = J.felt_of(look, e, a, s, al)
    for ix, w in ws: store[ix] = w.store.float()
    print(f'visit {v + 1} {"".join(ks)} | {(time.time() - t0) / 64 * 1000:.0f} ms a look, practising in it | looks nothing is learnt from {held} | changes seen a copy {TR.B.nt.tolist()} pictures {TR.B.nx.tolist()} ready {TR.B.ready.tolist()}', flush=True)
