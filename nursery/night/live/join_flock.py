"""All copies of the child awake side by side in ONE process (12-30 02:15; walker2.py gave every copy a process of its own and filled the machine's memory).  Each copy lives its own uncut life, one look a second: its belly, quick memory and what it felt last go on from call to call.
python night/live/flock.py PIPE COPIES DICE THREADS
(12-30 06:30, seat 기억: join_flock.py = flock.py, and it hands over the memory every copy had at the first look of every fourth visit when KEEP=1, as in the lead's kept_flock.py ; ASKMET=1: kept_board.met)"""
import os, sys, io; ARG = sys.argv[1:]; os.environ['CPU'] = '1'; os.environ['CUDA_VISIBLE_DEVICES'] = '-1'; sys.path[:0] = ['fast9', '.', 'gates', 'body', 'night/live']; sys.argv = ['x', '-']; FOOD = os.environ.get('FOOD') == '1'
if FOOD: sys.path.append('../na_check'); import gift      # na's gift of 12-30: a memory sheet is trusted by how well it foretold food in this life
import torch; torch.set_num_threads(int(ARG[3]))
import numpy as np, plain_5 as J, infant2 as I, roomsS, roomM, roomsQ, roomW, roomX, room8n, roomR, roomN, roomL, roomT, roomF, roomO, roomE_field, roomE_craft, dreamroom
for x in os.environ.get('ROOMFILES', '').split(','): x and __import__(x)
from multiprocessing.connection import Client
KEEP = os.environ.get('KEEP') == '1'
if os.environ.get('ASKMET') == '1': import kept_board; kept_board.met(J)
CHANCES, HAND = os.environ.get('CHANCES') == '1', os.environ.get('HAND') == '1'; OP = gift.OP if FOOD else 1901858568; DEV, A, K, D = I.DEV, I.A, I.K, I.D; c = Client(ARG[0], family='AF_PIPE'); M, DICE = int(ARG[1]), int(ARG[2]); g = torch.Generator(device=DEV).manual_seed(DICE); torch.manual_seed(DICE); st, store, felt = J.fresh(M, 1, opts=OP), torch.full((M,), .5), torch.zeros(M, 17); c.send('up')
with torch.no_grad():
    while True:
        got = c.recv()
        if got is None: break
        if isinstance(got, str): b_ = io.BytesIO(); torch.save((st, store, felt, g.get_state(), torch.get_rng_state()), b_); c.send(b_.getvalue()); continue
        if got[0] == 'load': st, store, felt, a_, b_ = torch.load(io.BytesIO(got[1]), weights_only=False); g.set_state(a_); torch.set_rng_state(b_); continue
        if got[0] == 'shift': I.WORLDS['\u2302'].come_other(got[1]); continue
        brain, visits = got; bel, seen_ = 0., 0; p = {k: torch.from_numpy(v) for k, v in brain.items()}; line = []; fed = torch.zeros(M); held = []
        for iv_, ks in enumerate(visits):      # one visit: a letter for every copy
            if KEEP and iv_ % 4 == 0: held.append([x.numpy().copy() for x in st])
            ws = []
            for k in sorted(set(ks)): ix = torch.tensor([i for i, x in enumerate(ks) if x == k]); w = I.WORLDS[k](len(ix), g, False); w.floor = .2; w.harm = 1.; w.room = k; w.wide = 1; w.store = store[ix].clone(); hasattr(w, 'came') and w.came(ix); ws.append((ix, w))
            letter = torch.tensor([float(ord(x)) for x in ks])
            for t in range(64):
                look, snd, lamp, sto, al = torch.zeros(M, K, D), torch.zeros(M, 8), torch.zeros(M), torch.zeros(M), torch.zeros(M)
                for ix, w in ws:
                    w.sense(); look[ix] = w.look.float(); sto[ix] = w.store.float(); al[ix] = w.alive.float()
                    if torch.is_tensor(w.sound): snd[ix] = w.sound.float()
                    if torch.is_tensor(w.lamp): lamp[ix] = w.lamp.float()
                lg, v_, _, st = J.beat(p, look[:, None], sto[:, None], lamp[:, None], snd[:, None], felt[:, None], st, OP); lp = lg.reshape(M, A).log_softmax(1); a = torch.multinomial(lp.exp(), 1, generator=g)[:, 0]; x = torch.cat([look.flatten(1), snd, sto[:, None], lamp[:, None], felt], 1); r, s, ok, pr, e = torch.zeros(M), torch.zeros(M), torch.zeros(M), torch.zeros(M), torch.zeros(M, dtype=torch.long)
                for ix, w in ws: r_, e_, ok_, pr_, _ = w.step(a[ix]); r[ix] = r_.float(); e[ix] = e_; ok[ix] = ok_.float(); pr[ix] = pr_.float(); s[ix] = (w.savour if hasattr(w, 'savour') else r_).float(); fed[ix] += (w.store <= .2001).float()
                felt = J.felt_of(look, e, a, s, al); line.append(torch.cat([x, torch.stack([a.float(), r, s, lp.gather(1, a[:, None])[:, 0], letter, ok, pr, v_.reshape(M)], 1), *([(J.trusted(st) if hasattr(J, 'trusted') else st[5][..., J.GB:2 * J.GB]).reshape(M, -1)] if FOOD else []), *([lp.exp()] if CHANCES else [])], 1))
                if HAND and t >= 8: bel, seen_ = bel + J.belief(p, st[5][..., J.GB:J.GB + J.G1]).reshape(M, -1), seen_ + 1
            for ix, w in ws: store[ix] = w.store.float()
        c.send((torch.stack(line, 1).numpy(), fed.numpy(), held, *(((bel / seen_).numpy(),) if HAND else ())))
