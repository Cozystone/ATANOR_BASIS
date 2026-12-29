"""One copy of the child, awake, in a process of its own (12-30, for night/live/twenty2.py; with what it thought its worth was at every look).  It is told its brain and which rooms come next, lives them one look a second, and hands back what it lived.  Its belly, its quick memory and what it felt last go on from call to call: one uncut life.  No notebooks, no store beside the brain.   python night/live/walker.py PIPE NUMBER DICE"""
import os, sys, io; ARG = sys.argv[1:]; os.environ['CPU'] = '1'; os.environ['CUDA_VISIBLE_DEVICES'] = '-1'; sys.path[:0] = ['fast9', '.', 'gates', 'body']; sys.argv = ['x', '-']
import torch; torch.set_num_threads(1)
import numpy as np, plain_5 as J, infant2 as I, roomsS, roomM, roomsQ, roomW, roomX, room8n, roomR, roomN, roomL, roomT, roomF, roomO, roomE_field, roomE_craft
from multiprocessing.connection import Client
OP = 1901858568; DEV = I.DEV; A = I.A; c = Client(ARG[0], family='AF_PIPE'); m, DICE = int(ARG[1]), int(ARG[2]); g = torch.Generator(device=DEV).manual_seed(DICE * 1000 + m); torch.manual_seed(DICE * 1000 + m); st, store, felt = J.fresh(1, 1, opts=OP), torch.full((1,), .5), torch.zeros(1, 17); V = lambda x: x[None].float(); EYE = torch.eye(A); c.send(m)
with torch.no_grad():
    while True:
        got = c.recv()
        if got is None: break
        if got == 'state': b_ = io.BytesIO(); torch.save((st, store, felt, g.get_state(), torch.get_rng_state()), b_); c.send(b_.getvalue()); continue
        if got[0] == 'load': st, store, felt, a_, b_ = torch.load(io.BytesIO(got[1]), weights_only=False); g.set_state(a_); torch.set_rng_state(b_); continue
        brain, kinds = got; p = {k: torch.from_numpy(v)[None].float() for k, v in brain.items()}; line = []; fed = 0
        for k in kinds:
            w = I.WORLDS[k](1, g, False); w.floor = .2; w.harm = 1.; w.room = k; w.wide = 1; w.store = store.clone(); z8 = torch.zeros(1, 8)
            for t in range(64):
                w.sense(); snd = w.sound.float() if torch.is_tensor(w.sound) else z8; lamp = w.lamp.float() if torch.is_tensor(w.lamp) else z8[:, 0]; look = w.look.float()
                lg, v_, _, st = J.beat(p, V(look), V(w.store), V(lamp), V(snd), V(felt), st, OP); lp = lg.reshape(1, A).log_softmax(1); a = torch.multinomial(lp.exp(), 1, generator=g)[:, 0]; x = torch.cat([look.flatten(1), snd, w.store[:, None], lamp[:, None], felt], 1); al = w.alive.float(); r, e, ok, pr, _ = w.step(a); s = w.savour if hasattr(w, 'savour') else r; felt = J.felt_of(look, e, a, s, al)
                line.append(torch.cat([x[0], a.float(), r, s, lp[0, a], torch.tensor([float(ord(k))]), ok.float(), pr.float(), v_.reshape(1)])); fed += float(w.store) <= .2001
            store = w.store.clone()
        c.send((torch.stack(line).numpy(), fed))
