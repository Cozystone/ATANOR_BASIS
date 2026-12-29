"""(lead, 12-30 05:44) door_flock.py that also hands over the memory every copy had at the first look of every fourth visit (256 looks), for kept_life.py"""
"""(lead, 12-30 05:26: life's home_flock.py with one thing more, DOORS: a copy marked 1 goes out with an empty memory and finds the memory of its home again when it comes back; belly and last feeling go along.  Only to find out whether the memory carried through the door is what kills the call)"""
"""(04:22: rest is counted apart for a full belly (over .7: a meal would run over) and for one below half; know: the food is what it leans to most among the three things)
(seat life, 12-30 02:25: the lead's flock.py, with the home going on from visit to visit, every copy starting from the saved life of the child (CHILD=file), and a line a part in SAY about the home)
All copies of the child awake side by side in ONE process (12-30 02:15; walker2.py gave every copy a process of its own and filled the machine's memory).  Each copy lives its own uncut life, one look a second: its belly, quick memory and what it felt last go on from call to call.
python night/live/flock.py PIPE COPIES DICE THREADS"""
import os, sys, io; ARG = sys.argv[1:]; os.environ['CPU'] = '1'; os.environ['CUDA_VISIBLE_DEVICES'] = '-1'; sys.path[:0] = ['fast9', '.', 'gates', 'body', 'night/live']; sys.argv = ['x', '-']
import torch; torch.set_num_threads(int(ARG[3]))
import numpy as np, plain_5 as J, infant2 as I, roomsS, roomM, roomsQ, roomW, roomX, room8n, roomR, roomN, roomL, roomT, roomF, roomO, roomE_field, roomE_craft, dreamroom
for x in os.environ.get('ROOMFILES', '').split(','): x and __import__(x)
from multiprocessing.connection import Client
OP = 1901858568; DEV, A, K, D = I.DEV, I.A, I.K, I.D; c = Client(ARG[0], family='AF_PIPE'); M, DICE = int(ARG[1]), int(ARG[2]); g = torch.Generator(device=DEV).manual_seed(DICE); torch.manual_seed(DICE); st, store, felt = J.fresh(M, 1, opts=OP), torch.full((M,), .5), torch.zeros(M, 17); c.send('up')
Z = torch.load(os.environ['CHILD'], map_location='cpu', weights_only=False); st, store, felt = tuple(x.repeat(M, *[1] * (x.dim() - 1)) for x in Z['st']), Z['store'].float().repeat(M), Z['felt'].float().repeat(M, 1); known = set(); T_ = {k: torch.zeros(M) for k in ('looks', 'belly', 'food', 'harm', 'rest', 'asked', 'hit', 'full', 'restfull', 'low', 'restlow', 'know')}; gone, oldf, visit = torch.zeros(M, dtype=torch.bool), torch.zeros(M, dtype=torch.long), 0; EACH, SAY = int(os.environ.get('PART', 6144)) // 64, os.environ['SAY']
MILK = [x == '1' for x in os.environ.get('MILK', '0' * M)];      # a copy marked 1 is fed a little at every look (.02), as a parent feeds: its belly empties that much slower
APART = torch.tensor([x == '1' for x in os.environ['DOORS']]); OUTK = set(os.environ['OUTKINDS']); FR = J.fresh(M, 1, opts=OP); KEPT = tuple(x.clone() for x in st); away = torch.zeros(M, dtype=torch.bool); assert len(APART) == M and all(a_.shape == b_.shape for a_, b_ in zip(FR, st))
with torch.no_grad():
    while True:
        got = c.recv()
        if got is None: break
        if isinstance(got, str): b_ = io.BytesIO(); torch.save((st, store, felt, g.get_state(), torch.get_rng_state()), b_); c.send(b_.getvalue()); continue
        if got[0] == 'load': st, store, felt, a_, b_ = torch.load(io.BytesIO(got[1]), weights_only=False); g.set_state(a_); torch.set_rng_state(b_); continue
        brain, visits = got; p = {k: torch.from_numpy(v) for k, v in brain.items()}; line = []; fed = torch.zeros(M); held = []
        for iv_, ks in enumerate(visits):      # one visit: a letter for every copy
            if iv_ % 4 == 0: held.append([x.numpy().copy() for x in st])
            if bool(APART.any()):
                out = APART & torch.tensor([k in OUTK for k in ks]); go, back = out & ~away, away & ~out; st = tuple(x.clone() for x in st)
                for j_ in range(len(st)): KEPT[j_][go] = st[j_][go]; st[j_][out] = FR[j_][out]; st[j_][back] = KEPT[j_][back]
                away = out
            ws = []
            for k, m_ in sorted({(x, MILK[i]) for i, x in enumerate(ks)}):
                ix = torch.tensor([i for i, x in enumerate(ks) if x == k and MILK[i] == m_]); w = I.WORLDS[k](len(ix), g, False); w.drain = w.drain - .02 if m_ else w.drain; w.floor = .2; w.harm = 1.; w.room = k; w.wide = 1; w.store = store[ix].clone(); ws.append((ix, w))
                if hasattr(w, 'came'):
                    w.came(ix); nw = torch.tensor([j not in known for j in ix.tolist()]); known.update(ix.tolist())
                    if nw.any(): w.role[nw], w.o[nw], w.mean[nw], w.heard[nw] = Z['role'], Z['o'], Z['mean'], torch.tensor(Z['heard'])
            letter = torch.tensor([float(ord(x)) for x in ks])
            for t in range(64):
                look, snd, lamp, sto, al = torch.zeros(M, K, D), torch.zeros(M, 8), torch.zeros(M), torch.zeros(M), torch.zeros(M)
                for ix, w in ws:
                    w.sense(); look[ix] = w.look.float(); sto[ix] = w.store.float(); al[ix] = w.alive.float()
                    if torch.is_tensor(w.sound): snd[ix] = w.sound.float()
                    if torch.is_tensor(w.lamp): lamp[ix] = w.lamp.float()
                lg, v_, _, st = J.beat(p, look[:, None], sto[:, None], lamp[:, None], snd[:, None], felt[:, None], st, OP); lp = lg.reshape(M, A).log_softmax(1); a = torch.multinomial(lp.exp(), 1, generator=g)[:, 0]; x = torch.cat([look.flatten(1), snd, sto[:, None], lamp[:, None], felt], 1); r, s, ok, pr, e = torch.zeros(M), torch.zeros(M), torch.zeros(M), torch.zeros(M), torch.zeros(M, dtype=torch.long)
                for ix, w in ws:
                    hm = hasattr(w, 'came'); food, harm = (w.role.argmin(1), w.role.argmax(1)) if hm else (None, None); r_, e_, ok_, pr_, _ = w.step(a[ix])
                    if hm: met = w.met; T_['looks'][ix] += 1; T_['belly'][ix] += I.whole(w.store).float(); T_['food'][ix] += (met == food).float(); T_['harm'][ix] += (met == harm).float(); T_['rest'][ix] += (met < 0).float(); full, low = sto[ix] > .7, sto[ix] < .5; T_['full'][ix] += full.float(); T_['restfull'][ix] += (full & (met < 0)).float(); T_['low'][ix] += low.float(); T_['restlow'][ix] += (low & (met < 0)).float(); T_['know'][ix] += (w.o.gather(1, lp[ix][:, :3].argmax(1)[:, None])[:, 0] == food).float(); go, of = gone[ix], oldf[ix]; gu = go & (met >= 0) & (met != of); T_['asked'][ix] += gu.float(); T_['hit'][ix] += (gu & (met == food)).float(); gone[ix] = (go & ~gu & ~(met == food)) | w.turned; oldf[ix] = torch.where(w.turned, food, of)
                    r[ix] = r_.float(); e[ix] = e_; ok[ix] = ok_.float(); pr[ix] = pr_.float(); s[ix] = (w.savour if hasattr(w, 'savour') else r_).float(); fed[ix] += (w.store <= .2001).float()
                felt = J.felt_of(look, e, a, s, al); line.append(torch.cat([x, torch.stack([a.float(), r, s, lp.gather(1, a[:, None])[:, 0], letter, ok, pr, v_.reshape(M)], 1)], 1))
            for ix, w in ws: store[ix] = w.store.float()
            visit += 1
            if visit % EACH == 0:
                if 'home_room' in sys.modules: torch.save(dict(part=visit // EACH, st=st, store=store, felt=felt, homes={(type(w_).__name__, j): {x: getattr(w_, x)[r_w].clone() for x in w_.KEEP if hasattr(w_, x)} for j, (w_, r_w) in sys.modules['home_room'].Home.LAST.items()}), SAY + '_state.pt')
                q = {k: v / T_['looks'].clamp(min=1) for k, v in T_.items()}; torch.save(dict(part=visit // EACH, **{k: v.clone() for k, v in T_.items()}), f'{SAY}_{visit // EACH}.pt'); open(SAY + '.txt', 'a').write(f"part {visit // EACH} | belly {' '.join('%.3f' % x for x in q['belly'])} | on what feeds {' '.join('%.2f' % x for x in q['food'])} | on what harms {' '.join('%.3f' % x for x in q['harm'])} | rest {' '.join('%.2f' % x for x in q['rest'])} | when food has run out, first other thing is the food {' '.join('%.2f' % x for x in T_['hit'] / T_['asked'].clamp(min=1))} (of {int(T_['asked'].max())}) | rests when a meal would run over {' '.join('%.2f' % x for x in T_['restfull'] / T_['full'].clamp(min=1))} | rests when below half {' '.join('%.2f' % x for x in T_['restlow'] / T_['low'].clamp(min=1))} | share of looks below half {' '.join('%.3f' % x for x in T_['low'] / T_['looks'].clamp(min=1))} | made to point it points at the food {' '.join('%.2f' % x for x in q['know'])}\n"); [v.zero_() for v in T_.values()]
        c.send((torch.stack(line, 1).numpy(), fed.numpy(), held))
