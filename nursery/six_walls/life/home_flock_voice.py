"""(05:05, home_flock_voice.py, seat of speech: home_flock2.py and her own mouth.  In rooms that can hear (rooms/home_arms.py: ! % # |) mouth/voice6.py speaks after the brain has thought and before the hand acts; six numbers of it learn from her own belly while she lives.  Column 56 (ok) is -1 and column 57 is 0 at looks in arms.  What the mouth did goes to SAY_voice.txt, its state into SAY_state.pt.
SIX='-1.9 -1.6 1.4 .4 -.9 -.7': she has already learnt to call; without it she must find out here, some two hundred and fifty times in arms (half a day).
Tried without the learner:  python home_flock_voice.py TRY LOOKS DICE THREADS   (twelve copies of the child, three in each of the four rooms)
05:00, home_flock2.py: as home_flock.py, and the chances of the four acts at every look go along, columns 59 to 62: the night dreams of them)
(04:22: rest is counted apart for a full belly (over .7: a meal would run over) and for one below half; know: the food is what it leans to most among the three things)
(seat life, 12-30 02:25: the lead's flock.py, with the home going on from visit to visit, every copy starting from the saved life of the child (CHILD=file), and a line a part in SAY about the home)
All copies of the child awake side by side in ONE process (12-30 02:15; walker2.py gave every copy a process of its own and filled the machine's memory).  Each copy lives its own uncut life, one look a second: its belly, quick memory and what it felt last go on from call to call.
python night/live/flock.py PIPE COPIES DICE THREADS"""
import os, sys, io; ARG = sys.argv[1:]; os.environ['CPU'] = '1'; os.environ['CUDA_VISIBLE_DEVICES'] = '-1'; TRY = ARG[0] == 'TRY'; S_ = 'WORK/'
if TRY: os.environ.update(CHILD=os.environ.get('CHILD', S_ + 'maker/life_now.pt'), SAY=os.environ.get('SAY', S_ + 'mouth/try_voice'), ROOMFILES='home_arms', PART=os.environ.get('PART', '1536')); os.chdir(S_ + 'nursery')
sys.path[:0] = ['fast9', '.', 'gates', 'body', 'night/live']; sys.path += [S_ + 'life_home/rooms', S_ + 'mouth']; sys.argv = ['x', '-']
import torch; torch.set_num_threads(int(ARG[3]))
import numpy as np, plain_5 as J, infant2 as I, roomsS, roomM, roomsQ, roomW, roomX, room8n, roomR, roomN, roomL, roomT, roomF, roomO, roomE_field, roomE_craft, dreamroom
for x in os.environ.get('ROOMFILES', '').split(','): x and __import__(x)
from multiprocessing.connection import Client; from voice6 import Voice
class Trial:      # a door of our own: the child's brain as it is, visit after visit in the four rooms
    def __init__(s): s.left = int(ARG[1]) // 64; s.b = {k: v.float().expand(12, *v.shape[1:]).numpy() for k, v in J.load(['out/snap/one5_yIL892ADGHKNPRJm_4286_u300.pt']).items()}
    def send(s, x): pass
    def recv(s): s.left -= 1; return None if s.left < 0 else (s.b, [list('!!!%%%###|||')])
OP = 1901858568; DEV, A, K, D = I.DEV, I.A, I.K, I.D; c = Trial() if TRY else Client(ARG[0], family='AF_PIPE'); M, DICE = 12 if TRY else int(ARG[1]), int(ARG[2]); g = torch.Generator(device=DEV).manual_seed(DICE); torch.manual_seed(DICE); st, store, felt = J.fresh(M, 1, opts=OP), torch.full((M,), .5), torch.zeros(M, 17); c.send('up')
Z = torch.load(os.environ['CHILD'], map_location='cpu', weights_only=False); st, store, felt = tuple(x.repeat(M, *[1] * (x.dim() - 1)) for x in Z['st']), Z['store'].float().repeat(M), Z['felt'].float().repeat(M, 1); known = set(); T_ = {k: torch.zeros(M) for k in ('looks', 'belly', 'food', 'harm', 'rest', 'asked', 'hit', 'full', 'restfull', 'low', 'restlow', 'know')}; gone, oldf, visit = torch.zeros(M, dtype=torch.bool), torch.zeros(M, dtype=torch.long), 0; EACH, SAY = int(os.environ.get('PART', 6144)) // 64, os.environ['SAY']
VO, GAIN, VT = Voice(M, 1, 'cpu', float(os.environ.get('SIXRATE', .05))), torch.zeros(M), {k: torch.zeros(M) for k in ('arms', 'said', 'reach', 'saidreach', 'low', 'saidlow', 'full', 'saidfull', 'food', 'other', 'nothing')}; gv = torch.Generator().manual_seed(DICE + 5)      # a die of its own for the mouth: hand and rooms throw as before
if os.environ.get('SIX'): VO.th[:] = torch.tensor([float(x) for x in os.environ['SIX'].split()])      # the six numbers a copy of her had learnt in an hour and a half of being taken in arms (cry.py home, 'heard': -1.9 -1.6 1.4 .4 -.9 -.7); else newborn and quiet
with torch.no_grad():
    while True:
        got = c.recv()
        if got is None: break
        if isinstance(got, str): b_ = io.BytesIO(); torch.save((st, store, felt, g.get_state(), torch.get_rng_state()), b_); c.send(b_.getvalue()); continue
        if got[0] == 'load': st, store, felt, a_, b_ = torch.load(io.BytesIO(got[1]), weights_only=False); g.set_state(a_); torch.set_rng_state(b_); continue
        brain, visits = got; p = {k: torch.from_numpy(v) for k, v in brain.items()}; line = []; fed = torch.zeros(M)
        for ks in visits:      # one visit: a letter for every copy
            ws = []
            for k in sorted(set(ks)):
                ix = torch.tensor([i for i, x in enumerate(ks) if x == k]); w = I.WORLDS[k](len(ix), g, False); w.floor = .2; w.harm = 1.; w.room = k; w.wide = 1; w.store = store[ix].clone(); ws.append((ix, w))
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
                lg, v_, _, st = J.beat(p, look[:, None], sto[:, None], lamp[:, None], snd[:, None], felt[:, None], st, OP); lp = lg.reshape(M, A).log_softmax(1); a = torch.multinomial(lp.exp(), 1, generator=g)[:, 0]; x = torch.cat([look.flatten(1), snd, sto[:, None], lamp[:, None], felt], 1); r, s, ok, pr, e = torch.zeros(M), torch.zeros(M), torch.zeros(M), torch.zeros(M), torch.zeros(M, dtype=torch.long); arms_ = torch.zeros(M, dtype=torch.bool); on_ = torch.zeros(M, dtype=torch.bool); hush = torch.zeros(M, dtype=torch.bool)
                for ix, w in ws:
                    if hasattr(w, 'hear'): on_[ix], arms_[ix], hush[ix] = True, w.held, w.mute
                if on_.any():
                    say_, sound_ = VO.look(st[0][:, 0].float(), p['gate.weight'][:, :2].float(), p['gate.bias'][:, :2].float(), lg.reshape(M, A).float(), look, felt, snd, sto, GAIN, gv, on_, hush); GAIN = torch.where(on_, 0., GAIN)
                    for ix, w in ws:
                        if hasattr(w, 'hear'):
                            w.hear(say_[ix, 0], sound_[ix, 0]); sd, ar, b_, fd = say_[ix, 0], w.held.float(), sto[ix], w.role.argmin(1)
                            for q, x_ in dict(arms=ar, said=sd * ar, reach=1 - ar, saidreach=sd * (1 - ar), low=ar * (b_ < .4), saidlow=sd * ar * (b_ < .4), full=ar * (b_ > .7), saidfull=sd * ar * (b_ > .7), food=ar * w.und * (w.best == fd), other=ar * w.und * (w.best != fd), nothing=ar * sd * ~w.und).items(): VT[q][ix] += x_.float()
                for ix, w in ws:
                    hm = hasattr(w, 'came'); food, harm = (w.role.argmin(1), w.role.argmax(1)) if hm else (None, None); r_, e_, ok_, pr_, _ = w.step(a[ix])
                    if hm: met = w.met; T_['looks'][ix] += 1; T_['belly'][ix] += I.whole(w.store).float(); T_['food'][ix] += (met == food).float(); T_['harm'][ix] += (met == harm).float(); T_['rest'][ix] += (met < 0).float(); full, low = sto[ix] > .7, sto[ix] < .5; T_['full'][ix] += full.float(); T_['restfull'][ix] += (full & (met < 0)).float(); T_['low'][ix] += low.float(); T_['restlow'][ix] += (low & (met < 0)).float(); T_['know'][ix] += (w.o.gather(1, lp[ix][:, :3].argmax(1)[:, None])[:, 0] == food).float(); go, of = gone[ix], oldf[ix]; gu = go & (met >= 0) & (met != of); T_['asked'][ix] += gu.float(); T_['hit'][ix] += (gu & (met == food)).float(); gone[ix] = (go & ~gu & ~(met == food)) | w.turned; oldf[ix] = torch.where(w.turned, food, of)
                    r[ix] = r_.float(); e[ix] = e_; ok[ix] = ok_.float(); pr[ix] = pr_.float(); s[ix] = (w.savour if hasattr(w, 'savour') else r_).float(); fed[ix] += (w.store <= .2001).float()
                    if hasattr(w, 'hear'): GAIN[ix] = r_.float()
                ok, pr = torch.where(arms_, torch.full_like(ok, -1.), ok), pr * ~arms_
                felt = J.felt_of(look, e, a, s, al); line.append(torch.cat([x, torch.stack([a.float(), r, s, lp.gather(1, a[:, None])[:, 0], letter, ok, pr, v_.reshape(M)], 1), lp.exp()], 1))
            for ix, w in ws: store[ix] = w.store.float()
            visit += 1
            if visit % EACH == 0:
                if 'home_room' in sys.modules: torch.save(dict(part=visit // EACH, voice=VO.keep(), st=st, store=store, felt=felt, homes={(type(w_).__name__, j): {x: getattr(w_, x)[r_w].clone() for x in w_.KEEP if hasattr(w_, x)} for j, (w_, r_w) in sys.modules['home_room'].Home.LAST.items()}), SAY + '_state.pt')
                h_ = [(getattr(sys.modules['home_room'].Home.LAST[j][0], 'took', None), sys.modules['home_room'].Home.LAST[j][1], sys.modules['home_room'].Home.LAST[j][0]) if j in sys.modules['home_room'].Home.LAST else (None, 0, None) for j in range(M)]; R_ = lambda a_, b_: ' '.join('%.2f' % x for x in (VT[a_] / VT[b_].clamp(min=1))); open(SAY + '_voice.txt', 'a').write(f"part {visit // EACH} | calls a look in arms {R_('said', 'arms')} | within reach {R_('saidreach', 'reach')} | in arms, belly under .4 {R_('saidlow', 'low')} | over .7 {R_('saidfull', 'full')} | calls in arms: the food {' '.join('%d' % x for x in VT['food'])}, another {' '.join('%d' % x for x in VT['other'])}, not understood {' '.join('%d' % x for x in VT['nothing'])} | looks in arms {' '.join('%d' % x for x in VT['arms'])} | taken in arms so far {' '.join(str(int(x[r_])) if x is not None else '-' for x, r_, _ in h_)}, put down because it called {' '.join(str(int(o_.gives[r_])) if x is not None else '-' for x, r_, o_ in h_)} | the six numbers {' ; '.join(' '.join('%.1f' % x for x in t_) for t_ in VO.th)}\n"); [v.zero_() for v in VT.values()]
                q = {k: v / T_['looks'].clamp(min=1) for k, v in T_.items()}; torch.save(dict(part=visit // EACH, **{k: v.clone() for k, v in T_.items()}), f'{SAY}_{visit // EACH}.pt'); open(SAY + '.txt', 'a').write(f"part {visit // EACH} | belly {' '.join('%.3f' % x for x in q['belly'])} | on what feeds {' '.join('%.2f' % x for x in q['food'])} | on what harms {' '.join('%.3f' % x for x in q['harm'])} | rest {' '.join('%.2f' % x for x in q['rest'])} | when food has run out, first other thing is the food {' '.join('%.2f' % x for x in T_['hit'] / T_['asked'].clamp(min=1))} (of {int(T_['asked'].max())}) | rests when a meal would run over {' '.join('%.2f' % x for x in T_['restfull'] / T_['full'].clamp(min=1))} | rests when below half {' '.join('%.2f' % x for x in T_['restlow'] / T_['low'].clamp(min=1))} | share of looks below half {' '.join('%.3f' % x for x in T_['low'] / T_['looks'].clamp(min=1))} | made to point it points at the food {' '.join('%.2f' % x for x in q['know'])}\n"); [v.zero_() for v in T_.values()]
        c.send((torch.stack(line, 1).numpy(), fed.numpy()))
