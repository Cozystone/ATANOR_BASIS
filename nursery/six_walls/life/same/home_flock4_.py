"""(06:05, home_flock4.py, seat life: as home_flock3.py, with her own mouth: speech's Voice as it stands in mouth/speech_mouth.py (names laid softly), many lives side by side.  In rooms that can hear (rooms/home_load.py, rooms/home_arms.py) it speaks after the mind has thought and before the hand acts.  Her own word comes to her own ear at the next look, without the lamp and only if nothing else sounds (ga's second rule; ECHO=0: not), and is not laid as a name.  The six numbers learn from her own belly as she lives; SIX='-1.9 -1.6 1.4 .4 -.9 -.7': as copies had learnt them.
Tried without a learner:  LETTERS=ㄷㄹㅊㅋㅌ LIVES=16 BIRTHS=home,4283 python home_flock4.py TRY LOOKS DICE THREADS     BIRTHS: home is the child with her memory, the others (4283 4284 4285 or a file) begin with a newborn one, for they do not know this home; CARD=1: on the card   BORN=0111: with a learner, which copies begin with a newborn memory (other births)   DEAF, BLANK, LOT: letters whose lives hear nothing / forget everything at every look / reach for the three things by lot)
(05:45, home_flock3.py: as home_flock2.py, and places that stay (rooms/home_places.py): whoever comes back finds the yard and the house next door as they were left; one ear for all of them)
(05:00, home_flock2.py: as home_flock.py, and the chances of the four acts at every look go along, columns 59 to 62: the night dreams of them)
(04:22: rest is counted apart for a full belly (over .7: a meal would run over) and for one below half; know: the food is what it leans to most among the three things)
(seat life, 12-30 02:25: the lead's flock.py, with the home going on from visit to visit, every copy starting from the saved life of the child (CHILD=file), and a line a part in SAY about the home)
All copies of the child awake side by side in ONE process (12-30 02:15; walker2.py gave every copy a process of its own and filled the machine's memory).  Each copy lives its own uncut life, one look a second: its belly, quick memory and what it felt last go on from call to call.
python night/live/flock.py PIPE COPIES DICE THREADS"""
import os, sys, io, time; ARG = sys.argv[1:]; TRY = ARG[0] == 'TRY'; CARD = TRY and os.environ.get('CARD') == '1'      # a trial may run on the card (CARD=1), the walkers of a learner never
if not CARD: os.environ['CPU'] = '1'; os.environ['CUDA_VISIBLE_DEVICES'] = '-1'
S_ = 'WORK/'
if TRY: LET, LIV, BIRTHS = os.environ.get('LETTERS', 'ㄷㄹㅊㅋㅌ'), int(os.environ.get('LIVES', 16)), os.environ.get('BIRTHS', 'home').split(','); NB = len(BIRTHS); os.environ.update(CHILD=os.environ.get('CHILD', S_ + 'maker/life_now.pt'), SAY=os.environ.get('SAY', ''), ROOMFILES=os.environ.get('ROOMFILES', 'home_room,home_load'), PART=os.environ.get('PART', '640')); os.chdir(S_ + 'nursery')
sys.path[:0] = ['fast9', '.', 'gates', 'body', 'night/live']; sys.path += [S_ + 'life_home/rooms']; sys.argv = ['x', '-']
import torch; torch.set_num_threads(int(ARG[3])); CARD and torch.cuda.set_per_process_memory_fraction(2.5 / (torch.cuda.get_device_properties(0).total_memory / 2 ** 30))
import numpy as np, plain_5 as J, infant2 as I, roomsS, roomM, roomsQ, roomW, roomX, room8n, roomR, roomN, roomL, roomT, roomF, roomO, roomE_field, roomE_craft, dreamroom
for x in os.environ.get('ROOMFILES', '').split(','): x and __import__(x)
if TRY and 'home_load' in sys.modules:      # three cuts inside her, each in the whole home: ⓓ hears nothing (the mouth still learns the names), ⓑ forgets everything at every look, ⓛ reaches for the three things by lot
    for k_, n_ in zip('ⓓⓑⓛ', ('DEAF', 'BLANK', 'LOT')): I.WORLDS[k_] = type('Same', (sys.modules['home_load'].KINDS.get(os.environ.get('CUTOF', ''), sys.modules['home_load'].Load),), {}); I.FLOOR[k_] = .5; os.environ.setdefault(n_, k_)
GRID = [x.strip() for x in os.environ.get('GRID', '').split(';') if x.strip()] if TRY else []      # GRID='BELLY=.05 HAZ=.1;..': homes with these numbers, each with its mute twin, all in this one trial
if GRID:
    HL = sys.modules['home_load']; LET = ''
    for i_, x_ in enumerate(GRID):
        kv_ = {q.split('=')[0]: type(getattr(HL.Load, q.split('=')[0]))(float(q.split('=')[1])) for q in x_.split()}
        for j_ in range(2): k_ = chr(0xE000 + 2 * i_ + j_); I.WORLDS[k_] = type('Grid', (HL.Load,), dict(kv_, SPEAKS=not j_)); I.FLOOR[k_] = .5; LET += k_
from multiprocessing.connection import Client; import importlib.util as U_; q_ = U_.spec_from_file_location('speech_mouth', S_ + 'mouth/speech_mouth.py'); Sp = U_.module_from_spec(q_); q_.loader.exec_module(Sp); CARD and (I.WORLDS['^'](1, torch.Generator(device=I.DEV).manual_seed(0), True), torch.set_default_device('cuda')); LAID = os.environ.get('LAID', '1') == '1'      # LAID=0: a word that comes with the lamp (somebody tells her where to go) is not laid as the name of what she has just touched (mend 1 of design_mesh.json)
ECHO, HOLD = os.environ.get('ECHO', '1') == '1', os.environ.get('HOLD') == '1'      # HOLD=1: a learner that wants the memories too (home_life10.py)
class Trial:      # a door of our own: one brain, nothing learnt but the mouth's six numbers
    def __init__(s):      # a birth: home, 4283.., a file, or  load1/d8.pt#3 : the fourth copy of a run of mine, with the memory of the child
        s.left = int(ARG[1]) // 64; one = lambda b_: {k: v.float().cpu() for k, v in J.load([b_ if b_.endswith('.pt') else f"out/snap/one5_yIL892ADGHKNPRJm_{'4286' if b_ in ('home', 'base') else b_}_u300.pt"]).items()}; all_ = []; base_ = one('base')
        for b_ in BIRTHS:
            if '#' in b_: q = torch.load(S_ + 'life_home/' + b_.split('#')[0], map_location='cpu', weights_only=False)[int(b_.split('#')[1])]; all_.append({k: (q[k].float()[None] if k in q else v) for k, v in base_.items()})
            else: all_.append(one(b_))
        s.b = {k: torch.cat([x[k] for x in all_]).numpy() for k in base_}
    def send(s, x): pass
    def recv(s): s.left -= 1; return None if s.left < 0 else (s.b, [[k for _ in BIRTHS for k in LET for _ in range(LIV)]])
OP = 1901858568; DEV, A, K, D = I.DEV, I.A, I.K, I.D; c = Trial() if TRY else Client(ARG[0], family='AF_PIPE'); M, DICE = NB * len(LET) * LIV if TRY else int(ARG[1]), int(ARG[2]); g = torch.Generator(device=DEV).manual_seed(DICE); torch.manual_seed(DICE); B1, B2 = (NB, M // NB) if TRY else (M, 1); V1 = lambda x: x.reshape(B1, B2, *x.shape[1:]); st, store, felt = J.fresh(B1, B2, opts=OP), torch.full((M,), .5), torch.zeros(M, 17); c.send('up')      # a trial: one brain and many lives, else as many brains as lives
Z = torch.load(os.environ['CHILD'], map_location=DEV if CARD else 'cpu', weights_only=False); HP = sys.modules.get('home_places'); HP and setattr(HP.Spot, 'FIRST', Z); st, store, felt = tuple(x.repeat(B1, B2, *[1] * (x.dim() - 2)) for x in Z['st']), Z['store'].float().repeat(M), Z['felt'].float().repeat(M, 1); known = set(); T_ = {k: torch.zeros(M) for k in ('looks', 'belly', 'food', 'harm', 'rest', 'asked', 'hit', 'full', 'restfull', 'low', 'restlow', 'know')}; born_ = tuple(x.clone() for x in J.fresh(B1, B2, opts=OP)); new_ = torch.tensor([b_ != 'home' and '#' not in b_ for b_ in BIRTHS]).repeat_interleave(B2) if TRY else torch.tensor([x == '1' for x in os.environ['BORN']]) if os.environ.get('BORN') else torch.zeros(M, dtype=torch.bool); assert len(new_) == M; st, felt = tuple(torch.where(new_.view(B1, B2, *[1] * (x.dim() - 2)), b_, x) for x, b_ in zip(st, born_)), felt * ~new_[:, None]; gone, oldf, visit = torch.zeros(M, dtype=torch.bool), torch.zeros(M, dtype=torch.long), 0; EACH, SAY = int(os.environ.get('PART', 6144)) // 64, os.environ['SAY']
Sp.Voice.GAM, Sp.Voice.LAM = float(os.environ.get('SIXGAM', Sp.Voice.GAM)), float(os.environ.get('SIXLAM', Sp.Voice.LAM))      # how far back a word is credited with what the belly gains: .9 x .8 a look as speech made it
VO, GAIN, OWN, VT = Sp.Voice(M, 1, DEV if CARD else 'cpu', float(os.environ.get('SIXRATE', .05))), torch.zeros(M), torch.zeros(M, 8), {k: torch.zeros(M) for k in ('looks', 'said', 'und', 'right', 'lift', 'near', 'told', 'there', 'open', 'openthere', 'under', 'undersaid', 'underfood', 'low', 'saidlow', 'full', 'saidfull')}; gv = torch.Generator(device=DEV).manual_seed(DICE + 5)      # a die of its own for the mouth: hand and rooms throw as before
if os.environ.get('SIX'): VO.th[:] = torch.tensor([float(x) for x in os.environ['SIX'].split()])
mark = lambda name: torch.tensor([x in os.environ.get(name, '') for x in (LET if TRY else '') for _ in range(LIV)]).repeat(NB) if TRY and any(x in LET for x in os.environ.get(name, '')) else None; DEAF, BLANK, LOT = mark('DEAF'), mark('BLANK'), mark('LOT')
def voice_line():      # what the mouth did in this part, a number a copy
    R_ = lambda a_, b_: ' '.join('%.2f' % x for x in (VT[a_] / VT[b_].clamp(min=1))); t_ = f"words a look {R_('said', 'looks')} | understood {R_('und', 'said')} | names what it wants {R_('right', 'said')} | food under the glass, share of looks {R_('under', 'looks')} | then says something {R_('undersaid', 'under')} , of these names the food {R_('underfood', 'undersaid')} | glasses lifted {' '.join('%d' % x for x in VT['lift'])} | somebody there {R_('near', 'looks')} | told {' '.join('%d' % x for x in VT['told'])}, goes there at once {R_('openthere', 'open')} (glass or not {R_('there', 'told')}) | words at a belly under .4 {R_('saidlow', 'low')}, over .7 {R_('saidfull', 'full')} | the six numbers {' ; '.join(' '.join('%.1f' % x for x in v_) for v_ in VO.th)}"; [v.zero_() for v in VT.values()]; return t_
ROWS, t0_, DUMP = [], time.time(), []
def tell_(): c_ = lambda x: x.view(NB, len(LET), LIV).clone().cpu(); ROWS.append(({k: c_(v).sum(2) for k, v in VT.items()}, {k: c_(v).sum(2) for k, v in T_.items()}, c_(T_['belly'] / T_['looks']))); [v.zero_() for v in VT.values()]
def told_all():
    f_ = lambda x: '%.2f' % float(x); r_ = lambda a_, b_: f_(a_ / b_) if float(b_) > 10 else '-'; V_, L_, _ = ROWS[-1]; nm = lambda i: (GRID[i // 2] + (' mute' if i % 2 else '')) if GRID else LET[i]; six = VO.th.view(NB, len(LET), LIV, 6).mean(2).cpu()
    print(time.strftime('%T'), '| lives a letter', LIV, '| looks a part', EACH * 64, '| dice', DICE, '|', os.environ.get('LOAD', ''), '| echo', int(ECHO), '| told words laid', int(LAID), f'| {time.time() - t0_:.0f} s'); print('   letter | wholeness, part by part | the last part: words a look | understood | names what it wants | food under the glass | then says something, and it is the food | somebody there | told: there at once | eats | rests | the six numbers')
    for b in range(NB):
        q = torch.stack([R_[2][b] for R_ in ROWS[len(ROWS) // 3:]]).mean(0); print(' ', BIRTHS[b], 'with her memory' if BIRTHS[b] == 'home' or '#' in BIRTHS[b] else 'newborn memory', '| from a third on: ' + ' | '.join(f"{nm(i)} {f_(q[i].mean())} (+-{f_(q[i].std() / LIV ** .5)})" for i in range(len(LET))))
        for i in range(len(LET)): v = lambda q: V_[q][b, i]; print(f"   {nm(i)} | {' '.join(f_(R_[1]['belly'][b, i] / R_[1]['looks'][b, i]) for R_ in ROWS)} | {r_(v('said'), v('looks'))} | {r_(v('und'), v('said'))} | {r_(v('right'), v('said'))} | {r_(v('under'), v('looks'))} | {r_(v('undersaid'), v('under'))} {r_(v('underfood'), v('undersaid'))} | {r_(v('near'), v('looks'))} | {r_(v('openthere'), v('open'))} | {r_(L_['food'][b, i], L_['looks'][b, i])} | {r_(L_['rest'][b, i], L_['looks'][b, i])} | {' '.join('%.1f' % float(x) for x in six[b, i])}", flush=True)
with torch.no_grad():
    while True:
        got = c.recv()
        if got is None: break
        if isinstance(got, str): b_ = io.BytesIO(); torch.save((st, store, felt, g.get_state(), torch.get_rng_state()), b_); c.send(b_.getvalue()); continue
        if got[0] == 'load': st, store, felt, a_, b_ = torch.load(io.BytesIO(got[1]), weights_only=False); g.set_state(a_); torch.set_rng_state(b_); continue
        brain, visits = got; p = {k: torch.from_numpy(v).to(DEV) for k, v in brain.items()}; line = []; fed = torch.zeros(M); held = []
        for iv_, ks in enumerate(visits):      # one visit: a letter for every copy
            if iv_ % 4 == 0 and not TRY: held.append([x.numpy().copy() for x in st])      # the memory every copy had at the first look of every fourth visit: the lead's @kept begins its lessons from it
            ws = []
            for k in sorted(set(ks)):
                ix = torch.tensor([i for i, x in enumerate(ks) if x == k]); w = I.WORLDS[k](len(ix), g, False); w.floor = .2; w.harm = 1.; w.room = k; w.wide = 1; w.store = store[ix].clone(); ws.append((ix, w))
                if hasattr(w, 'enter'): w.enter(ix)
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
                lamp0 = lamp.clone(); echo = OWN * (snd.abs().sum(1) == 0).float()[:, None]; heard = snd + echo; quiet_ = torch.zeros(M, dtype=torch.bool) if DEAF is None else DEAF; heard, lamp = heard * ~quiet_[:, None], lamp * ~quiet_
                if BLANK is not None: st = tuple(torch.where(BLANK.view(B1, B2, *[1] * (x.dim() - 2)), b_, x) for x, b_ in zip(st, born_))
                lg, v_, _, st = J.beat(p, V1(look), V1(sto), V1(lamp), V1(heard), V1(felt), st, OP); lp = lg.reshape(M, A).log_softmax(1); a = torch.multinomial(lp.exp(), 1, generator=g)[:, 0]; x = torch.cat([look.flatten(1), heard, sto[:, None], lamp[:, None], felt], 1); r, s, ok, pr, e = torch.zeros(M), torch.zeros(M), torch.zeros(M), torch.zeros(M), torch.zeros(M, dtype=torch.long)
                if LOT is not None: a = torch.where(LOT & (a < K), torch.randint(0, K, (M,), generator=gv), a)
                on_, arms_, hush = (torch.zeros(M, dtype=torch.bool) for _ in range(3)); OWN = torch.zeros(M, 8)
                for ix, w in ws:
                    if hasattr(w, 'hear'): on_[ix], arms_[ix], hush[ix] = True, w.held, w.mute
                if on_.any():
                    say_, sound_ = VO.look(st[0].reshape(M, -1).float(), p['gate.weight'][:, :2].float().repeat_interleave(B2, 0), p['gate.bias'][:, :2].float().repeat_interleave(B2, 0), lg.reshape(M, A).float(), look, felt, snd if LAID else snd * (lamp0 == 0).float()[:, None], sto, GAIN, gv, on_, hush); GAIN = torch.where(on_, 0., GAIN); OWN = sound_[:, 0].float() * say_[:, :1] * float(ECHO)
                    for ix, w in ws:
                        if hasattr(w, 'hear'):
                            w.hear(say_[ix, 0], sound_[ix, 0])
                            if hasattr(w, 'named'):
                                sd, fd, b_ = say_[ix, 0], w.role.argmin(1), sto[ix]; un = w.under[w.i, fd] | (w.lift & (w.named == fd)); want = w.o.gather(1, lg.reshape(M, A)[ix][:, :3].argmax(1)[:, None])[:, 0]; tl, hit_ = w.telling, a[ix] < K; at_ = w.o.gather(1, a[ix].clamp(max=K - 1)[:, None])[:, 0] == fd
                                for q, x_ in dict(looks=torch.ones(len(ix)), said=sd, und=w.und, right=w.und * (w.named == want), lift=w.lift, near=w.near > 0, told=tl, there=tl * hit_ * at_, open=tl * ~un, openthere=tl * ~un * hit_ * at_, under=un, undersaid=un * sd, underfood=un * w.und * (w.named == fd), low=b_ < .4, saidlow=sd * (b_ < .4), full=b_ > .7, saidfull=sd * (b_ > .7)).items(): VT[q][ix] += x_.float()
                for ix, w in ws:
                    hm = hasattr(w, 'came') or hasattr(w, 'enter') and w.N == 0; food, harm = (w.role.argmin(1), w.role.argmax(1)) if hm else (None, None); r_, e_, ok_, pr_, _ = w.step(a[ix])
                    if hm: met = w.met; T_['looks'][ix] += 1; T_['belly'][ix] += I.whole(w.store).float(); T_['food'][ix] += (met == food).float(); T_['harm'][ix] += (met == harm).float(); T_['rest'][ix] += (met < 0).float(); full, low = sto[ix] > .7, sto[ix] < .5; T_['full'][ix] += full.float(); T_['restfull'][ix] += (full & (met < 0)).float(); T_['low'][ix] += low.float(); T_['restlow'][ix] += (low & (met < 0)).float(); T_['know'][ix] += (w.o.gather(1, lp[ix][:, :3].argmax(1)[:, None])[:, 0] == food).float(); go, of = gone[ix], oldf[ix]; gu = go & (met >= 0) & (met != of); T_['asked'][ix] += gu.float(); T_['hit'][ix] += (gu & (met == food)).float(); gone[ix] = (go & ~gu & ~(met == food)) | w.turned; oldf[ix] = torch.where(w.turned, food, of)
                    r[ix] = r_.float(); e[ix] = e_; ok[ix] = ok_.float(); pr[ix] = pr_.float(); s[ix] = (w.savour if hasattr(w, 'savour') else r_).float(); fed[ix] += (w.store <= .2001).float()
                    if hasattr(w, 'hear'): GAIN[ix] = r_.float()
                if arms_.any(): ok, pr = torch.where(arms_, torch.full_like(ok, -1.), ok), pr * ~arms_
                felt = J.felt_of(look, e, a, s, al); line.append(torch.cat([x, torch.stack([a.float(), r, s, lp.gather(1, a[:, None])[:, 0], letter, ok, pr, v_.reshape(M)], 1), lp.exp()], 1))
            for ix, w in ws: store[ix] = w.store.float()
            visit += 1
            if visit % EACH == 0:
                if VT['looks'].any() and not TRY: open(SAY + '_voice.txt', 'a', encoding='utf-8').write(f'part {visit // EACH} | ' + voice_line() + '\n')
                if TRY: tell_()
                elif 'home_room' in sys.modules: torch.save(dict(part=visit // EACH, voice=VO.keep(), own=OWN, st=st, store=store, felt=felt, homes={(type(w_).__name__, j): {x: getattr(w_, x)[r_w].clone() for x in w_.KEEP if hasattr(w_, x)} for j, (w_, r_w) in sys.modules['home_room'].Home.LAST.items()} | ({(k_.__name__, j): {x: getattr(w_, x)[r_w].clone() for x in w_.KEEP + ('mean9', 'heard9') if hasattr(w_, x)} for k_ in (HP.Hut, HP.Yard, HP.Next) for j, (w_, r_w) in k_.HERE.items()} if HP else {})), SAY + '_state.pt')
                if TRY: [v.zero_() for v in T_.values()]; continue
                q = {k: v / T_['looks'].clamp(min=1) for k, v in T_.items()}; torch.save(dict(part=visit // EACH, **{k: v.clone() for k, v in T_.items()}), f'{SAY}_{visit // EACH}.pt'); open(SAY + '.txt', 'a').write(f"part {visit // EACH} | belly {' '.join('%.3f' % x for x in q['belly'])} | on what feeds {' '.join('%.2f' % x for x in q['food'])} | on what harms {' '.join('%.3f' % x for x in q['harm'])} | rest {' '.join('%.2f' % x for x in q['rest'])} | when food has run out, first other thing is the food {' '.join('%.2f' % x for x in T_['hit'] / T_['asked'].clamp(min=1))} (of {int(T_['asked'].max())}) | rests when a meal would run over {' '.join('%.2f' % x for x in T_['restfull'] / T_['full'].clamp(min=1))} | rests when below half {' '.join('%.2f' % x for x in T_['restlow'] / T_['low'].clamp(min=1))} | share of looks below half {' '.join('%.3f' % x for x in T_['low'] / T_['looks'].clamp(min=1))} | made to point it points at the food {' '.join('%.2f' % x for x in q['know'])}\n"); [v.zero_() for v in T_.values()]
        DUMP.append(torch.stack(line, 1))
        TRY or c.send((torch.stack(line, 1).numpy(), fed.numpy(), held) if HOLD else (torch.stack(line, 1).numpy(), fed.numpy()))
if TRY: told_all()

torch.save(torch.cat(DUMP, 1), 'WORK/life_home/same/home_flock4.rows.pt')
