"""home_flock4.py -> home_flock5.py (12-30 07:30, seat life): the walker of many copies, whose lives go by one_child.Being.look, the same function as the living child's.  What is counted beside them stays letter for letter.   python make_flock5.py"""
import os; D = os.path.dirname(os.path.abspath(__file__)) + '/'; s = open(D + 'home_flock4.py', encoding='utf-8').read()
def put(a, c, n=1):
    global s; assert s.count(a) == n, (s.count(a), a[:160]); s = s.replace(a, c)
def cut(a, b, c):
    global s; assert s.count(a) == 1 and s.count(b) >= 1, (s.count(a), s.count(b), a[:100], b[:100]); i = s.index(a); j = s.index(b, i); s = s[:i] + c + s[j:]
put('"""(06:05, home_flock4.py, seat life:', '"""(12-30 07:30, home_flock5.py, seat life, made from home_flock4.py by make_flock5.py: every look is one_child.Being.look, the function by which the child itself lives (home4.py).  EAR=recall (the default): her ear and mouth are the one sheet of mouth/ear_memory.py ; EAR=old: the mouth of mouth/speech_mouth.py, then this is home_flock4.py to the last number (same_flock.py) ; PLACES=1: with na_check/scene.py ; BOARD=folder, OP=..: thinks with a board of pairs)\n(06:05, home_flock4.py, seat life:')
put("sys.path[:0] = ['fast9', '.', 'gates', 'body', 'night/live']; sys.path += [S_ + 'life_home/rooms'];", "sys.path[:0] = [*([os.environ['BOARD']] if os.environ.get('BOARD') else []), 'fast9', '.', 'gates', 'body', 'night/live']; sys.path += [S_ + 'life_home/rooms', S_ + 'life_home'];")
put("ECHO, HOLD = ", "EAR = os.environ.get('EAR', 'recall'); q_ = U_.spec_from_file_location('ear_memory', S_ + 'mouth/ear_memory.py'); Em = U_.module_from_spec(q_); q_.loader.exec_module(Em); import one_child as OC\nECHO, HOLD = ")
put("OP = 1901858568; DEV,", "OP = int(os.environ.get('OP', 1901858568)); DEV,")
cut("VO, GAIN, OWN, VT = ", "{k: torch.zeros(M) for k in ('looks', 'said'", "p0_ = None; me = OC.Being(J, OP, p0_, B1, B2, DEV if CARD else 'cpu'); me.g, me.echo, me.st, me.felt = g, ECHO, st, felt; VO = me.ear = Em.Ear(M, me.dev) if EAR == 'recall' else OC.Old(me, Sp.Voice, float(os.environ.get('SIXRATE', .05)), LAID); VT = ")
put("; gv = torch.Generator(device=DEV).manual_seed(DICE + 5)      # a die of its own for the mouth: hand and rooms throw as before", "; me.gv = torch.Generator(device=DEV).manual_seed(DICE + 5)      # a die of its own for the mouth: hand and rooms throw as before\nif os.environ.get('PLACES') == '1': q_ = U_.spec_from_file_location('scene', S_ + 'na_check/scene.py'); Sc = U_.module_from_spec(q_); q_.loader.exec_module(Sc); me.places = Sc.Scene(me.st, {2: 'all'})")
put("if os.environ.get('SIX'): VO.th[:] =", "if os.environ.get('SIX') and EAR != 'recall': VO.v.th[:] =")
put("DEAF, BLANK, LOT = mark('DEAF'), mark('BLANK'), mark('LOT')", "me.deaf, me.blank, me.lots, me.bare = mark('DEAF'), mark('BLANK'), mark('LOT'), mark('BARE')")
put("three cuts inside her, each in the whole home: ⓓ hears nothing (the mouth still learns the names), ⓑ forgets everything at every look, ⓛ reaches for the three things by lot", "four cuts inside her, each in the whole home: ⓓ hears nothing (the mouth still learns the names), ⓑ forgets everything at every look, ⓛ reaches for the three things by lot, ⓠ finds the sheet of her ear empty at every look")
put("zip('ⓓⓑⓛ', ('DEAF', 'BLANK', 'LOT'))", "zip('ⓓⓑⓛⓠ', ('DEAF', 'BLANK', 'LOT', 'BARE'))")
put("| the six numbers {' ; '.join(' '.join('%.1f' % x for x in v_) for v_ in VO.th)}\"", "| {'how much she heeds a word ' + ' '.join('%.1f' % x for x in VO.heeds) if EAR == 'recall' else 'the six numbers ' + ' ; '.join(' '.join('%.1f' % x for x in v_) for v_ in VO.v.th)}\"")
put("six = VO.th.view(NB, len(LET), LIV, 6).mean(2).cpu()", "six = (VO.heeds.view(NB, len(LET), LIV, 1) if EAR == 'recall' else VO.v.th.view(NB, len(LET), LIV, 6)).mean(2).cpu()"); put("| eats | rests | the six numbers')", "| eats | rests | ' + ('how much she heeds a word' if EAR == 'recall' else 'the six numbers'))")
put("torch.save((st, store, felt, g.get_state(), torch.get_rng_state()), b_)", "torch.save((me.keep(), store, torch.get_rng_state()), b_)"); put("st, store, felt, a_, b_ = torch.load(io.BytesIO(got[1]), weights_only=False); g.set_state(a_); torch.set_rng_state(b_); continue", "d_, store, b_ = torch.load(io.BytesIO(got[1]), weights_only=False); me.back(d_); torch.set_rng_state(b_); continue")
put("line = []; fed = torch.zeros(M); held = []", "line = []; fed = torch.zeros(M); held = []; me.p = p")
put("held.append([x.numpy().copy() for x in st])", "held.append([x.numpy().copy() for x in me.st])")
# the look itself, and the counting beside it
cut("                look, snd, lamp, sto, al = torch.zeros(M, K, D),", "            for ix, w in ws: store[ix] = w.store.float()\n", "                L = me.look(ws); line.append(torch.cat([L.x, torch.stack([L.a.float(), L.r, L.sav, L.lpa, letter, L.ok, L.pr, L.v], 1), L.lp.exp()], 1))\n")
put("ROWS, t0_ = [], time.time()\n", """ROWS, t0_ = [], time.time()
def before(ix, w, L):      # she has spoken, her hand has not gone yet
    if hasattr(w, 'named'):
        sd, fd, b_ = L.say[ix], w.role.argmin(1), L.belly[ix]; un = w.under[w.i, fd] | (w.lift & (w.named == fd)); want = w.o.gather(1, L.own_lg[ix][:, :3].argmax(1)[:, None])[:, 0]; tl, hit_ = w.telling, L.a[ix] < K; at_ = w.o.gather(1, L.a[ix].clamp(max=K - 1)[:, None])[:, 0] == fd
        for q, x_ in dict(looks=torch.ones(len(ix)), said=sd, und=w.und, right=w.und * (w.named == want), lift=w.lift, near=w.near > 0, told=tl, there=tl * hit_ * at_, open=tl * ~un, openthere=tl * ~un * hit_ * at_, under=un, undersaid=un * sd, underfood=un * w.und * (w.named == fd), low=b_ < .4, saidlow=sd * (b_ < .4), full=b_ > .7, saidfull=sd * (b_ > .7)).items(): VT[q][ix] += x_.float()
    w.hm_ = hasattr(w, 'came') or hasattr(w, 'enter') and w.N == 0; w.fh_ = (w.role.argmin(1), w.role.argmax(1)) if w.hm_ else (None, None)
def after(ix, w, L):
    if w.hm_: (food, harm), sto, met, lp = w.fh_, L.belly, w.met, L.lp; T_['looks'][ix] += 1; T_['belly'][ix] += I.whole(w.store).float(); T_['food'][ix] += (met == food).float(); T_['harm'][ix] += (met == harm).float(); T_['rest'][ix] += (met < 0).float(); full, low = sto[ix] > .7, sto[ix] < .5; T_['full'][ix] += full.float(); T_['restfull'][ix] += (full & (met < 0)).float(); T_['low'][ix] += low.float(); T_['restlow'][ix] += (low & (met < 0)).float(); T_['know'][ix] += (w.o.gather(1, lp[ix][:, :3].argmax(1)[:, None])[:, 0] == food).float(); go, of = gone[ix], oldf[ix]; gu = go & (met >= 0) & (met != of); T_['asked'][ix] += gu.float(); T_['hit'][ix] += (gu & (met == food)).float(); gone[ix] = (go & ~gu & ~(met == food)) | w.turned; oldf[ix] = torch.where(w.turned, food, of)
    fed[ix] += (w.store <= .2001).float()
me.before, me.after = before, after
""")
put("torch.save(dict(part=visit // EACH, voice=VO.keep(), own=OWN, st=st, store=store, felt=felt, homes=", "torch.save(dict(part=visit // EACH, voice=VO.keep(), own=me.own, st=me.st, store=store, felt=me.felt, her=me.keep(), homes=")
compile(s, 'home_flock5.py', 'exec'); open(D + 'home_flock5.py', 'w', encoding='utf-8', newline='\n').write(s); print('home_flock5.py written', len(s))
