"""makes night/live/join_flock3.py from join_flock2.py (12-30 07:20, seat 기억): every look is one_child.Being.look, the function by which the child itself lives (seat of life), with speech's ear and mouth (mouth/ear_memory.py) where a home can hear.  With rooms that cannot hear it must be join_flock2.py to the last number (flock3_check.py)."""
S = 'WORK/'; D = S + 'nursery/night/live/'; t = open(D + 'join_flock2.py', encoding='utf-8').read()
def put(a, b):
    global t; assert t.count(a) == 1, (t.count(a), a[:90]); t = t.replace(a, b)
put('ASKMET=1: kept_board.met)"""', '''ASKMET=1: kept_board.met)
(12-30 07:20, seat 기억: join_flock3.py, made from join_flock2.py by memory_seat/make_flock3.py: every look is one_child.Being.look, the function by which the child itself lives ; in a home that can hear (life_home/rooms/home_load.py, LOAD=..) she has speech's one organ for ear and mouth (EAR=recall ; EAR=none: she is mute and hears with her brain alone) ; DEAFS=0,1,..: a copy with 1 hears nothing there, neither her brain nor her ear, all else as it is ; what the learner is told as the chance of an act is the chance her BRAIN gave it: what the ear added to the leaning of the hand is no link of hers)"""''')
put("for x in os.environ.get('ROOMFILES', '').split(','): x and __import__(x)\n", "sys.path += ['../life_home/rooms', '../life_home']\nfor x in os.environ.get('ROOMFILES', '').split(','): x and __import__(x)\nimport importlib.util as U_, one_child as OC\n")
put("c.send('up')\n", """me = OC.Being(J, OP, None, M, 1); me.g, me.gv, me.st, me.felt = g, torch.Generator(device=DEV).manual_seed(DICE + 5), st, felt; DEAFS = os.environ.get('DEAFS', ''); me.deaf = torch.tensor([x == '1' for x in DEAFS.split(',')]) if '1' in DEAFS else None; T_ = torch.zeros(9, M); SAY = os.environ.get('SAY_HOME', '')
if os.environ.get('EAR', 'recall') == 'recall': q_ = U_.spec_from_file_location('ear_memory', '../mouth/ear_memory.py'); Em = U_.module_from_spec(q_); q_.loader.exec_module(Em); me.ear = Em.Ear(M, me.dev)
if SC:
    class Pl:      # na's organ, in the socket for places
        def enter(s, st_, look_): z_ = SC.enter(st_, look_, ON); GO[0 if s.t == 0 else 1] += SC.go[:, 0] * ON[:, 0, -1]; GO[2] += (s.t == 0); return z_
        def keep(s, st_): SC.keep(st_)
        def state(s): return SC.state()
        def load(s, d_): SC.load(d_)
    me.places = Pl()
def before(ix, w, L): w.fh_ = w.role.argmin(1), w.role.argmax(1), w.store.clone()
def after(ix, w, L):
    if hasattr(w, 'came') and hasattr(w, 'met'): f_, h_, s_ = w.fh_ ; T_[:, ix] += torch.stack([torch.ones(len(ix)), I.whole(w.store).float(), (w.met == f_).float(), (w.met == h_).float(), (w.met < 0).float(), L.say[ix], w.lift_.float() if hasattr(w, 'lift_') else torch.zeros(len(ix)), (L.lamp[ix] > 0).float(), (L.lamp[ix] > 0).float() * (w.met == f_).float()])
me.before, me.after = lambda ix, w, L: before(ix, w, L) if hasattr(w, 'came') and hasattr(w, 'role') else None, after
c.send('up')
""")
put("if isinstance(got, str): b_ = io.BytesIO(); torch.save((st, store, felt, g.get_state(), torch.get_rng_state(), *((SC.state(),) if SC else ())), b_); c.send(b_.getvalue()); continue", "if isinstance(got, str): b_ = io.BytesIO(); torch.save((me.keep(), store, torch.get_rng_state()), b_); c.send(b_.getvalue()); continue")
put("if got[0] == 'load': st, store, felt, a_, b_, *sc_ = torch.load(io.BytesIO(got[1]), weights_only=False); sc_ and SC.load(sc_[0]); g.set_state(a_); torch.set_rng_state(b_); continue", "if got[0] == 'load': d_, store, b_ = torch.load(io.BytesIO(got[1]), weights_only=False); me.back(d_); torch.set_rng_state(b_); continue")
put("line = []; fed = torch.zeros(M); held = []", "line = []; fed = torch.zeros(M); held = []; me.p = p")
put("held.append([x.numpy().copy() for x in st])\n            ws = []", "held.append([x.numpy().copy() for x in me.st])\n            ws = []")
a = t.index("                look, snd, lamp, sto, al = torch.zeros(M, K, D)"); b = t.index("                if HAND and t >= 8:"); t = t[:a] + """                if KEEP and CUT and t == 0 and SC is None: held.append([x.numpy().copy() for x in me.st])
                if SC: me.places.t = t
                L = me.look(ws); ol = L.own_lg.log_softmax(1)
                for ix, w in ws: fed[ix] += (w.store <= .2001).float()
                line.append(torch.cat([L.x, torch.stack([L.a.float(), L.r, L.sav, ol.gather(1, L.a[:, None])[:, 0], letter, L.ok, L.pr, L.v], 1), *([(J.trusted(me.st) if hasattr(J, 'trusted') else me.st[5][..., J.GB:2 * J.GB]).reshape(M, -1)] if FOOD else []), *([ol.exp()] if CHANCES else [])], 1))
""" + t[b:]
put("J.belief(p, st[5][..., J.GB:J.GB + J.G1])", "J.belief(p, me.st[5][..., J.GB:J.GB + J.G1])")
put("        c.send((torch.stack(line, 1).numpy()", """        if SAY and T_[0].any() and float(T_[0].max()) >= int(os.environ.get('SAYEVERY', 2048)):
            n_ = T_[0].clamp(min=1); f_ = lambda x: ' '.join('%.2f' % float(v) for v in x); open(SAY, 'a', encoding='utf-8').write(f"at home, {int(T_[0].max())} looks: whole {f_(T_[1] / n_)} | on what feeds {f_(T_[2] / n_)} | on what harms {f_(T_[3] / n_)} | rests {f_(T_[4] / n_)} | says {f_(T_[5] / n_)} | told with the lamp, share of looks {f_(T_[7] / n_)} , there at that look {f_(T_[8] / T_[7].clamp(min=1))}" + (f" | heeds {f_(me.ear.heeds)}" if me.ear is not None else '') + '\\n'); T_.zero_()
        c.send((torch.stack(line, 1).numpy()""")
assert ' st = ' not in t[t.index("c.send('up')"):].replace('me.st = ', ''), 'the old way of thinking is still in there'
open(D + 'join_flock3.py', 'w', encoding='utf-8').write(t); compile(t, 'join_flock3', 'exec'); print('written', len(t))
