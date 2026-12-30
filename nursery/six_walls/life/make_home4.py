"""home3.py -> home4.py (12-30, seat life): the same gatekeeper home, whose child lives by one_child.Being.look.  Everything that is not the look itself stays letter for letter.   python make_home4.py"""
import os; D = os.path.dirname(os.path.abspath(__file__)) + '/'; s = open(D + 'home3.py', encoding='utf-8').read()
def put(a, c, n=1):
    global s; assert s.count(a) == n, (s.count(a), a[:160]); s = s.replace(a, c)
def cut(a, b, c):      # from the beginning of a to the beginning of b
    global s; assert s.count(a) == 1 and s.count(b) >= 1, (s.count(a), s.count(b), a[:100], b[:100]); i = s.index(a); j = s.index(b, i); s = s[:i] + c + s[j:]
put('"""Home whose child learns while it lives, and goes out (12-30 04:00, seat life; made from the lead\'s parent/home2.py and fast9/learner.py, which stay as they are.', '"""home4.py (12-30 07:10, seat life; made from home3.py by make_home4.py): home3.py whose child lives by ONE function, one_child.Being.look, the same that every measured copy lives by (the evening\'s exam too).\n  Sockets, all empty: home3.py to the last number (same_look.py).   EAR=recall: mouth/ear_memory.py | RULE=rule_none: links stand still, else a rule of rules/ (day and night) | BOARD=folder: its plain_5 thinks with a board of pairs, with its OP | PLACES=1: na_check/scene.py\n  LOADED=1: the home of rooms/home_load.py, where some things have to be asked for (KIND: its letter ; LOAD: its numbers).   RAW=1 LAMP=hers: her ear is told no word numbers, and nothing about the lamp.   SAME=1: she wakes with the very dice she fell asleep with\nHome whose child learns while it lives, and goes out (12-30 04:00, seat life; made from the lead\'s parent/home2.py and fast9/learner.py, which stay as they are.')
put("python home3.py BRAIN LIFE PORT", "python home4.py BRAIN LIFE PORT")
put("import sys, os, json, time, glob, threading, traceback;", "import sys, os, json, time, glob, copy, threading, traceback;")
put("sys.path[:0] = ['fast9', '.', 'body', 'gates', 'night/live']; sys.path.append(HERE + '/rules'); sys.argv = ['x', '-']", "EAR, BOARD, PLACES, LOADED = ENV('EAR', 'off'), ENV('BOARD', ''), ENV('PLACES', 0), ENV('LOADED', 0); sys.path[:0] = [*([BOARD] if BOARD else []), 'fast9', '.', 'body', 'gates', 'night/live']; sys.path += [HERE + '/rules', HERE + '/rooms', HERE]; sys.argv = ['x', '-']")
put("import numpy as np, torch, plain_5 as J, infant2 as I, room8n as R8, eye8, talk, anyroom as Y, home_room as HR\n", "import numpy as np, torch, plain_5 as J, infant2 as I, room8n as R8, eye8, talk, anyroom as Y, home_room as HR, one_child as OC, importlib.util as U_\n")
put("DEV, OP, CHILD, E = I.DEV, 1901858568, 'yIL892ADGHKNPRJm', Y.E", "DEV, OP, CHILD, E = I.DEV, ENV('OP', 1901858568), 'yIL892ADGHKNPRJm', Y.E")
put("Rule = __import__(RULE).Learner;", """def by_path(name, f): q = U_.spec_from_file_location(name, f); m = U_.module_from_spec(q); q.loader.exec_module(m); return m
S_ = os.path.dirname(HERE) + '/'; Em = by_path('ear_memory', S_ + 'mouth/ear_memory.py') if EAR == 'recall' else None; Sc = by_path('scene', S_ + 'na_check/scene.py') if PLACES else None
RAW, LAMP = ENV('RAW', 0) == 1, ENV('LAMP', 'ours')      # RAW=1: the home no longer tells her ear which word it is ; LAMP=hers: nothing about the lamp is given (mouth/ear_memory.py)
if LOADED: import home_load; Hearth = home_load.KINDS[os.environ.get('KIND', 'ㅏ')]; Hearth.RAW = RAW
else: Hearth = OC.hearth(HR, Em is not None, RAW)
class Exam(HR.Home):      # where the evening's visitor comes: the home as it is ; with her new ear, a home that can hear her (else her ear would be shut there)
    def ear(s, said, which): y = super().ear(said, which); return 7 * (HR.Home.V[said.clamp(min=0), which] - HR.Home.M0) * (said >= 0).float()[:, None] if RAW else y
if Em: Exam.RAW, Exam.mute, Exam.held, Exam.hear = RAW, False, property(lambda s: torch.zeros(s.n, dtype=torch.bool, device=DEV)), lambda s, said, sound: None
def being(p, n, life=None, seed=0):      # n lives with these links, as she is at this moment (life), all her sockets with them
    b = OC.Being(J, OP, p, 1, n, DEV, seed)
    if Em: b.ear = Em.Ear(n, DEV, raw=RAW, lamp=LAMP)
    if Sc: b.places = Sc.Scene(b.st, {2: 'all'})
    if life:
        f = lambda x: x.to(DEV).repeat(n, *[1] * (x.dim() - 1)); b.st, b.felt = tuple(x.to(DEV).repeat(1, n, *[1] * (x.dim() - 2)) for x in life['st']), f(life['felt']); h = life.get('her') or {}
        if 'own' in h: b.own, b.gain = f(h['own']), f(h['gain'])
        if b.ear is not None and h.get('ear'): b.ear.back({k: f(v) for k, v in h['ear'].items()})
        if b.places is not None and h.get('places'): b.places.load({k: v.to(DEV).repeat(1, n, *[1] * (v.dim() - 2)) if k in ('just', 'go', 'known') else f(v) for k, v in h['places'].items()})
    return b
Rule = __import__(RULE).Learner;""")
# somebody comes: the exam of the evening, by the same look
cut("    M = 1; p = E.named(th); N = M * n; ev = lambda x:", "class Gate:\n", """    p = E.named(th); N, out, ix = n, [], torch.arange(n, device=DEV)
    for belly in (0, .3, -1):
        w = Exam(N, torch.Generator(device=DEV).manual_seed(7), True); w.floor, w.harm, w.NAP = .2, 1., 0; w.role, w.o, w.store = (life[x].repeat(N, *[1] * (life[x].dim() - 1)) for x in ('role', 'o', 'store')); w.mean = life['mean'][None].repeat(N, 1, 1); w.heard = torch.tensor(life['heard'], device=DEV)[None].repeat(N, 1); b = being(p, n, life); g = torch.Generator(device=DEV).manual_seed(77); R, W = [], []
        for t in range(100 + 10 * calls):
            ask = t >= 100 and t % 10 == 0
            if ask and belly >= 0: new = (w.role.argmin(1) + 1 + torch.randint(0, 2, (N,), generator=g, device=DEV)) % 3; w.do('feed', new); w.do('call', new)
            if ask and belly: w.store = torch.full_like(w.store, .3)
            L = b.look([(ix, w)], polite=True); ask and belly == 0 and W.append((w.o.gather(1, L.lg[:, :3].argmax(1)[:, None])[:, 0] == new).float())
            if ask: R.append((w.met == new if belly >= 0 else w.met < 0).float())
        out.append(torch.stack(R)[1:].mean().cpu())
        if belly == 0: names, first = torch.stack(W)[1:].mean().cpu(), R[0].mean().cpu()
    return torch.stack(out + [names, first])[None]      # brain x (as it is, hungry, lies still when hungry, the name is right ; the FIRST call: it is the first that a person meets)
""")
put("called=[round(float(q), 2) for q in c[1]], came_with=[round(float(q), 2) for q in c[0]]", "called=[round(float(q), 2) for q in c[1]], came_with=[round(float(q), 2) for q in c[0]], first_call=round(float(c[1, 4]), 2)")
# the life
put("g = torch.Generator(device=DEV).manual_seed(SEED); home = R8.W8(1, g, True); home.base = eye8.look(torch.tensor([[[1., .1, .1], [.1, .2, 1.], [1., .9, .1]]], device=DEV)); home.slip[:] = 0; home.haz[:] = HAZ; home.know[:] = 1; home.stay[:] = True; home.o[:] = torch.arange(3, device=DEV); home.drain[:] = .05; home.floor = .2; home.harm = 1.", "me = being(brain.p, 1, None, SEED); me.day, g = brain, me.g; w8 = R8.W8(1, g, True); home = Hearth(1, torch.Generator(device=DEV).manual_seed(SEED + 1), True); home.g, home.role, home.store = g, w8.role, w8.store; home.o[:] = torch.arange(3, device=DEV); home.floor = .2; home.harm = 1.; home.mean[:], home.heard[:] = 0, 0; ONE = torch.zeros(1, dtype=torch.long, device=DEV)      # w8: the room home3.py made, only for the dice it threw\n    if not LOADED: home.haz[:] = HAZ")
cut("    st = J.fresh(1, 1, opts=OP); felt = torch.zeros(1, 17, device=DEV); V = talk.voices()[1];", "    polite, alone, since, owes, place,", "    met, looks, habit, gate = None, 0, True, Gate(brain)\n")
put("st, felt, mean, heard, looks = z['st'], z['felt'], z['mean'], z['heard'], z['looks']; home.role, home.o, home.store = z['role'], z['o'], z['store']; owes, bag, told, moves, met = z.get('owes', 0.), z.get('bag', []), z.get('told', [0, 0, 0]), z.get('moves', 0), z.get('met')", """me.st, me.felt, looks = z['st'], z['felt'], z['looks']; home.mean[0], home.heard[0] = z['mean'], torch.tensor(z['heard'], device=DEV); home.role, home.o, home.store = z['role'], z['o'], z['store']; owes, bag, told, moves = z.get('owes', 0.), z.get('bag', []), z.get('told', [0, 0, 0]), z.get('moves', 0); her = z.get('her') or {}
        for k_, x_ in (z.get('house') or {}).items(): hasattr(home, k_) and setattr(home, k_, x_.to(DEV))
        home.met[:] = -1 if z.get('met') is None else z['met']; habit = bool(home.habit[0]); her and me.back({**me.keep(), **{k: v for k, v in her.items() if v is not None}, 'st': z['st'], 'felt': z['felt']}, dice=ENV('SAME', 0) == 1)""")
put("        t0 = time.time(); said = by = full = None; call = False      # full: the word just heard as 128 numbers, for her mouth (speech seat, 05:20)\n", "        t0 = time.time(); said = by = None; call = False\n")
put("home.role[0] = torch.tensor([0 if j == k else 1 + (j - k) % 3 // 2 for j in range(3)], device=DEV); moved = None;", "home.do('feed', k); moved = None;")
put("elif q['act'] == 'swap': home.o = home.o.roll(1, 1); note", "elif q['act'] == 'swap': home.do('swap'); note")
put("habit = bool(q.get('on')); note('habit'", "habit = bool(q.get('on')); home.do('habit', int(habit)); note('habit'")
put("polite = POLITE; told[0] += call\n", "polite = POLITE; told[0] += call; home.do(q['act'], k)\n")
put("home.store = place.store.clone(); place, since, met = None, 0, None; came and note('fetched home')", "home.store = place.store.clone(); place, since = None, 0; home.met[:] = -1; came and note('fetched home')")
cut("        w = home if place is None else place; snd, lamp =", "        if place is None:\n            met = order[e]", """        if place is None:
            if said is None and moved is not None and moves * TELL - told[0] - told[1] >= 1: said, call, by = moved, True, 'keeper'; told[1] += 1; home.do('call', moved)
            moved = None
            if said is None and habit and int(home.met) >= 0: said, by = int(home.met), 'habit'
        order, feeds = home.o[0].tolist(), int(home.role[0].argmin())
        L = me.look([(ONE, home if place is None else place)], polite=polite > 0 and place is None); polite = max(0, polite - 1); looks += 1; stay -= place is not None; pr = L.lg[0].softmax(0).tolist()
""")
put("            met = order[e] if e < 3 else None; gate.look(met is None, float(sto) < .5)", "            met = int(home.met) if int(home.met) >= 0 else None; gate.look(met is None, float(L.belly) < .5)")
put("                brain.learn()\n", "                brain.learn(); me.p = brain.p\n")
put("here = lambda: dict(st=st, felt=felt, mean=mean, heard=heard, role=home.role, o=home.o, base=home.base, store=home.store if place is None else place.store)", "here = lambda: dict(st=me.st, felt=me.felt, mean=home.mean[0], heard=home.heard[0].tolist(), role=home.role, o=home.o, base=home.base, store=home.store if place is None else place.store, her={k: v for k, v in me.keep().items() if k not in ('st', 'felt')}, house={k: getattr(home, k) for k in home.KEEP if k not in ('role', 'o', 'mean', 'heard', 'met')})")
put("gate.moments.append({k: v.clone() if torch.is_tensor(v) else tuple(x.clone() for x in v) if isinstance(v, tuple) else list(v) for k, v in here().items()})", "gate.moments.append(copy.deepcopy(here()))")
put("            due, told, moves = False, [0, 0, 0], 0\n", "            me.p = brain.p; due, told, moves = False, [0, 0, 0], 0\n")
put("heard=dict(zip(WORD, heard))", "heard=dict(zip(WORD, home.heard[0].tolist()))")
put("met=met if place is None else None", "met=(int(home.met) if int(home.met) >= 0 else None) if place is None else None")
put("alive=bool(w.alive[0])", "alive=bool((home if place is None else place).alive[0])"); put("belly=round(float(w.store), 2)", "belly=round(float(home.store if place is None else place.store), 2)")
put("gate.back('a link is no number any more', looks)", "gate.back('a link is no number any more', looks); me.p = brain.p")
put("gate.back('a learning broke off', looks)", "gate.back('a learning broke off', looks); me.p = brain.p")
put("r_ = gate.hour(looks);", "r_ = gate.hour(looks); me.p = brain.p;")
# 12-30 08:50: the guard that sends her back to yesterday's brain counted every look at which her hand touched nothing as lying still.  Under a glass the hand slides off, and it is hungry nearly only while the food is covered, when leaving it alone is right (joined1, 08:42: .39 of the hungry looks, the brain of birth .34).  So: lying still is a rest she chose, and hungry is a belly below half while the food stands open.  Without glasses it is the same count as before
put("order, feeds = home.o[0].tolist(), int(home.role[0].argmin())", "order, feeds = home.o[0].tolist(), int(home.role[0].argmin()); shut = bool(LOADED) and bool(home.under[0, feeds])")
put("gate.look(met is None, float(L.belly) < .5)", "gate.look(int(L.a[0]) == 3, float(L.belly) < .5 and not shut)")
# 12-30 08:52 (the lead): for the diary only, never a reason to go back: of the looks at which the food is covered and the belly below half, how many she let go by without a word.  If something sickens in this home it will be the mouth before the hand
put("begun, due = z.get('begun', looks), z.get('due', False)", "begun, due, hush_ = z.get('begun', looks), z.get('due', False), [[0, 0], [0, 0]]")
put("float(L.belly) < .5 and not shut); ", "float(L.belly) < .5 and not shut); hush_ = [[a_ + 1, b_ + (float(L.say[0]) == 0)] for a_, b_ in hush_] if shut and float(L.belly) < .5 else hush_; ")
put("still_hungry=round(r_[1], 3), ", "still_hungry=round(r_[1], 3), silent_over_glass=round(hush_[0][1] / max(1, hush_[0][0]), 3), hungry_over_glass=hush_[0][0], ")
put("if hasattr(brain, 'tell') else {}))", "if hasattr(brain, 'tell') else {})); hush_[0] = [0, 0]")
put("told_by_keeper=told[1], ", "told_by_keeper=told[1], silent_over_glass=round(hush_[1][1] / max(1, hush_[1][0]), 3), hungry_over_glass=hush_[1][0], ")
put("me.p = brain.p; due, told, moves = False, [0, 0, 0], 0", "me.p = brain.p; due, told, moves = False, [0, 0, 0], 0; hush_[1] = [0, 0]")
# 12-30 08:58: what the page must show of the home with a load: which things stand under a glass, what she says (the name a listener hears in it, or ? if he cannot make it out), whether somebody is there ; and that she is asleep while the evening is judged (minutes, in which nobody at the door gets an answer)
put("alive=bool((home if place is None else place).alive[0]), ", "alive=bool((home if place is None else place).alive[0]), asleep=False, **(dict(glass=[COL[j] for j in range(3) if bool(home.under[0, j])], says='' if float(L.say[0]) == 0 else WORD[int(home.named[0])] if bool(home.und[0]) else '?', there=int(home.near[0]) > 0) if LOADED and place is None else dict(glass=[], says='', there=False)), ")
put("            try: gate.evening(looks, here(), ", "            with LOCK: NOW['asleep'] = True\n            try: gate.evening(looks, here(), ")
put("'/home3.html'", "'/home4.html'")
compile(s, 'home4.py', 'exec'); open(D + 'home4.py', 'w', encoding='utf-8', newline='\n').write(s); print('home4.py written', len(s))
