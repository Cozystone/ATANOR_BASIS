"""home4.py (12-30 07:10, seat life; made from home3.py by make_home4.py): home3.py whose child lives by ONE function, one_child.Being.look, the same that every measured copy lives by (the evening's exam too).
  Sockets, all empty: home3.py to the last number (same_look.py).   EAR=recall: mouth/ear_memory.py | RULE=rule_none: links stand still, else a rule of rules/ (day and night) | BOARD=folder: its plain_5 thinks with a board of pairs, with its OP | PLACES=1: na_check/scene.py
  LOADED=1: the home of rooms/home_load.py, where some things have to be asked for (KIND: its letter ; LOAD: its numbers).   RAW=1 LAMP=hers: her ear is told no word numbers, and nothing about the lamp.   SAME=1: she wakes with the very dice she fell asleep with
Home whose child learns while it lives, and goes out (12-30 04:00, seat life; made from the lead's parent/home2.py and fast9/learner.py, which stay as they are.  For copies of the life only, until the lead opens it on purpose.  The hand that tries to break it: ga).
Why it goes out: a copy that learnt at home alone lay down more every hour (rest .14 -> .48 in ten hours: the belly is full, nothing is lost by lying).  With a quarter of the day in the rooms of its childhood, a minute in every four, it stays up (.07), keeps the old rooms and learns the home.  In one piece at the end of the day it does not work (.55), at the end of every hour less well (.13).
Why it is called: a word nobody uses is forgotten.  TELL is the share of the moves of food that must be told: people's own calls first, and what is missing the keeper calls, only when food has moved of itself, at once and truly.
A day:  at home only (OUT=0) since 06:40: a room of childhood wipes the names of the home out of what is quickly remembered (.79 -> .59 to .30 on coming back, for minutes ; doorway_D.txt), and with the law in RULE it does not lie down at home any more.  With OUT=.25 as it was: OUT of all looks outside, 64 at a time: a room of childhood with its own things; belly, memory and hand are its own; things at home stand still meanwhile.  Whoever opens the page or comes to the door finds it home at that very look; it goes out again after QUIET looks in which nobody came, and lives what it owes, never more than every other minute.
Hand:   it lives by the die of its own leaning; for POLITE looks after a person's word or call it does what it leans to most.
Links:  change every LEARN looks from the last minutes, at home or out, by the rule named in RULE: a file whose Learner(brain file, STEP, LAM) has  th (1 x links), p (the same by name), birth, older, on, n, days, g, seed;  lived(row), learn(), keep() -> what to save, back(what was saved), again();  and, if it wants them, axes(file) before anything else (a file of its own beside the life), hour(), moment(what a look at home was: 51 numbers, the chances of its four acts), bed(the life as it is now) before the evening is judged, night(whether this evening's brain may stay) after it.
Gate:   what makes it go back to the brain of the evening before.  It tries again the next day; after TRIES bad days in a row it stops learning until somebody looks (AGAIN=1 lets it begin again), and the page says so in large letters:
        after every learning   a link that is no number any more, or a learning that broke off
        every hour             at home it lay still more than RESTH of the looks of the last two hours at which its belly was below half (resting when the belly is full is no illness: the lead, 04:40)
        every EVENING looks    against the brain it came with, in the same never-seen rooms and with its memory of four moments of the day:   childhood lower than LOSS on the mean or WORST in one room (asked again on four other sheets before it is believed) | called, right at once lower than CALL, with the belly as it is or hungry | made to point when a name is called it points at the thing lower than CALL | asked with a belly of .3 and nobody calling it lies still .1 more often than as it came | lay still with the belly below half above RESTS
        A brain that went wrong is kept too (bad*.pt).  An evening that could not be judged stops the learning, not the life.
python home4.py BRAIN LIFE PORT        env: FAST=1 no waiting, STOP=N looks and out, SEED, and every name in capitals below
GET / the page   GET /state?since=N   POST /do {"who":"claude","act":"name|call|feed|swap|habit","thing":"red"}"""
import sys, os, json, time, glob, copy, threading, traceback; ENV = lambda k, d: type(d)(os.environ.get(k, d)); BRAIN, LIFE, PORT = sys.argv[1], os.path.abspath(sys.argv[2]), int(sys.argv[3]); assert os.path.basename(LIFE) != 'life.pt' and PORT != 8786, 'this program is for copies until the door is opened on purpose'
FAST, STOP, SEED, STEP, LAM, LEARN, HAZ, RULE, AGAIN, GB = ENV('FAST', 0), ENV('STOP', 0), ENV('SEED', int(time.time())), ENV('STEP', 2e-5), ENV('LAM', 1.), ENV('LEARN', 512), ENV('HAZ', 1 / 30), ENV('RULE', 'rule_news'), ENV('AGAIN', 0), ENV('GB', 1.5)
OUT, QUIET, POLITE, EVENING, TELL, HOUR = ENV('OUT', 0.), ENV('QUIET', 120), ENV('POLITE', 10), ENV('EVENING', 86016), ENV('TELL', .2), ENV('HOUR', 3600); TRIES, LIVES, LOSS, WORST, CALL, RESTS, RESTH = ENV('TRIES', 3), ENV('LIVES', 200), ENV('LOSS', .03), ENV('WORST', .05), ENV('CALL', .05), ENV('RESTS', .2), ENV('RESTH', .35)
DAYS = LIFE + '.days'; os.makedirs(DAYS, exist_ok=True); NUR = os.environ.get('NURSERY', 'WORK/nursery'); HERE = os.path.dirname(os.path.abspath(__file__)); os.chdir(NUR); EAR, BOARD, PLACES, LOADED = ENV('EAR', 'off'), ENV('BOARD', ''), ENV('PLACES', 0), ENV('LOADED', 0); sys.path[:0] = [*([BOARD] if BOARD else []), 'fast9', '.', 'body', 'gates', 'night/live']; sys.path += [HERE + '/rules', HERE + '/rooms', HERE]; sys.argv = ['x', '-']
from http.server import ThreadingHTTPServer, BaseHTTPRequestHandler; from urllib.parse import urlparse, parse_qs
import numpy as np, torch, plain_5 as J, infant2 as I, room8n as R8, eye8, talk, anyroom as Y, home_room as HR, one_child as OC, importlib.util as U_
import roomsS, roomM, roomsQ, roomW, roomX, roomR, roomN, roomL, roomT, roomF, roomO, roomE_field, roomE_craft      # every room of childhood in its place, as the copies had them (home_flock.py)
from torch.nn import functional as f_
DEV, OP, CHILD, E = I.DEV, ENV('OP', 1901858568), 'yIL892ADGHKNPRJm', Y.E
if str(DEV) != 'cpu': torch.cuda.set_per_process_memory_fraction(min(1., GB / (torch.cuda.get_device_properties(0).total_memory / 2 ** 30)))
def by_path(name, f): q = U_.spec_from_file_location(name, f); m = U_.module_from_spec(q); q.loader.exec_module(m); return m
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
Rule = __import__(RULE).Learner; COL = ['red', 'blue', 'yellow']; WORD = ['moloo', 'keeto', 'bola']; WID = [0, 1, 3]; LOG, LOCK, ASK, COMES = [], threading.Lock(), [], [0]; NOW = {}
def note(kind, **k):
    with LOCK: LOG.append({'n': len(LOG), 'at': time.strftime('%H:%M:%S'), 'kind': kind, **k}); line = json.dumps({'day': time.strftime('%m-%d'), **LOG[-1]}, ensure_ascii=False)
    try:
        with open(LIFE + '.diary.jsonl', 'a', encoding='utf-8') as f: f.write(line + '\n')
    except OSError: pass      # somebody holds the diary at this very moment: living is more than writing
def put(x, file):      # written beside it and put in its place in one move; a reader who holds the old one makes us try again, never stop
    torch.save(x, file + '.new')
    for k in range(20):
        try: return os.replace(file + '.new', file)
        except OSError: time.sleep(.05)
    note('could not be saved', file=os.path.basename(file))
@torch.no_grad()
def called(th, life, n=192, calls=24):      # somebody comes: food is moved and its name called, truly, every ten looks.  Every brain in th, one after another, meets the same lives with the same memory, belly and home, those of the life at this moment.  -> brain x right at once from the second call on (belly as it is, hungry), how often it lies still at a look at which its belly is suddenly at .3 and nobody calls, and how often what it leans to most among the three things is the one that was called (belly as it is: whether the name is right, go or not)
    if len(th) > 1: return torch.cat([called(t[None], life, n, calls) for t in th])
    p = E.named(th); N, out, ix = n, [], torch.arange(n, device=DEV)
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
class Gate:
    def __init__(s, brain): s.bad, s.wait, s.b, s.day, s.hours, s.why, s.moments = 0, False, brain, [0, 0, 0, 0], [[0, 0, 0, 0]], '', []      # day: looks at home, of them still, looks at home with the belly below half, of them still; hours: the same for every hour; moments: the life as it was at four times of this day (how well it goes when called hangs on what it has just lived); bad: days in a row on which it had to go back; wait: went back in the middle of the day, learns again after this evening
    def look(s, still, low):
        for q in (s.day, s.hours[-1]): q[0] += 1; q[1] += still; q[2] += low; q[3] += low and still
    def stop(s, why, looks): s.b.on = False; s.why = why; note('stopped learning', why=why, looks=looks)
    def back(s, why, looks, evening=False):      # to the brain of the evening before; the one that went wrong is kept
        b = s.b; torch.save({k: x[0].clone().cpu() for k, x in E.named(b.th).items()}, f'{DAYS}/bad{looks}.pt'); b.th.copy_(b.older); b.p = E.named(b.th); s.bad += 1; s.why = why; note('went back', why=why, looks=looks, times=s.bad); s.stop(f'{s.bad} days in a row: {why}', looks) if s.bad >= TRIES else s.rest(evening)
    def rest(s, evening):      # the next day begins right after the evening; a day that broke in the middle is lived to its end without learning
        s.b.on, s.wait = False, True
        if evening: s.morning()
    def morning(s): s.b.again(); s.wait = False; note('learns again', after=s.why, times=s.bad)
    def hour(s, looks):      # two hours together, so that one quiet hour is not enough
        h = [sum(x[i] for x in s.hours) for i in range(4)]; r = h[3] / max(1, h[2])
        if s.b.on and len(s.hours) == 2 and h[2] >= 40 and r > RESTH: s.back(f'lay still {r:.2f} of the looks of the last two hours at which its belly was below half', looks)
        s.hours = s.hours[-1:] + [[0, 0, 0, 0]]; return h[1] / max(1, h[0]), r
    def exam(s, th, sheets):      # brain x room.  One brain and one sheet at a time: only so do both brains meet the very same lives (together they would draw different ones from one pot), and it never needs more room on the card
        one = lambda t, q: (lambda r: torch.cat([r[k][0] for k in CHILD]).cpu())(Y.lives(E.named(t), [(k, LIVES) for k in CHILD], OP, q, True, floors=(.2,)))
        return torch.stack([torch.stack([one(th[m:m + 1], q) for q in sheets]).mean(0) for m in range(len(th))])
    def evening(s, looks, life, calls):
        b = s.b; b.on and hasattr(b, 'bed') and b.bed(life); two = torch.cat([b.birth, b.th]); x = s.exam(two, [515030]); d = x[1] - x[0]
        if d.mean() < -LOSS or d.min() < -WORST: x = s.exam(two, [515031, 515032, 515033, 515034]); d = x[1] - x[0]
        c = torch.stack([called(two, x_) for x_ in s.moments[-3:] + [life]]).mean(0); s.moments = []; dc = c[1] - c[0]; r, r_ = s.day[1] / max(1, s.day[0]), s.day[3] / max(1, s.day[2]); i = int(d.argmin()); why = [f'childhood {float(d.mean()):+.3f} on the mean'] * bool(d.mean() < -LOSS) + [f'room {CHILD[i]} {float(d[i]):+.3f}'] * bool(d.min() < -WORST) + [f'called, right at once {float(c[1, 0]):.2f}, as it came {float(c[0, 0]):.2f}'] * bool(dc[0] < -CALL) + [f'called hungry {float(c[1, 1]):.2f}, as it came {float(c[0, 1]):.2f}'] * bool(dc[1] < -CALL) + [f'lies still when hungry {float(c[1, 2]):.2f}, as it came {float(c[0, 2]):.2f}'] * bool(dc[2] > .1) + [f'names right {float(c[1, 3]):.2f}, as it came {float(c[0, 3]):.2f}'] * bool(dc[3] < -CALL) + [f'lay still {r_:.2f} of the {s.day[2]} looks at which its belly was below half'] * bool(r_ > RESTS and s.day[2] >= 40)
        b.days += 1; torch.save({k: q[0].clone().cpu() for k, q in E.named(b.th).items()}, f'{DAYS}/d{b.days}.pt'); torch.save({**life, 'looks': looks}, f'{DAYS}/life{b.days}.pt'); was = b.on
        if hasattr(b, 'night') and was: b.night(not why)
        if was and why: s.back('; '.join(why), looks, True)
        elif was: b.older.copy_(b.th); s.bad, s.why = 0, ''
        elif s.wait: s.morning()
        note('evening', evening=b.days, looks=looks, learnt=b.n, childhood=round(float(x[1].mean()), 3), change=round(float(d.mean()), 3), worst=CHILD[i], by=round(float(d[i]), 3), called=[round(float(q), 2) for q in c[1]], came_with=[round(float(q), 2) for q in c[0]], first_call=round(float(c[1, 4]), 2), rested=round(r, 3), rested_hungry=round(r_, 3), hungry_looks=s.day[2], learnt_today=was, learning=b.on, bad_days=s.bad, bad_why=s.why, **({'night': [round(x, 2) for x in b.told_]} if getattr(b, 'told_', None) else {}), **calls); s.day = [0, 0, 0, 0]
@torch.no_grad()
def live():
    torch.manual_seed(SEED); brain = Rule(BRAIN, STEP, LAM); brain.g.manual_seed(SEED + 2); brain.seed = SEED % 10 ** 6; hasattr(brain, 'axes') and brain.axes(LIFE + '.axes'); me = being(brain.p, 1, None, SEED); me.day, g = brain, me.g; w8 = R8.W8(1, g, True); home = Hearth(1, torch.Generator(device=DEV).manual_seed(SEED + 1), True); home.g, home.role, home.store = g, w8.role, w8.store; home.o[:] = torch.arange(3, device=DEV); home.floor = .2; home.harm = 1.; home.mean[:], home.heard[:] = 0, 0; ONE = torch.zeros(1, dtype=torch.long, device=DEV)      # w8: the room home3.py made, only for the dice it threw
    if not LOADED: home.haz[:] = HAZ
    met, looks, habit, gate = None, 0, True, Gate(brain)
    polite, alone, since, owes, place, stay, bag, told, moves, moved, z = 0, QUIET, 0, 0., None, 0, [], [0, 0, 0], 0, None, {}      # alone: looks since somebody was at the door; since: looks since it came home; owes: looks it should have been outside; place: the room outside, None at home; told: calls of this day by people, by the keeper, the keeper's that were right at once; moves: how often food moved of itself; moved: where to, just now
    if os.path.exists(LIFE):
        z = torch.load(LIFE, map_location=DEV, weights_only=False); me.st, me.felt, looks = z['st'], z['felt'], z['looks']; home.mean[0], home.heard[0] = z['mean'], torch.tensor(z['heard'], device=DEV); home.role, home.o, home.store = z['role'], z['o'], z['store']; owes, bag, told, moves = z.get('owes', 0.), z.get('bag', []), z.get('told', [0, 0, 0]), z.get('moves', 0); her = z.get('her') or {}
        for k_, x_ in (z.get('house') or {}).items(): hasattr(home, k_) and setattr(home, k_, x_.to(DEV))
        home.met[:] = -1 if z.get('met') is None else z['met']; habit = bool(home.habit[0]); her and me.back({**me.keep(), **{k: v for k, v in her.items() if v is not None}, 'st': z['st'], 'felt': z['felt']}, dice=ENV('SAME', 0) == 1)
        if 'learner' in z and z.get('rule') == RULE: brain.back(z['learner'])
        elif 'learner' in z: q = z['learner']; brain.th.copy_(q['th']); brain.older.copy_(q['older']); brain.birth.copy_(q['birth']); brain.n, brain.days = q['n'], q['days']; brain.p = E.named(brain.th); note('another rule', was=z.get('rule'), now=RULE)      # the links stay, only what changes them is another
        if 'gate' in z: gate.day, gate.hours, gate.why, gate.moments = z['gate'][:4]; gate.bad, gate.wait = z['gate'][4:] or (0, False)
        if AGAIN and not brain.on: brain.again(); gate.why, gate.bad, gate.wait = '', 0, False; note('learns again', looks=looks)
        note('woke', looks=looks, learning=brain.on, rule=RULE)
    else: note('born', brain=os.path.basename(BRAIN), rule=RULE)
    begun, due, hush_ = z.get('begun', looks), z.get('due', False), [[0, 0], [0, 0]]      # evenings are counted from the look at which this way of living began
    while True:
        t0 = time.time(); said = by = None; call = False
        with LOCK: todo, ASK[:] = ASK[:], []; came, COMES[0] = COMES[0] or bool(todo), 0
        for q in todo:
            k = COL.index(q['thing']) if q.get('thing') in COL else None
            if q['act'] == 'feed' and k is not None: home.do('feed', k); moved = None; note('feed', who=q['who'], thing=COL[k])
            elif q['act'] == 'swap': home.do('swap'); note('swap', who=q['who'])
            elif q['act'] == 'habit': habit = bool(q.get('on')); home.do('habit', int(habit)); note('habit', who=q['who'], on=habit)
            elif q['act'] in ('name', 'call') and k is not None: said, call, by = k, q['act'] == 'call', q['who']; polite = POLITE; told[0] += call; home.do(q['act'], k)
        alone, since = 0 if came else alone + 1, since + 1; owes = min(owes + OUT, 7200.) if brain.on else 0.      # once it has stopped learning there is no reason to send it out
        if place is not None and (came or stay == 0): owes += stay; home.store = place.store.clone(); place, since = None, 0; home.met[:] = -1; came and note('fetched home')
        elif place is None and owes >= 64 and since >= 64 and alone >= QUIET and not due: bag = bag or [CHILD[i] for i in torch.randperm(16).tolist()]; k_ = bag.pop(); place = I.WORLDS[k_](1, g, False); place.floor, place.harm, place.room, place.wide = .2, 1., k_, 1; place.store = home.store.clone(); owes -= 64; stay = 64; moved = None
        if place is None:
            if said is None and moved is not None and moves * TELL - told[0] - told[1] >= 1: said, call, by = moved, True, 'keeper'; told[1] += 1; home.do('call', moved)
            moved = None
            if said is None and habit and int(home.met) >= 0: said, by = int(home.met), 'habit'
        order, feeds = home.o[0].tolist(), int(home.role[0].argmin()); shut = bool(LOADED) and bool(home.under[0, feeds])
        L = me.look([(ONE, home if place is None else place)], polite=polite > 0 and place is None); polite = max(0, polite - 1); looks += 1; stay -= place is not None; pr = L.lg[0].softmax(0).tolist()
        if place is None:
            met = int(home.met) if int(home.met) >= 0 else None; gate.look(int(L.a[0]) == 3, float(L.belly) < .5 and not shut); hush_ = [[a_ + 1, b_ + (float(L.say[0]) == 0)] for a_, b_ in hush_] if shut and float(L.belly) < .5 else hush_; turned = int(home.role[0].argmin())
            if turned != feeds: moved = turned; moves += 1; note('ran out', was=COL[feeds], now=COL[turned])
            if call and by == 'keeper': told[2] += met == said
        if looks % LEARN == 0:
            try:
                brain.learn(); me.p = brain.p
                if brain.on and not bool(torch.isfinite(brain.th).all()): gate.back('a link is no number any more', looks); me.p = brain.p
            except Exception as x: note('went wrong', what=repr(x)[:300]); gate.back('a learning broke off', looks); me.p = brain.p
        here = lambda: dict(st=me.st, felt=me.felt, mean=home.mean[0], heard=home.heard[0].tolist(), role=home.role, o=home.o, base=home.base, store=home.store if place is None else place.store, her={k: v for k, v in me.keep().items() if k not in ('st', 'felt')}, house={k: getattr(home, k) for k in home.KEEP if k not in ('role', 'o', 'mean', 'heard', 'met')})
        if (looks - begun) % HOUR == 0: r_ = gate.hour(looks); me.p = brain.p; hasattr(brain, 'hour') and brain.hour(); note('hour', looks=looks, still=round(r_[0], 3), still_hungry=round(r_[1], 3), silent_over_glass=round(hush_[0][1] / max(1, hush_[0][0]), 3), hungry_over_glass=hush_[0][0], owes=round(owes), learnt=brain.n, **({'surprise_push_way': brain.tell()} if hasattr(brain, 'tell') else {})); hush_[0] = [0, 0]
        due = due or (looks - begun) % EVENING == 0
        if (looks - begun) % (EVENING // 4) == EVENING // 8 and place is None: gate.moments.append(copy.deepcopy(here()))
        if due and place is None:
            with LOCK: NOW['asleep'] = True
            try: gate.evening(looks, here(), dict(moves=moves, told_by_people=told[0], told_by_keeper=told[1], silent_over_glass=round(hush_[1][1] / max(1, hush_[1][0]), 3), hungry_over_glass=hush_[1][0], came_at_once=round(told[2] / max(1, told[1]), 2)))
            except Exception as x: note('went wrong', what=repr(x)[:300], where=traceback.format_exc()[-400:]); brain.on and gate.stop('the evening could not be judged', looks)
            me.p = brain.p; due, told, moves = False, [0, 0, 0], 0; hush_[1] = [0, 0]
        if call and by != 'keeper': note('call', who=by, word=WORD[said], thing=COL[said], went=COL[met] if met is not None else 'rest', right=met == said)
        elif said is not None and by not in ('habit', 'keeper'): note('name', who=by, word=WORD[said], thing=COL[said])
        went = 'out' if place is not None else COL[met] if met is not None else 'rest'
        with LOCK: NOW.update(looks=looks, belly=round(float(home.store if place is None else place.store), 2), order=[COL[j] for j in order], lean=[round(x, 2) for x in pr], went=went, ate=place is None and met == feeds, feeds=COL[feeds], said=WORD[said] if said is not None else '', by=by if said is not None else '', call=call, alive=bool((home if place is None else place).alive[0]), asleep=False, **(dict(glass=[COL[j] for j in range(3) if bool(home.under[0, j])], says='' if float(L.say[0]) == 0 else WORD[int(home.named[0])] if bool(home.und[0]) else '?', there=int(home.near[0]) > 0) if LOADED and place is None else dict(glass=[], says='', there=False)), habit=habit, heard=dict(zip(WORD, home.heard[0].tolist())), away=place is not None, room=place.room if place is not None else '', owes=round(owes), learnt=brain.n, days=brain.days, learning=brain.on, went_back=gate.why, bad_days=gate.bad, tries=TRIES, tomorrow=gate.wait, told=told[:], moves=moves, at=time.strftime('%H:%M:%S'), took=round(time.time() - t0, 3))
        if looks % 60 == 0 or looks == STOP: put(dict(brain=BRAIN, looks=looks, begun=begun, due=due, rule=RULE, learner=brain.keep(), owes=owes, bag=bag, met=(int(home.met) if int(home.met) >= 0 else None) if place is None else None, told=told, moves=moves, gate=(gate.day, gate.hours, gate.why, gate.moments, gate.bad, gate.wait), **here()), LIFE)
        if STOP and looks >= STOP: os._exit(0)
        FAST or time.sleep(max(0, 1 - (time.time() - t0)))
def life_long():
    try: live()
    except Exception: note('the life broke off', where=traceback.format_exc()[-1500:]); traceback.print_exc(); os._exit(1)      # never a door with nobody behind it
class Door(BaseHTTPRequestHandler):
    def log_message(s, *a): pass
    def out(s, b, t='application/json'): b = b if isinstance(b, bytes) else json.dumps(b, ensure_ascii=False).encode(); s.send_response(200); s.send_header('Content-Type', t + '; charset=utf-8'); s.send_header('Cache-Control', 'no-store'); s.send_header('Content-Length', str(len(b))); s.end_headers(); s.wfile.write(b)
    def do_GET(s):
        u = urlparse(s.path)
        if u.path == '/state': n = int(parse_qs(u.query).get('since', ['0'])[0]); LOCK.acquire(); d = {**NOW, 'log': LOG[n:][-40:], 'next': len(LOG)}; LOCK.release(); return s.out(d)
        COMES[0] = 1; s.out(open(HERE + '/home4.html', 'rb').read(), 'text/html')      # whoever opens the page finds it at home
    def do_POST(s):
        if s.headers.get('Origin') not in (None, f'http://localhost:{PORT}', f'http://127.0.0.1:{PORT}') or 'json' not in s.headers.get('Content-Type', ''): return s.send_error(403)
        try: q = json.loads(s.rfile.read(min(int(s.headers.get('Content-Length', 0)), 2000))); q = {'who': 'claude' if q.get('who') == 'claude' else 'founder', 'act': str(q.get('act')), 'thing': q.get('thing'), 'on': q.get('on')}
        except (ValueError, AttributeError): return s.send_error(400)
        with LOCK: ASK.append(q)
        s.out({'ok': True})
if __name__ == '__main__': threading.Thread(target=life_long, daemon=True).start(); print(f'home on http://localhost:{PORT}', flush=True); ThreadingHTTPServer(('127.0.0.1', PORT), Door).serve_forever()
