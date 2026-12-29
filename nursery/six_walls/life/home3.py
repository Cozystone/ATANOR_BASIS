"""Home whose child learns while it lives, and goes out (12-30 04:00, seat life; made from the lead's parent/home2.py and fast9/learner.py, which stay as they are.  For copies of the life only, until the lead opens it on purpose.  The hand that tries to break it: ga).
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
python home3.py BRAIN LIFE PORT        env: FAST=1 no waiting, STOP=N looks and out, SEED, and every name in capitals below
GET / the page   GET /state?since=N   POST /do {"who":"claude","act":"name|call|feed|swap|habit","thing":"red"}"""
import sys, os, json, time, glob, threading, traceback; ENV = lambda k, d: type(d)(os.environ.get(k, d)); BRAIN, LIFE, PORT = sys.argv[1], os.path.abspath(sys.argv[2]), int(sys.argv[3]); assert os.path.basename(LIFE) != 'life.pt' and PORT != 8786, 'this program is for copies until the door is opened on purpose'
FAST, STOP, SEED, STEP, LAM, LEARN, HAZ, RULE, AGAIN, GB = ENV('FAST', 0), ENV('STOP', 0), ENV('SEED', int(time.time())), ENV('STEP', 2e-5), ENV('LAM', 1.), ENV('LEARN', 512), ENV('HAZ', 1 / 30), ENV('RULE', 'rule_news'), ENV('AGAIN', 0), ENV('GB', 1.5)
OUT, QUIET, POLITE, EVENING, TELL, HOUR = ENV('OUT', 0.), ENV('QUIET', 120), ENV('POLITE', 10), ENV('EVENING', 86016), ENV('TELL', .2), ENV('HOUR', 3600); TRIES, LIVES, LOSS, WORST, CALL, RESTS, RESTH = ENV('TRIES', 3), ENV('LIVES', 200), ENV('LOSS', .03), ENV('WORST', .05), ENV('CALL', .05), ENV('RESTS', .2), ENV('RESTH', .35)
DAYS = LIFE + '.days'; os.makedirs(DAYS, exist_ok=True); NUR = os.environ.get('NURSERY', 'WORK/nursery'); HERE = os.path.dirname(os.path.abspath(__file__)); os.chdir(NUR); sys.path[:0] = ['fast9', '.', 'body', 'gates', 'night/live']; sys.path.append(HERE + '/rules'); sys.argv = ['x', '-']
from http.server import ThreadingHTTPServer, BaseHTTPRequestHandler; from urllib.parse import urlparse, parse_qs
import numpy as np, torch, plain_5 as J, infant2 as I, room8n as R8, eye8, talk, anyroom as Y, home_room as HR
import roomsS, roomM, roomsQ, roomW, roomX, roomR, roomN, roomL, roomT, roomF, roomO, roomE_field, roomE_craft      # every room of childhood in its place, as the copies had them (home_flock.py)
from torch.nn import functional as f_
DEV, OP, CHILD, E = I.DEV, 1901858568, 'yIL892ADGHKNPRJm', Y.E
if str(DEV) != 'cpu': torch.cuda.set_per_process_memory_fraction(min(1., GB / (torch.cuda.get_device_properties(0).total_memory / 2 ** 30)))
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
    M = 1; p = E.named(th); N = M * n; ev = lambda x: x.view(M, n, *x.shape[1:]).float(); out = []
    for belly in (0, .3, -1):
        w = I.WORLDS['^'](N, torch.Generator(device=DEV).manual_seed(7), True); w.floor, w.harm, w.NAP = .2, 1., 0; w.role, w.o, w.store = (life[x].repeat(N, *[1] * (life[x].dim() - 1)) for x in ('role', 'o', 'store')); w.mean = life['mean'][None].repeat(N, 1, 1); w.heard = torch.tensor(life['heard'], device=DEV)[None].repeat(N, 1); st = tuple(x.repeat(M, n, *[1] * (x.dim() - 2)) for x in life['st']); felt = life['felt'].repeat(N, 1); g = torch.Generator(device=DEV).manual_seed(77); R, W = [], []
        for t in range(100 + 10 * calls):
            ask = t >= 100 and t % 10 == 0
            if ask and belly >= 0: new = (w.role.argmin(1) + 1 + torch.randint(0, 2, (N,), generator=g, device=DEV)) % 3; w.do('feed', new); w.do('call', new)
            if ask and belly: w.store = torch.full_like(w.store, .3)
            w.sense(); lk = w.look.clone(); lg, _, _, st = J.beat(p, ev(lk), ev(w.store), ev(w.lamp), ev(w.sound), ev(felt), st, OP); a = lg.reshape(N, 4).argmax(1); ask and belly == 0 and W.append((w.o.gather(1, lg.reshape(N, 4)[:, :3].argmax(1)[:, None])[:, 0] == new).float()); e = w.step(a)[1]; felt = J.felt_of(lk, e, a, w.savour, torch.ones(N, device=DEV))
            if ask: R.append((w.met == new if belly >= 0 else w.met < 0).float())
        out.append(torch.stack(R)[1:].mean(0).view(M, n).mean(1).cpu()); names = torch.stack(W)[1:].mean(0).view(M, n).mean(1).cpu() if W else names
    return torch.stack(out + [names], 1)      # brain x (as it is, hungry, lies still when hungry, the name is right)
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
        note('evening', evening=b.days, looks=looks, learnt=b.n, childhood=round(float(x[1].mean()), 3), change=round(float(d.mean()), 3), worst=CHILD[i], by=round(float(d[i]), 3), called=[round(float(q), 2) for q in c[1]], came_with=[round(float(q), 2) for q in c[0]], rested=round(r, 3), rested_hungry=round(r_, 3), hungry_looks=s.day[2], learnt_today=was, learning=b.on, bad_days=s.bad, bad_why=s.why, **({'night': [round(x, 2) for x in b.told_]} if getattr(b, 'told_', None) else {}), **calls); s.day = [0, 0, 0, 0]
@torch.no_grad()
def live():
    torch.manual_seed(SEED); brain = Rule(BRAIN, STEP, LAM); brain.g.manual_seed(SEED + 2); brain.seed = SEED % 10 ** 6; hasattr(brain, 'axes') and brain.axes(LIFE + '.axes'); g = torch.Generator(device=DEV).manual_seed(SEED); home = R8.W8(1, g, True); home.base = eye8.look(torch.tensor([[[1., .1, .1], [.1, .2, 1.], [1., .9, .1]]], device=DEV)); home.slip[:] = 0; home.haz[:] = HAZ; home.know[:] = 1; home.stay[:] = True; home.o[:] = torch.arange(3, device=DEV); home.drain[:] = .05; home.floor = .2; home.harm = 1.
    st = J.fresh(1, 1, opts=OP); felt = torch.zeros(1, 17, device=DEV); V = talk.voices()[1]; FULL = torch.stack([torch.tensor(np.stack([talk.Ea.shape(talk.Ea.load(f)) for f in sorted(glob.glob(f'body/ear/v2_w{w_}_p*.wav'))]), dtype=torch.float32, device=DEV) for w_ in WID]); assert float((FULL @ torch.tensor(talk.Ea.MIX[:, :8], dtype=torch.float32, device=DEV) - V[WID]).abs().max()) < 1e-4, 'the 128 numbers are not of the same recordings'; mean = torch.zeros(3, 8, device=DEV); heard = [0, 0, 0]; M0 = torch.load('body/ear/mean0.pt').to(DEV); met, looks, habit = None, 0, True; ev = lambda x: x.view(1, 1, *x.shape[1:]).float(); gate = Gate(brain)
    polite, alone, since, owes, place, stay, bag, told, moves, moved, z = 0, QUIET, 0, 0., None, 0, [], [0, 0, 0], 0, None, {}      # alone: looks since somebody was at the door; since: looks since it came home; owes: looks it should have been outside; place: the room outside, None at home; told: calls of this day by people, by the keeper, the keeper's that were right at once; moves: how often food moved of itself; moved: where to, just now
    if os.path.exists(LIFE):
        z = torch.load(LIFE, map_location=DEV, weights_only=False); st, felt, mean, heard, looks = z['st'], z['felt'], z['mean'], z['heard'], z['looks']; home.role, home.o, home.store = z['role'], z['o'], z['store']; owes, bag, told, moves, met = z.get('owes', 0.), z.get('bag', []), z.get('told', [0, 0, 0]), z.get('moves', 0), z.get('met')
        if 'learner' in z and z.get('rule') == RULE: brain.back(z['learner'])
        elif 'learner' in z: q = z['learner']; brain.th.copy_(q['th']); brain.older.copy_(q['older']); brain.birth.copy_(q['birth']); brain.n, brain.days = q['n'], q['days']; brain.p = E.named(brain.th); note('another rule', was=z.get('rule'), now=RULE)      # the links stay, only what changes them is another
        if 'gate' in z: gate.day, gate.hours, gate.why, gate.moments = z['gate'][:4]; gate.bad, gate.wait = z['gate'][4:] or (0, False)
        if AGAIN and not brain.on: brain.again(); gate.why, gate.bad, gate.wait = '', 0, False; note('learns again', looks=looks)
        note('woke', looks=looks, learning=brain.on, rule=RULE)
    else: note('born', brain=os.path.basename(BRAIN), rule=RULE)
    begun, due = z.get('begun', looks), z.get('due', False)      # evenings are counted from the look at which this way of living began
    while True:
        t0 = time.time(); said = by = full = None; call = False      # full: the word just heard as 128 numbers, for her mouth (speech seat, 05:20)
        with LOCK: todo, ASK[:] = ASK[:], []; came, COMES[0] = COMES[0] or bool(todo), 0
        for q in todo:
            k = COL.index(q['thing']) if q.get('thing') in COL else None
            if q['act'] == 'feed' and k is not None: home.role[0] = torch.tensor([0 if j == k else 1 + (j - k) % 3 // 2 for j in range(3)], device=DEV); moved = None; note('feed', who=q['who'], thing=COL[k])
            elif q['act'] == 'swap': home.o = home.o.roll(1, 1); note('swap', who=q['who'])
            elif q['act'] == 'habit': habit = bool(q.get('on')); note('habit', who=q['who'], on=habit)
            elif q['act'] in ('name', 'call') and k is not None: said, call, by = k, q['act'] == 'call', q['who']; polite = POLITE; told[0] += call
        alone, since = 0 if came else alone + 1, since + 1; owes = min(owes + OUT, 7200.) if brain.on else 0.      # once it has stopped learning there is no reason to send it out
        if place is not None and (came or stay == 0): owes += stay; home.store = place.store.clone(); place, since, met = None, 0, None; came and note('fetched home')
        elif place is None and owes >= 64 and since >= 64 and alone >= QUIET and not due: bag = bag or [CHILD[i] for i in torch.randperm(16).tolist()]; k_ = bag.pop(); place = I.WORLDS[k_](1, g, False); place.floor, place.harm, place.room, place.wide = .2, 1., k_, 1; place.store = home.store.clone(); owes -= 64; stay = 64; moved = None
        w = home if place is None else place; snd, lamp = torch.zeros(1, 8, device=DEV), torch.zeros(1, device=DEV)
        if place is None:
            if said is None and moved is not None and moves * TELL - told[0] - told[1] >= 1: said, call, by = moved, True, 'keeper'; told[1] += 1
            moved = None
            if said is None and habit and met is not None: said, by = met, 'habit'
            w.t = 0 if w.t > 60 else w.t; w.sense(); lamp[:] = float(call)
            if said is not None: q_ = int(torch.randint(0, 9, (1,), generator=g, device=DEV)); x, full = V[WID[said], q_], FULL[said, q_]; heard[said] += 1; mean[said] += (x - mean[said]) / min(heard[said], 20); known = [i for i in range(3) if heard[i]]; k_ = min(sum(heard), 60); x = x - (20 * M0 + k_ * mean[known].mean(0)) / (20 + k_); snd = 1.4 * f_.normalize(x, dim=0)[None]
        else:
            w.sense(); stay -= 1
            if torch.is_tensor(w.sound): snd = w.sound.float().clone()
            if torch.is_tensor(w.lamp): lamp = w.lamp.float().clone()
        look, sto, al = w.look.clone(), w.store.float().clone(), w.alive.clone(); lg, v, _, st = J.beat(brain.p, ev(look), ev(sto), ev(lamp), ev(snd), ev(felt), st, OP); pr = lg[0, 0].softmax(0).tolist(); lp = lg.reshape(1, 4).log_softmax(1); a = lp.argmax(1) if polite > 0 and place is None else torch.multinomial(lp.exp(), 1, generator=g)[:, 0]; polite = max(0, polite - 1); order, feeds = home.o[0].tolist(), int(home.role[0].argmin()); r, e, *_ = w.step(a); sav = (w.savour if hasattr(w, 'savour') else r).float(); x_ = torch.cat([look.float().flatten(1), snd, sto[:, None], lamp[:, None], felt], 1); felt = J.felt_of(look, e, a, sav, al.float()); brain.lived(torch.cat([x_, torch.stack([a.float(), r.float(), sav, lp.gather(1, a[:, None])[:, 0], v.reshape(1)], 1)], 1)); looks += 1; e = int(e); place is None and hasattr(brain, 'moment') and brain.moment(x_, lp.exp())
        if place is None:
            met = order[e] if e < 3 else None; gate.look(met is None, float(sto) < .5); turned = int(home.role[0].argmin())
            if turned != feeds: moved = turned; moves += 1; note('ran out', was=COL[feeds], now=COL[turned])
            if call and by == 'keeper': told[2] += met == said
        if looks % LEARN == 0:
            try:
                brain.learn()
                if brain.on and not bool(torch.isfinite(brain.th).all()): gate.back('a link is no number any more', looks)
            except Exception as x: note('went wrong', what=repr(x)[:300]); gate.back('a learning broke off', looks)
        here = lambda: dict(st=st, felt=felt, mean=mean, heard=heard, role=home.role, o=home.o, base=home.base, store=home.store if place is None else place.store)
        if (looks - begun) % HOUR == 0: r_ = gate.hour(looks); hasattr(brain, 'hour') and brain.hour(); note('hour', looks=looks, still=round(r_[0], 3), still_hungry=round(r_[1], 3), owes=round(owes), learnt=brain.n, **({'surprise_push_way': brain.tell()} if hasattr(brain, 'tell') else {}))
        due = due or (looks - begun) % EVENING == 0
        if (looks - begun) % (EVENING // 4) == EVENING // 8 and place is None: gate.moments.append({k: v.clone() if torch.is_tensor(v) else tuple(x.clone() for x in v) if isinstance(v, tuple) else list(v) for k, v in here().items()})
        if due and place is None:
            try: gate.evening(looks, here(), dict(moves=moves, told_by_people=told[0], told_by_keeper=told[1], came_at_once=round(told[2] / max(1, told[1]), 2)))
            except Exception as x: note('went wrong', what=repr(x)[:300], where=traceback.format_exc()[-400:]); brain.on and gate.stop('the evening could not be judged', looks)
            due, told, moves = False, [0, 0, 0], 0
        if call and by != 'keeper': note('call', who=by, word=WORD[said], thing=COL[said], went=COL[met] if met is not None else 'rest', right=met == said)
        elif said is not None and by not in ('habit', 'keeper'): note('name', who=by, word=WORD[said], thing=COL[said])
        went = 'out' if place is not None else COL[met] if met is not None else 'rest'
        with LOCK: NOW.update(looks=looks, belly=round(float(w.store), 2), order=[COL[j] for j in order], lean=[round(x, 2) for x in pr], went=went, ate=place is None and met == feeds, feeds=COL[feeds], said=WORD[said] if said is not None else '', by=by if said is not None else '', call=call, alive=bool(w.alive[0]), habit=habit, heard=dict(zip(WORD, heard)), away=place is not None, room=place.room if place is not None else '', owes=round(owes), learnt=brain.n, days=brain.days, learning=brain.on, went_back=gate.why, bad_days=gate.bad, tries=TRIES, tomorrow=gate.wait, told=told[:], moves=moves, at=time.strftime('%H:%M:%S'), took=round(time.time() - t0, 3))
        if looks % 60 == 0 or looks == STOP: put(dict(brain=BRAIN, looks=looks, begun=begun, due=due, rule=RULE, learner=brain.keep(), owes=owes, bag=bag, met=met if place is None else None, told=told, moves=moves, gate=(gate.day, gate.hours, gate.why, gate.moments, gate.bad, gate.wait), **here()), LIFE)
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
        COMES[0] = 1; s.out(open(HERE + '/home3.html', 'rb').read(), 'text/html')      # whoever opens the page finds it at home
    def do_POST(s):
        if s.headers.get('Origin') not in (None, f'http://localhost:{PORT}', f'http://127.0.0.1:{PORT}') or 'json' not in s.headers.get('Content-Type', ''): return s.send_error(403)
        try: q = json.loads(s.rfile.read(min(int(s.headers.get('Content-Length', 0)), 2000))); q = {'who': 'claude' if q.get('who') == 'claude' else 'founder', 'act': str(q.get('act')), 'thing': q.get('thing'), 'on': q.get('on')}
        except (ValueError, AttributeError): return s.send_error(400)
        with LOCK: ASK.append(q)
        s.out({'ok': True})
if __name__ == '__main__': threading.Thread(target=life_long, daemon=True).start(); print(f'home on http://localhost:{PORT}', flush=True); ThreadingHTTPServer(('127.0.0.1', PORT), Door).serve_forever()
