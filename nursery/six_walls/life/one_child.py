"""one_child.py: ONE LOOK OF A LIFE IS ONE FUNCTION, Being.look (12-30 07:00, seat life; the lead's word of 06:45, step 3 of walls/checks/judge_join.json).
The child that lives (home4.py: one life) and the copies that are measured (home_flock5.py, the evening's exam in home4.py: many lives side by side) call this same function.  Nothing else thinks, speaks, moves her hand or remembers, so what is measured on copies is said of the child.
  one look    she sees -> hears (what somebody says ; else her own voice of the look before) -> thinks, once -> speaks -> her hand goes -> she feels, and her belly -> it is laid over what was there
Four sockets.  With all four empty she is the child as it lives at home now, to the last number (same_look.py).
  .ear      her ear and her mouth, one organ, mouth/ear_memory.py as it stands.  hear(lg, look, felt, snd, lamp, on, deaf) -> lg    speak(core, a, gain, g, on, hush) -> said, sound    double(g) -> the same chance, other dice    keep() back(d)
            Old() below puts the mouth of mouth/speech_mouth.py into the same socket (everything lived before 07:00 had that one)
  .day      what changes her links while she lives, a rule of rules/ :  lived(row) at every look, moment(what she met, the chances of her acts) at home ; and, if it has them (memory, 07:36), waking(being) before anything of the look has happened (what she holds in mind now), held(being, L) after it (L.own_lg what her brain alone leant to, L.lg - L.own_lg what her ear added) ; its learn() is called by the program, not here
  .night    bed(her life as it is), night(whether this evening's brain may stay) ; called by the program in the evening
  boards    .places  na_check/scene.py: enter(st, look) before she thinks, keep(st) after.      The board of pairs lies inside the thinking itself: give another J and OP (na_check/pair_three)
A room is anything with  sense() look store alive sound lamp step(a) ; a home that can hear has hear(said, sound) and mute ; with TWICE it is also told what the double of her would have said.
For measuring only:  .deaf .blank .lots .bare (masks: hears nothing, forgets everything at every look, reaches for the three things by lot, finds her ear's sheet empty at every look) ;  .dull (numbers: 0 herself ; 1 and 2 no brain at all, only the ear's sheet and its mouth: full she lies still, else 1 a thing by lot at every look, 2 what fed her last, and when it does not, another by lot ; is it the brain that turns the ring, or the sheet?  the lead, 07:06 ; 3 ga's one line, never lying still: stays with what has just fed it, leaves what has not (fed: what the tongue tells, as in ga's plate and as she herself feels it ; a full belly gains nothing from food, and until 07:46 I read that as 'has not fed', which made the rule weaker than it is: .75 instead of .86) ; 4 a hand that knows the order in which food goes round, .kind: which thing lies where, .way: 1 or 2 ; what learning that order could give at most ; 5 (the lead, 08:37) stays with what feeds, and when that is empty leaves out what it has found empty since its last meal: two empty, so the third ; of two that are left not the one that hurt last ; what its hand slides off tells it nothing ; 6 as 5, and what its hand slides off is what feeds: in that home a glass never stands over anything else) ;  .before(ix, room, L) .after(ix, room, L): called before and after the hand goes, they may look and count, not touch"""
import types, torch
K, A, D, W = 3, 4, 8, 8      # things in view, acts (three and rest), numbers of a look, of a sound
class Being:
    def __init__(s, J, OP, p, M=1, n=1, dev='cpu', seed=0):      # J: the module that thinks (beat, fresh, felt_of) | p: the links of M brains by name, n lives each
        s.J, s.OP, s.p, s.M, s.n, s.N, s.dev = J, OP, p, M, n, M * n, torch.device(dev); z = lambda *k: torch.zeros(s.N, *k, device=s.dev); s.st, s.felt, s.own, s.gain, s.looks = J.fresh(M, n, opts=OP), z(17), z(W), z(), 0      # what is held in mind (everything laid over everything) | what was just felt | her own voice, still in the air | how much her wholeness changed through the last look at home
        s.g, s.gv = (torch.Generator(device=s.dev).manual_seed(seed + k) for k in (0, 5)); s.ear = s.day = s.night = s.places = s.habit = None; s.echo = True; s.deaf = s.blank = s.lots = s.bare = s.dull = None; s.fed = z(D); s.last, s.know, s.lastf, s.kind, s.way = z().long() - 1, z().long() - 1, z(), torch.arange(K, device=s.dev).repeat(s.N, 1), z().long() + 1; s.empt, s.hurt = z(K, ).bool(), z().long() - 1; s.words, s.taps = z(), z(); s.before = s.after = lambda ix, w, L: None
    @torch.no_grad()
    def look(s, rooms, polite=False, el=None):      # rooms: [(which lives, the room they stand in)] ; polite: she does what she leans to most, not by her own die ; el: seconds gone by, for a body with real time
        if s.day is not None and hasattr(s.day, 'waking'): s.day.waking(s)
        N, J = s.N, s.J; z = lambda *k, t=torch.float32: torch.zeros(N, *k, dtype=t, device=s.dev); V = lambda x: x.reshape(s.M, s.n, *x.shape[1:]); L = types.SimpleNamespace(look=z(K, D), snd=z(W), lamp=z(), belly=z(), alive=z(), say=z(), sound=z(W), r=z(), sav=z(), ok=z(), pr=z(), e=z(t=torch.long))
        # she sees, and hears
        for ix, w in rooms:
            w.sense(); L.look[ix], L.belly[ix], L.alive[ix] = w.look.float(), w.store.float(), w.alive.float()
            if torch.is_tensor(w.sound): L.snd[ix] = w.sound.float()
            if torch.is_tensor(w.lamp): L.lamp[ix] = w.lamp.float()
        tidy, raw = L.snd, [ix for ix, w in rooms if getattr(w, 'RAW', False)]      # raw: rooms that give a sound as it is ; what is usual in a voice is then read off her own sheet, nobody tells her which word it was
        if raw: ix = torch.cat(raw); tidy = L.snd.clone(); tidy[ix] = s.ear.tidy(L.look, L.snd)[ix]
        L.heard, lamp = tidy + s.own * (L.snd.abs().sum(1) == 0).float()[:, None], L.lamp
        if s.deaf is not None: L.heard, lamp = L.heard * ~s.deaf[:, None], lamp * ~s.deaf
        if s.blank is not None: s.st = tuple(torch.where(s.blank.view(s.M, s.n, *[1] * (x.dim() - 2)), b, x) for x, b in zip(s.st, J.fresh(s.M, s.n, opts=s.OP)))
        if s.blank is not None and s.dull is not None: q = s.blank; s.last, s.know, s.hurt = (torch.where(q, -1, x) for x in (s.last, s.know, s.hurt)); s.lastf, s.words, s.taps = (torch.where(q, 0., x) for x in (s.lastf, s.words, s.taps)); s.empt, s.fed = s.empt & ~q[:, None], s.fed * ~q[:, None]      # a hand without a brain forgets its own tally too
        # she thinks, once
        if s.places is not None: s.st = s.places.enter(s.st, V(L.look))
        lg, v, _, s.st = J.beat(s.p, V(L.look), V(L.belly), V(lamp), V(L.heard), V(s.felt), s.st, s.OP, **({} if el is None else {'el': V(el)}))
        if s.places is not None: s.places.keep(s.st)
        L.lg, L.v, L.x = lg.reshape(N, A).float(), v.reshape(N), torch.cat([L.look.flatten(1), L.heard, L.belly[:, None], lamp[:, None], s.felt], 1); s.belly = L.belly; L.can, hush, held = z(t=torch.bool), z(t=torch.bool), z(t=torch.bool)
        for ix, w in rooms:
            if hasattr(w, 'hear'): L.can[ix], hush[ix], held[ix] = True, w.mute, w.held
        if s.dull is not None: L.lg = torch.where(s.dull[:, None] > 0, s.simple(L), L.lg)
        ear = s.ear is not None and bool(L.can.any()); L.own_lg = L.lg      # own_lg: what the brain alone leans to ; lg: with what the ear adds when somebody speaks to her
        empty = (lambda: setattr(s.ear, 'Q', s.ear.Q * ~s.bare[:, None, None])) if ear and s.bare is not None and hasattr(s.ear, 'Q') else (lambda: None); empty()
        if ear: L.lg = s.ear.hear(L.lg, L.look, s.felt, L.snd, L.lamp, L.can, s.deaf); empty()
        for ix, w in rooms:      # (maker, 12-30 08:31) a room where she is spoken to by its own ear (the true table, maker/hand/outing.py): what is said there leans on her hand and never reaches her brain ; no other room has this
            if hasattr(w, 'pull'): L.lg = L.lg.clone(); L.lg[ix] = w.pull(L.lg[ix], s.felt[ix], None if s.deaf is None else s.deaf[ix])
        if s.habit is not None: L.lg = s.habit.lean(L.lg, s.st[0], s.gain)      # a trial (12-30 09:32): quick numbers of the hand, habit.py ; empty: nothing changes
        L.lp = L.lg.log_softmax(1); L.a = L.lp.argmax(1) if polite else torch.multinomial(L.lp.exp(), 1, generator=s.g)[:, 0]
        if s.lots is not None: L.a = torch.where(s.lots & (L.a < K), torch.randint(0, K, (N,), generator=s.gv, device=s.dev), L.a)
        if s.habit is not None: s.habit.went(L.lp.exp(), L.a)
        # she speaks
        if ear and s.dull is not None and hasattr(s.ear, 'lg'): s.ear.lg = s.ear.lg + 1e-3 * torch.nn.functional.one_hot(L.a, A).float() * (s.dull > 2).float()[:, None] * torch.tensor([1., 1., 1., 0.], device=s.dev)      # no brain, two things alike to it: it says the one it goes to
        if ear: core = s.st[0].reshape(N, -1).float(); L.say, L.sound = s.ear.speak(core if s.dull is None else torch.where(s.dull[:, None] > 0, s.five(L), core), L.a, s.gain, s.gv, L.can, hush)
        two = s.ear.double(s.gv) if ear and any(getattr(w, 'TWICE', False) for _, w in rooms) else None; s.own = L.sound * L.say[:, None] * float(s.echo)
        for ix, w in rooms:
            if hasattr(w, 'hear'): w.hear(L.say[ix], L.sound[ix], *((two[0][ix], two[1][ix]) if two and getattr(w, 'TWICE', False) else ()))
        # her hand goes ; she feels, and her belly
        for ix, w in rooms: s.before(ix, w, L)
        for ix, w in rooms:
            r, e, ok, pr, _ = w.step(L.a[ix]); L.r[ix], L.e[ix], L.ok[ix], L.pr[ix], L.sav[ix] = r.float(), e, ok.float(), pr.float(), (w.savour if hasattr(w, 'savour') else r).float()
            if hasattr(w, 'hear'): s.gain[ix] = r.float()
            s.after(ix, w, L)
        if held.any(): L.ok, L.pr = torch.where(held, torch.full_like(L.ok, -1.), L.ok), L.pr * ~held
        if s.dull is not None: i = torch.arange(N, device=s.dev); hit = L.a.clamp(max=K - 1); ate, miss = (L.r > 0) & (L.e < K), (L.a < K) & ~((L.r > 0) & (L.e < K)); other = (hit + 1 + torch.randint(0, 2, (N,), generator=s.gv, device=s.dev)) % K; s.fed = torch.where(ate[:, None], L.look[i, L.e.clamp(max=K - 1)], torch.where((miss & (s.wants(L) == hit))[:, None], L.look[i, other], s.fed))
        if s.dull is not None: s.words = .9 * s.words + L.say; met = L.e < K; e_ = L.e.clamp(max=K - 1); ate = met & (L.sav > 0); s.last, s.lastf = torch.where(met, e_, s.last), torch.where(met, 2. * ate.float() - 1, s.lastf); s.tried(L, met, e_, ate); s.know = torch.where(ate, e_, torch.where(met & (e_ == s.know), (s.kind == ((s.kind.gather(1, e_[:, None])[:, 0] + 3 - s.way) % 3)[:, None]).float().argmax(1), s.know))
        s.felt = J.felt_of(L.look, L.e, L.a, L.sav, L.alive); L.lpa = L.lp.gather(1, L.a[:, None])[:, 0]; s.looks += 1
        if s.day is not None:
            s.day.lived(torch.cat([L.x, torch.stack([L.a.float(), L.r, L.sav, L.lpa, L.v], 1)], 1))
            if hasattr(s.day, 'held'): s.day.held(s, L)
            if hasattr(s.day, 'moment') and all(hasattr(w, 'came') for _, w in rooms): s.day.moment(L.x, L.lp.exp())
        return L
    def five(s, L):      # no brain: when to speak is then learnt from belly and touch alone (ga's five numbers), each of them told by 44 cells
        tch = (s.felt[:, :D].abs().sum(1) > 0).float(); s.taps = .9 * s.taps + tch; return torch.stack([4 * (L.belly - .5), 1 - 2 * tch, 2 * s.words / (1 + s.words) - 1, s.taps / 5 - 1], 1).repeat_interleave(44, 1)
    def tried(s, L, met, e_, ate):      # no brain, 5 and 6: what has been found empty since the last meal, and what hurt last
        hot = lambda x: torch.nn.functional.one_hot(x, K).bool(); s.empt = (s.empt | hot(e_) & met[:, None]) & ~ate[:, None]; s.empt = torch.where(s.empt.all(1)[:, None], hot(e_), s.empt); s.hurt = torch.where(met & (L.sav < 0), e_, s.hurt); slid = (L.a < K) & ~met & (s.dull == 6); s.empt = torch.where(slid[:, None], ~hot(L.a.clamp(max=K - 1)), s.empt)
    def wants(s, L): return (torch.nn.functional.normalize(L.look, dim=2) * s.fed[:, None]).sum(2).argmax(1)      # no brain: the thing in view that looks most like what fed it last
    def simple(s, L):      # no brain: how such a life leans.  Full it lies still ; hungry it goes for one thing, 4 above the others, so that a word it heeds can turn it as it turns her
        w = torch.where(s.dull == 1, torch.randint(0, K, (s.N,), generator=s.gv, device=s.dev), s.wants(L)); full = (L.belly > .7).float(); one = lambda x: torch.nn.functional.one_hot(x.clamp(min=0), K).float() * (x >= 0).float()[:, None]; lg = torch.cat([4 * torch.nn.functional.one_hot(w, K).float(), (18 * full - 9)[:, None]], 1); lg2 = torch.cat([4 * torch.where((s.dull == 3)[:, None], one(s.last) * s.lastf[:, None], one(s.know)), torch.full_like(full, -9.)[:, None]], 1); left = K - s.empt.sum(1); lg5 = torch.cat([torch.where((s.lastf > 0)[:, None] & ~s.empt.any(1)[:, None], one(s.last) * 4, -4. * s.empt.float() - 2. * (one(s.hurt) * ~s.empt) * (left > 1)[:, None]), torch.full_like(full, -9.)[:, None]], 1); lg2 = torch.where((s.dull > 4)[:, None], lg5, lg2); return torch.where((s.dull > 2)[:, None], lg2, lg)
    def keep(s): return dict(st=s.st, felt=s.felt, own=s.own, gain=s.gain, looks=s.looks, dice=[s.g.get_state(), s.gv.get_state()], ear=s.ear.keep() if s.ear is not None else None, places=s.places.state() if s.places is not None else None)      # everything of hers but her links
    def back(s, d, dice=True):      # dice=False: awake again with new dice
        f = lambda x: x.to(s.dev); s.st, s.felt, s.own, s.gain, s.looks = tuple(f(x) for x in d['st']), f(d['felt']), f(d['own']), f(d['gain']), d['looks']
        if dice: [g.set_state(x.cpu()) for g, x in zip((s.g, s.gv), d['dice'])]
        if s.ear is not None and d.get('ear'): s.ear.back(d['ear'])
        if s.places is not None and d.get('places'): s.places.load(d['places'])
        return s
class Old:      # the mouth of mouth/speech_mouth.py (names on a sheet beside the brain, six numbers say when) in the socket of the ear ; laid=False: a word that comes with the lamp is not laid as the name of what she has just touched
    def __init__(s, being, Voice, rate=.05, laid=True): s.b, s.v, s.laid = being, Voice(being.N, 1, being.dev, rate), laid
    def hear(s, lg, look, felt, snd, lamp, on, deaf=None): s.now = lg, look, felt, snd if s.laid else snd * (lamp == 0).float()[:, None]; return lg
    def speak(s, core, a, gain, g, on, hush): b = s.b; W_, b_ = (b.p[k][:, :2].float().repeat_interleave(b.n, 0) for k in ('gate.weight', 'gate.bias')); say, sound = s.v.look(core, W_, b_, *s.now, b.belly, gain, g, on, hush); return say[:, 0], sound[:, 0].float()
    def keep(s): return s.v.keep()
    def back(s, d): s.v.back(d); return s
def hearth(HR, mouth=False, raw=False):      # mouth: a home that hears her (whoever minds the home sees what she said ; nobody comes for it) ; raw: her ear gets a sound as it is, no word number (home_load.RAW)      # the home of one child, as a room: the home of the copies (home_room.Home), and the dice and the arithmetic of home3.py (a voice is only drawn when something is said ; the copies' ear is the same but for rounding, 1e-7, which grew to 2e-5 in a chance after a thousand looks)
    class Hearth(HR.Home):
        RAW = raw
        def ear(s, said, which):
            k, V, M0 = int(said[0]), HR.Home.V, HR.Home.M0; y = x = V[k, int(which[0])]; s.heard[0, k] += 1; h = s.heard[0].tolist(); s.mean[0, k] += (x - s.mean[0, k]) / min(h[k], 20); c = min(sum(h), 60); x = x - (20 * M0 + c * s.mean[0][[i for i in range(3) if h[i]]].mean(0)) / (20 + c); return 7 * (y - M0)[None] if s.RAW else 1.4 * torch.nn.functional.normalize(x, dim=0)[None]
        def sense(s): s.see(); said = torch.where(s.say >= 0, s.say, torch.where(s.habit, s.met, -1)); s.sound = s.ear(said, s.ri(9, s.n)) if bool((said >= 0).any()) else torch.zeros(s.n, W, device=s.i.device); s.lamp = s.called.float(); s.say, s.called = torch.full_like(s.say, -1), torch.zeros_like(s.called)
    if not mouth: return Hearth
    class Heard(Hearth):
        mute, words = False, ()      # words: what she said and was understood, the last hundred, for whoever minds the home
        held = property(lambda s: torch.zeros(s.n, dtype=torch.bool, device=s.i.device))
        def hear(s, said, sound):
            if not bool(said[0] > 0): s.named = -1; return
            h = s.heard[0].tolist(); c = min(sum(h), 60); off = (20 * HR.Home.M0 + c * s.mean[0][[i for i in range(3) if h[i]]].mean(0)) / (20 + c); q = torch.nn.functional.normalize(HR.Home.V.mean(1) - off, dim=1) @ torch.nn.functional.normalize(sound[0], dim=0); s.named = int(q.argmax()) if float(q.max()) > .6 else -1; s.words = (*s.words[-99:], s.named)
    return Heard
