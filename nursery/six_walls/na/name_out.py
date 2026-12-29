"""A name learnt outside: is it still hers at home?   (12-30 07:05, seat na; asked for by the lead at 06:54: food and the state of mind belong to a place, a name does not)
   The child of the home with her memory (BIRTH=4283.. : another birth, 48 minutes at home first).  Three minutes at home; then a room outside: ONE thing of the home and two things she never saw.  Her hand is led to each in turn (three looks, ROUNDS times), and at the look after a touch its new word sounds (three words the home never says).  Then home again.
   Asked of a copy that leaves no trace, the lamp lit, one of the three taken for sure (lot .33):
      new    the new word of the home's thing is said: she takes that thing       (beside it in brackets: a word she never heard is said and she takes that same thing)
      old    the home's own three names, food moved there (life_home/doorway.py: called)
      food   nothing is said: she takes what feeds at home
   outside where it was taught | at the door (the very look at which she comes in) | after one look | after a minute | and in a third room with that thing and two others, never seen
   ARMS   as she is | place: the scene organ, whole (sc:MH, scene.py) | place, ear inside: her ear's own sheet of names (mouth/ear_memory.py, heeded HEED) is put away and called back with the rest | place, ear outside: the sheet belongs to no place | ear: the sheet alone, no scene organ
      python ../na_check/name_out.py LIVES DICE     from nursery, processor        env BIRTH ROUNDS HEED GIFTDIR (pair_three PAIRS=1 SHEETS=16 AWAKE=0 MET=1: the body of the joined child)"""
import os, sys, time, glob; ARG = sys.argv[1:]; os.environ.update(CPU='1', CUDA_VISIBLE_DEVICES='-1'); S_ = 'WORK/'; sys.path[:0] = ['fast9', '.', 'gates', 'body', 'night/live', '../na_check']; sys.argv = ['x', '-']; GIFT = bool(os.environ.get('GIFTDIR'))
if GIFT: import gift
import torch, plain_5 as J, infant2 as I, home_room as H, eye8, scene, importlib.util as U, numpy as np
torch.set_num_threads(int(os.environ.get('THREADS', 6))); torch.set_grad_enabled(False); t0 = time.time(); load = lambda name, path: (lambda q: (lambda m: (q.loader.exec_module(m), m)[1])(U.module_from_spec(q)))(U.spec_from_file_location(name, path)); Em, Ea = load('ear_memory', S_ + 'mouth/ear_memory.py'), load('speech_ear', S_ + 'nursery/body/ear.py')
N, SEED, ROUNDS, HEED, BIRTH, OP = int(ARG[0]), int(ARG[1]), int(os.environ.get('ROUNDS', 10)), float(os.environ.get('HEED', 5)), os.environ.get('BIRTH'), gift.OP if GIFT else 1901858568; ARMS = ['place', 'place, ear inside', 'place, ear outside', 'as she is', 'ear']; A_, n, S = len(ARMS), len(ARMS) * N, 3 * N; i = torch.arange(n)
Z = torch.load(S_ + 'maker/life_now.pt', map_location='cpu', weights_only=False); P = {k: v.float() for k, v in J.load([f'out/snap/one5_yIL892ADGHKNPRJm_{BIRTH}_u300.pt' if BIRTH else Z['brain']]).items()}; ev = lambda x: x[None].float()
if GIFT and os.environ.get('LETNUM'): pass
fit = lambda x, y: torch.cat([x, torch.zeros(*x.shape[:-1], y.shape[-1] - x.shape[-1])], -1) if x.shape != y.shape else x      # a memory from before the board gets an empty board
new_ = J.fresh(1, n, opts=OP); st = new_ if BIRTH else tuple(fit(x.float().repeat(1, n, *[1] * (x.dim() - 2)), y) for x, y in zip(Z['st'], new_)); felt = torch.zeros(n, 17) if BIRTH else Z['felt'].float().repeat(n, 1)
g = torch.Generator().manual_seed(SEED); w = H.Home(n, g, False); w.floor, w.harm = .2, 1.
if not BIRTH: w.role[:], w.o[:], w.mean[:], w.heard[:] = Z['role'], Z['o'], Z['mean'], torch.tensor(Z['heard'])
ear = Em.Ear(n); arm = i // N; ear.heeds[:] = HEED * ((arm == 1) | (arm == 2) | (arm == 4)); W12 = torch.tensor(np.stack([np.stack([Ea.shape(Ea.load(f)) @ Ea.MIX[:, :8] for f in sorted(glob.glob(S_ + f'nursery/body/ear/v2_w{k}_p*.wav'))]) for k in (2, 4, 5, 6, 7, 8, 9, 10, 11)]), dtype=torch.float32)      # nine words that are no names at home
def heard(word, who): kn = (w.heard > 0).float(); c = w.heard.sum(1).clamp(max=60).float()[:, None]; x = W12[word, who]; return 1.4 * torch.nn.functional.normalize(x - (20 * H.Home.M0 + c * (w.mean * kn[..., None]).sum(1) / kn.sum(1, keepdim=True).clamp(min=1)) / (20 + c), dim=1)      # as the ear of the home tells it, with the voices of that time
E_ = J.O1 + J.GV if GIFT else None; part = lambda s, q: tuple(x[:, :S] for x in s) + (q[None, :S].flatten(2),); SC = scene.Scene(part(st, ear.Q), {2: 'all', **({5: (E_, E_ + 8)} if GIFT else {})}); ON = torch.ones(1, S, SC.V); ON[:, arm[:S] != 1, -648:] = 0.      # the ear's sheet is of the place only in the arm 'ear inside'
def come(st, look, only=False):
    s = (SC.look_only if only else SC.enter)(part(st, ear.Q), ev(look[:S]), ON); return tuple(torch.cat([a.view(1, S, *b.shape[2:]), b[:, S:]], 1) for a, b in zip(s[:-1], st)), torch.cat([s[-1].view(S, 8, 81), ear.Q[S:]])
def beat(look, sto, lamp, snd, only=False):      # one look; only: a question, no trace of it stays
    global st
    s, Q = come(st, look, only); old = ear.Q; ear.Q = Q; lg, _, _, s2 = J.beat(P, ev(look), ev(sto), ev(lamp), ev(snd), ev(felt), s, OP); lg = ear.hear(lg.reshape(n, 4).clone(), look, felt, snd, lamp)
    if only: ear.Q = old
    else: st = s2; SC.keep(part(st, ear.Q))
    return lg
def home(looks):
    global felt
    for t in range(looks):
        w.sense(); look, sto, lamp, snd = w.look.float(), w.store.float(), w.lamp.float(), w.sound.float(); a = torch.multinomial(beat(look, sto, lamp, snd).softmax(1), 1, generator=g)[:, 0]; r, e, *_ = w.step(a); felt = J.felt_of(look, e, a, (w.savour if hasattr(w, 'savour') else r).float(), torch.ones(n)).float()
share = lambda lg, it: ((lg[:, :3].softmax(1) * it).sum(1).view(A_, N).mean(1), (it.gather(1, lg[:, :3].argmax(1)[:, None])[:, 0]).view(A_, N).mean(1)); T_ = {}
def ask_home(tag):
    q = lambda word=None, feed=None, name=None: (lambda w2: ([w2.__dict__.update({k: v.clone() if torch.is_tensor(v) else v for k, v in w.__dict__.items()}), setattr(w2, 'g', torch.Generator().manual_seed(5))], feed is not None and w2.do('feed', feed), name is not None and w2.do('call', name), w2.sense(), (w2, beat(w2.look.float(), w2.store.float(), torch.ones(n) if word is not None else w2.lamp.float(), heard(word, i % 9) if word is not None else w2.sound.float() * (name is not None), True)))[-1])(object.__new__(type(w)))
    a, b = q(word=WORD[:, 0]), q(word=WORD[:, 3]); it = lambda w2, k: (w2.o == k[:, None]).float(); T_[tag, 'new'] = share(a[1], it(a[0], KIN)); T_[tag, 'foreign'] = share(b[1], it(b[0], KIN)); o = [share(x[1], it(x[0], k)) for r in (1, 2) for k in [(w.role.argmin(1) + r) % 3] for x in [q(feed=k, name=k)]]; T_[tag, 'old'] = tuple((x + y) / 2 for x, y in zip(*o)); c = q(); T_[tag, 'food'] = share(c[1], it(c[0], w.role.argmin(1)))
def ask_room(tag, L, k=0):      # a room outside: L n 3 8, the first is the home's thing
    o = torch.rand(n, 3, generator=g).argsort(1); look = L[i[:, None], o]; T_[tag, 'new'], T_[tag, 'foreign'] = (share(beat(look, torch.full((n,), .5), torch.ones(n), heard(WORD[:, j], i % 9), True), (o == 0).float()) for j in (0, 3))
if BIRTH: home(64 * 48)
KIN = torch.randint(0, 3, (N,), generator=g).repeat(A_); WORD = torch.rand(N, 9, generator=g).argsort(1)[:, :4].repeat(A_, 1); rgb = torch.rand(400, 3, generator=torch.Generator().manual_seed(1)); lk, hl = eye8.look(rgb), eye8.look(torch.tensor(H.COL)); far = torch.cdist(lk, hl).amin(1); pool = [int(far.argmax())]
for _ in range(7): pool.append(int(torch.minimum(far, torch.cdist(lk, lk[pool]).amin(1)).argmax()))
oth = torch.rand(N, 8, generator=g).argsort(1)[:, :4].repeat(A_, 1); POOL = lk[pool]; OUT = torch.cat([w.base[i, KIN][:, None].float(), POOL[oth[:, :2]]], 1); THIRD = torch.cat([w.base[i, KIN][:, None].float(), POOL[oth[:, 2:]]], 1)      # what lies outside: the home's thing KIN and two strange ones ; a third room
home(64 * 3); ask_home('before'); back_ = []
for r in range(ROUNDS):
    for k in torch.rand(N, 3, generator=g).argsort(1).repeat(A_, 1).T:
        snd = torch.zeros(n, 8)
        for q_ in range(3):
            o = torch.rand(n, 3, generator=g).argsort(1); look = OUT[i[:, None], o]; beat(look, torch.full((n,), .5), torch.zeros(n), snd); back_.append(float(SC.go.mean())); at = (o == k[:, None]).float().argmax(1); felt = J.felt_of(look, at, at, torch.full((n,), .3), torch.ones(n)).float(); snd = heard(WORD[i, k], torch.randint(0, 9, (n,), generator=g))
ask_room('outside', OUT); ask_home('at the door'); home(1); go1 = float(SC.go.mean()); ask_home('one look'); home(63); ask_home('a minute'); ask_room('third room', THIRD)
f = lambda x: '%.2f' % float(x); print(time.strftime('%H:%M:%S'), f"{'birth ' + BIRTH + ', 48 minutes at home first' if BIRTH else 'the child of the home'}{', with the board of pairs' if GIFT else ''} | {N} lives an arm, dice {SEED}, each word said after {2 * ROUNDS} touches, the ear heeded {HEED:g} | how much of the home was called back at the first look home {go1:.2f}, a look outside {sum(back_) / len(back_):.3f} | leaning, one of three (in brackets: how often it is what she leans to most) | {time.time() - t0:.0f} s")
for what, tags in (('new', ('outside', 'at the door', 'one look', 'a minute', 'third room')), ('foreign', ('outside', 'at the door', 'one look', 'a minute', 'third room')), ('old', ('before', 'at the door', 'one look', 'a minute')), ('food', ('before', 'at the door', 'one look', 'a minute'))):
    for m, a in enumerate(ARMS): print(f'   {what:8s} {a:19s} ' + ' | '.join(f'{t} {f(T_[t, what][0][m])} ({f(T_[t, what][1][m])})' for t in tags), flush=True)
