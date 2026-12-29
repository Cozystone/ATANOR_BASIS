"""seat maker, 12-30, wall 4: the whole way in one piece, nothing skipped.  A picture of a real table -> what differs from the empty table is a thing -> the small eye makes eight numbers of each -> the child's brain, untouched, wishes for one of them or for none -> the hand that found out by its own flailing stretches there in the simulator's physics -> what it meets first feeds, harms or does nothing -> the brain feels that.
Rooms 8 and 9 of the child, in the exam form.  The things wear real pictures out of films the eye never saw, moving on or back by up to a second between looks; at every look they lie in new places and turned.
python room_body.py ROOMS LIVES DICE BRAINS(,) WAYS..      WAY = EYE+HAND[+wiped][+three][+ear:EAR][+cloth+(wood|bare|contrast|find:FILE)]     EYE: painted (the room's own codes) | an eye of eye.py | 'mean colour' | blind      HAND: sure (always lands where it wishes) | hand_1.pt | newborn      wiped: memory emptied at every look      three: the three things come from three films (else all out of one)      ear: the names are said by people never heard, and come in through that ear (else the room's own eight numbers a name)      cloth: every life has another cloth on its table, with flat pictures of things printed on it, and there is no empty table to compare with; what a thing is, is told by: wood = the old rule with the wood table in mind; bare = the old rule told this very cloth (ceiling); contrast = whatever stands out, three places; find:FILE = the eye the hand has taught (find.py)"""
import sys, os, time; ARG = sys.argv[1:]; HERE = os.path.dirname(os.path.abspath(__file__)).replace('\\', '/') + '/'; os.chdir(HERE + '../../nursery'); sys.path[:0] = ['fast9', '.', 'gates', 'body', HERE, HERE + '../eye', HERE + '../ear']; sys.argv = ['x', '-']
import torch, numpy as np, cv2, anyroom as Y, eye as Ey, arms as A, hand as Hd, find as Fd, eye8
if Y.DEV != 'cpu': torch.cuda.set_per_process_memory_fraction(2 / (torch.cuda.get_device_properties(0).total_memory / 2 ** 30))
I, J, DEV = Y.I, Y.J, Y.DEV; OP = 1901858568; ROOMS, N, DICE, B, WAYS = ARG[0], int(ARG[1]), int(ARG[2]), ARG[3].split(','), ARG[4:]; p = J.load([f'out/snap/{x}.pt' for x in B]); M = len(B); FILM = np.load(Ey.HERE + 'e2_pic.npy', mmap_mode='r'); LEN = np.load(Ey.HERE + 'e2_len.npy').astype(int); GOOD = np.where(LEN.min(1) >= 12)[0]
def crop(pic, b): c, r = (b[:2] + b[2:]) / 2, max(b[2] - b[0], b[3] - b[1]) * .55; q = cv2.getRectSubPix(pic, (int(2 * r) + 1,) * 2, (float(c[0]), float(c[1]))); return cv2.resize(q, (24, 24), interpolation=cv2.INTER_AREA if len(q) >= 24 else cv2.INTER_LINEAR)
class Sight:      # crops n x 24 x 24 x 3 -> n x 8
    def __init__(s, how):
        s.how = how
        if how.endswith('.pt'): s.net = Ey.Eye().to(DEV); s.net.load_state_dict(torch.load(Ey.HERE + how, weights_only=True)); s.net.eval()
        if 'born' in how: Q, Lq = Ey.films(Ey.LEARNT); m = torch.arange(Q.shape[2])[None, None] <= Lq[..., None]; y = Q[m]; y = y[torch.randperm(len(y), generator=torch.Generator().manual_seed(1))[:20000]]; s.net.train(); s.net.even.momentum = None; [s.net(Ey.pic(v)) for v in y.split(2000)]; s.net.eval()
    def __call__(s, x): x = torch.from_numpy(x); return eye8.look(((x.float().mean((1, 2)) + 1) / 255).to(DEV)).float() if s.how == 'mean colour' else s.net(Ey.pic(x)).float()
def bodied(k, eye, hand, three, what=None):
    sight = Sight(eye) if eye not in ('painted', 'blind') else None; know_hand = Hd.Hand()
    if hand.endswith('.pt'): know_hand.load_state_dict(torch.load(HERE + hand, weights_only=True))
    if what and what.startswith('find:'): finder = Fd.Find(); finder.load_state_dict(torch.load(HERE + what[5:], weights_only=True)); finder.eval()
    def boxes(X, i0, body, told):      # pictures -> for each, the patches it takes for things, left to right
        if what == 'wood': return [A.things(x, body.wood) for x in X]
        if what == 'bare': return [A.things(x, b) for x, b in zip(X, told)]
        if what == 'contrast': xy, v = Fd.peaks(Fd.contrast(X)); ok = torch.ones_like(v) > 0
        else: xy, v = Fd.centred(torch.cat([finder(torch.from_numpy(x)) for x in np.array_split(X, max(1, len(X) // 64))])); ok = v > 0      # as likely as not that the hand would meet something there
        return [b[np.argsort(b[:, 0] + b[:, 2])] for b in (Fd.box(q[o].numpy()) for q, o in zip(xy, ok))]
    class R(I.WORLDS[k]):
        def start(s):
            s.rng = np.random.default_rng(DICE * 7 + ord(k)); s.body = A.Arms(s.n, DICE, cloth=bool(what));
            if what: s.body.wood = A.Arms(1, 1).bare; far = np.full((1, 2), 9.); s.lap = [Fd.printed(s.rng, Fd.cloth(s.rng, FILM[:len(LEN)]), FILM[:len(LEN)], far)[0] for _ in range(s.n)]; s.told = [(s.body.lay(c), s.body.picture(np.full((3, 3), np.nan)).astype(np.int16))[1] for c in s.lap] if what == 'bare' else None; s.found = np.zeros(4)
            f = GOOD[s.rng.integers(len(GOOD), size=(s.n, 3))]; s.f3 = f if three else f[:, :1].repeat(3, 1); s.end = np.minimum(LEN[s.f3, np.arange(3)], 39); s.end = s.end if three else s.end.min(1, keepdims=True).repeat(3, 1); s.at = (s.rng.random((s.n, 3 if three else 1)) * (s.end[:, :3 if three else 1] + 1)).astype(int); s.at = s.at if three else s.at.repeat(3, 1); s.count = np.zeros((4, s.n)); super().start(); s.stay = torch.zeros_like(s.stay); s.tale = s.count
        def order(s):
            if what: return s.search()
            s.P = s.body.places(s.n); return (torch.tensor(Hd.spot(s.P)[..., 0], device=DEV).float() + 1000 * (s.know <= 0)).argsort(1)      # places from left to right; what is not there yet, last
        def search(s):      # where are the things?  -> which thing lies in which of the patches (a patch with nothing in it stands for one that is not seen)
            s.P = s.body.places(s.n); there = s.know.cpu().numpy() > 0; s.Q = s.P.copy(); s.Q[~there] = np.nan; S = Hd.spot(s.P); X = np.stack([(s.body.lay(s.lap[i]), s.body.picture(s.Q[i], [FILM[s.f3[i, j], j, s.at[i, j]] for j in range(3)]))[1] for i in range(s.n)]); s.B = np.zeros((s.n, 3, 4)); s.nb = np.zeros(s.n, int); s.C = np.zeros((s.n, 3, 24, 24, 3), np.uint8); s.near = np.full((s.n, 3), -1); out = np.zeros((s.n, 3), int)
            for i, b in enumerate(boxes(X, 0, s.body, s.told)):
                s.nb[i] = len(b); left = [0, 1, 2]
                for j in range(len(b)):
                    s.B[i, j] = b[j]; s.C[i, j] = crop(X[i], b[j]); d = np.array([np.linalg.norm(S[i, q] - (b[j][:2] + b[j][2:]) / 2) if there[i, q] and q in left else 1e9 for q in range(3)])
                    if d.min() < 15: s.near[i, j] = out[i, j] = d.argmin(); left.remove(d.argmin())
                left.sort(key=lambda q: -int(there[i, q]))      # taken from the end: those not there yet first
                for j in range(3):
                    if s.near[i, j] < 0: out[i, j] = left.pop()
            s.found += [there.sum(), (s.near >= 0).sum(), s.nb.sum(), s.n]; return torch.tensor(out, device=DEV)
        def sense(s):
            d = s.rng.integers(-4, 5, (s.n, 3)); d = d if three else d[:, :1].repeat(3, 1); x = np.abs(s.at + d); s.at = np.maximum(np.where(x > s.end, 2 * s.end - x, x), 0); super().sense(); C = s.C if what else np.zeros((s.n, 3, 24, 24, 3), np.uint8)
            if not what: s.Q = s.P.copy(); s.Q[s.know.cpu().numpy() <= 0] = np.nan; s.B = np.zeros((s.n, 3, 4)); s.nb = np.zeros(s.n, int)
            for i in range(0 if what else s.n):
                pic = s.body.picture(s.Q[i], [FILM[s.f3[i, j], j, s.at[i, j]] for j in range(3)]); b = A.things(pic, s.body.bare); s.nb[i] = len(b)
                for j in range(len(b)): s.B[i, j] = b[j]; C[i, j] = crop(pic, b[j])
            on = torch.tensor(np.arange(3)[None] < s.nb[:, None], device=DEV).float()[..., None]; s.C = C
            if eye == 'blind': s.look = torch.full_like(s.look, .35) * on
            elif sight: s.look = sight(C.reshape(-1, 24, 24, 3)).view(s.n, 3, 8) * on
        def eff(s, a):
            a_ = a.cpu().numpy(); i = np.arange(s.n); go = (a_ < 3) & (a_ < s.nb); best = s.best.cpu().numpy(); ask = s.probe.cpu().numpy(); o = s.o.cpu().numpy()
            if hand == 'sure': e = np.where(a_ < 3, a_, 3)
            else:
                g, sure = know_hand.reach(s.B[i, np.minimum(a_, 2)])[:2]; arm = np.where(go, sure.argmax(1), -1); goal = np.clip(g[i, np.maximum(arm, 0)], A.LO - .5, A.HI + .5); hit, _ = s.body.stretch(s.Q, arm, goal); e = np.where(hit >= 0, (o == hit[:, None]).argmax(1), 3)
            if what: want = s.near[i, np.minimum(a_, 2)]; hit_ = np.where(e < 3, o[i, np.minimum(e, 2)], -1); s.count += np.stack([go & (want >= 0) & (want == o[i, best]) & ask, ask, go, go & (hit_ == want)])
            else: s.count += np.stack([(a_ == best) & ask, ask, go, go & (e == a_)])
            return torch.tensor(e, device=DEV)
    return R
with torch.no_grad():
    print(time.strftime('%F %T'), 'lives', N, 'a brain, dice', DICE, '|', ' '.join(f'brain {i} {x}' for i, x in enumerate(B)), flush=True)
    for way in WAYS:
        w = way.split('+'); t = time.time(); line = []
        for k in ROOMS:
            old = I.WORLDS[k]; made = []; what = [x for x in w if x in ('wood', 'bare', 'contrast') or x.startswith('find:')]; assert bool(what) == ('cloth' in w); R = bodied(k, w[0], w[1], 'three' in w, what[0] if what else None); ear = [x[4:] for x in w if x.startswith('ear:')]
            if ear and k == '9': import room_hear as RH; R = RH.said_by_people(R, ear[0])
            class Kept(R):
                def start(s): super().start(); made.append(s)
            I.WORLDS[k] = Kept
            try: a = Y.lives(p, [(k, N)], OP, DICE, True, reset='wiped' in w, floors=(.2,))[k][0]
            finally: I.WORLDS[k] = old
            c = made[0].count.reshape(4, M, N).sum(2); made[0].body.see_.close(); line.append(f'room {k}: ' + ' '.join(f'brain {m} meets the right one {float(a[m]):.3f} (wished right {c[0, m] / c[1, m]:.3f}, hand lands where wished {c[3, m] / max(c[2, m], 1):.3f}, asked {int(c[1, m])})' for m in range(M)) + (f' | of the things there it finds {made[0].found[1] / made[0].found[0]:.3f}, of what it takes for things {made[0].found[1] / max(made[0].found[2], 1):.3f} are' if what else ''))
        print(f'{way:34s} | ' + ' | '.join(line) + f' | {time.time() - t:.0f} s', flush=True)
