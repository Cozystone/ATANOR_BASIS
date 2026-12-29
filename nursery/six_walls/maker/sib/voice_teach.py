"""seat maker, 12-30 06:10: a younger sibling who has grown up with real voices.
The child's names were nearly always the same eight numbers; people do not speak so.  Out of the very sounds it heard in a life, a mindless mean of the hearings knows the called thing .83 of the time; the child .47 (with a perfect ear .72).  So the ear is not what is missing but the habit of gathering rough hearings into one name.
Nobody else's brain, no text, no reward here: the teacher is the child's OWN OLD SELF.  Both live the same look; the old self hears the name as it did in its childhood (always the same numbers), the pupil hears a person say it (one_ear.py), another person every time.  The pupil is moved towards what its old self would have done.  (Form of nursery/sib/teach.py, control ctl1: everybody hears only its own old self; so everything else it can do is held where it was.)
Second lesson, the doorway: a walk of four visits, a room with names, some room of childhood, the FIRST ROOM AGAIN, a new room with names; the pupil's memory goes on through the doors, its old self has a memory for every place (fresh in a new room, on coming back as it was when it left).
TWINS: the same births, the same lessons, the same walks, but names as in childhood: only so may I say 'because of the voices'.
Voices to live with: 18 words, 100 people (Google Speech Commands v2, uncut); half of the words are made up: a new middle, drawn like the middles of the 18, and round it what differs between real sayings.  Exam words (17) and people (60) are never heard here.
voice1 (06:09, eight rounds, stopped): with the full roughness at once the pupil learnt to heed names LESS (4286 .42 -> .33).  So (06:20): first clear, then rough (CLEAR rounds until the roughness is full, as people speak to infants), and what is done at a call counts CALL times.
python voice_teach.py TAG ROUNDS DICE LR MINUTES      BIRTHS=4286,4284,4286,4284 TWINS=2,3 WALKS=192 LONG=1 NAMED=640 CLEAR=0 CALL=1 EVERY=8"""
import sys, os, time, json; ARG = sys.argv[1:]; S0 = 'WORK/'; os.chdir(S0 + 'nursery'); sys.path[:0] = ['fast9', '.']; sys.argv = ['x', '-']
from pathlib import Path
import numpy as np, torch, engine as E, plain_5 as J, anyroom as Y, infant2 as I, rt; from torch.nn import functional as F
torch.cuda.set_per_process_memory_fraction(3 / (torch.cuda.get_device_properties(0).total_memory / 2 ** 30)); DEV, A, K, D = I.DEV, I.A, I.K, I.D; OP = 1901858568
src = (Path('fast9') / 'learn.cu').read_text(); old = 'float k = expf(l[a] * sc - mx - logf(sm) - lp0[row]), ad = adv[row], kc = fminf(fmaxf(k, 1 - clip), 1 + clip)'; new = 'float k = clip < 0 ? 1.f : expf(l[a] * sc - mx - logf(sm) - lp0[row]), ad = adv[row], kc = clip < 0 ? k : fminf(fmaxf(k, 1 - clip), 1 + clip)'
assert src.count(old) == 1 and not E._four; E._four.append(rt.build(src.replace(old, new), ('-maxrregcount=160', '-DTK=4')))      # as in teach.py: the plain push towards a word that was said
TAG, UPS, DICE, LR, MINUTES = ARG[0], int(ARG[1]), int(ARG[2]), float(ARG[3]), float(ARG[4]); HERE = S0 + 'maker/sib/'; EV = lambda k, d: os.environ.get(k, d); BIRTHS = tuple(int(x) for x in EV('BIRTHS', '4286,4284,4286,4284').split(',')); OLD = (*[int(x) for x in EV('TWINS', '2,3').split(',') if x], -1, -1); M = len(BIRTHS); WALKS, LONG, CLEAR, CALL, EVERY = int(EV('WALKS', 192)), int(EV('LONG', 1)), int(EV('CLEAR', 0)), float(EV('CALL', 1)), int(EV('EVERY', 8)); EPO = 2; LOG = open(HERE + f'{TAG}.log', 'a', encoding='utf-8'); t0 = time.time()
def say(*x): s = ' '.join(map(str, x)); print(s, flush=True); LOG.write(s + '\n'); LOG.flush()
# ---- voices and films
q = np.load(S0 + 'maker/ear/voices_one.npz'); qe = lambda ex: q['ok'] & (np.isin(q['word'], q['exam_words']) & np.isin(q['who'], q['exam_people']) if ex else ~np.isin(q['word'], q['exam_words']) & ~np.isin(q['who'], q['exam_people']))
def table(ex):
    ok = qe(ex); rows = [np.where((q['word'] == w) & ok)[0] for w in np.unique(q['word'][ok])]; C = np.zeros((len(rows), max(map(len, rows)), 8), np.float32)
    for i, r in enumerate(rows): C[i, :len(r)] = q['z'][r]
    m = np.array([len(r) for r in rows]); mean = np.stack([C[i, :k].mean(0) for i, k in enumerate(m)]); return torch.from_numpy(C).to(DEV), torch.from_numpy(m).to(DEV), torch.from_numpy(mean).to(DEV)
VT = {False: table(False), True: table(True)}; mw = VT[False][2]; MU = mw.mean(0); LB = torch.linalg.cholesky(torch.cov(mw.T) + 1e-4 * torch.eye(8, device=DEV))
def film(tag): z = np.load(S0 + f'maker/eye/codes_{tag}_eye_t21.pt.npz'); l = z['l'].astype(int); g = np.where(l.min(1) >= (12 if tag == 'e2' else 6))[0]; return torch.from_numpy(z['z'][g].astype(np.float32)).to(DEV), torch.from_numpy(l[g]).to(DEV)
FT = {False: film('l2'), True: film('e2')}
class Voice(I.WORLDS['9']):      # the room with names; whose sound is a person's
    ALL, FULL = False, 1.      # ALL: exams, everybody hears people; FULL: how rough speech is by now, at most
    def start(s):
        super().start(); n, h = s.n, bool(s.hid); s.rough0, s.rough = s.rough.clone(), torch.zeros_like(s.rough); s.base0 = s.base.clone(); s.word = s.r(n, len(VT[h][1])).argsort(1)[:, :3]; s.made = s.r(n) < (0. if h else .5); s.mid = MU + torch.randn(n, 3, 8, generator=s.g, device=DEV) @ LB.T; s.rho = torch.where(s.r(n) < (0. if h else .25), s.r(n), torch.ones(n, device=DEV)); s.film = s.r(n) < (1. if h else .6); Z, L_ = FT[h]; f = s.ri(len(Z), n, 3); one = s.r(n) < (1. if h else .5); s.f3 = torch.where(one[:, None], f[:, :1], f); s.end = L_[s.f3, torch.arange(3, device=DEV)].clamp(max=Z.shape[2]) - 1; s.at = (s.r(n, 3) * (s.end + 1)).long(); s.clean = torch.zeros(n, 8, device=DEV)
    def sense(s):
        h = bool(s.hid); x = (s.at + s.ri(5, s.n, 3) - 2).abs(); s.at = torch.where(x > s.end, 2 * s.end - x, x).clamp(min=0); s.base = torch.where(s.film[:, None, None], FT[h][0][s.f3, torch.arange(3, device=DEV)[None], s.at], s.base0); super().sense(); on = s.sound.abs().sum(1) > 0; said = (s.names * s.sound[:, None]).sum(2).argmax(1); s.clean = s.sound.clone(); C, m, mean = VT[h]; pick = lambda w: C[w, (s.r(s.n) * m[w]).long()]
        w = s.word[s.i, said]; o = s.ri(len(m), s.n); mid = torch.where(s.made[:, None], s.mid[s.i, said], mean[w]); v = torch.where(s.made[:, None], F.normalize(s.mid[s.i, said] + pick(o) - mean[o], dim=1), pick(w)); v = F.normalize(mid + (s.rho * (1. if h else Voice.FULL))[:, None] * (v - mid), dim=1); was = F.normalize(s.names[s.i, said] + s.rough0[:, None] * torch.randn(s.n, 8, generator=s.g, device=DEV), dim=1); b = s.i // s.wide; mine = (b != OLD[0]) & (b != OLD[1]) | Voice.ALL; s.sound = 1.4 * torch.where(mine[:, None], v, was) * on[:, None]
I.WORLDS['µ'] = Voice; I.FLOOR['µ'] = .5
class Walk:      # room with names, some room of childhood, the first room again, a new room with names; one memory for the pupil all through
    second = 'y'
    def __init__(s, n, g, hid): a, b, c = (I.WORLDS[k](n, g, hid) for k in ('µ', Walk.second, 'µ')); s.n, s.g, s.t, s.seq = n, g, 0, [a, b, a, c]; s.floor, s.harm, s.wide, s.room = 0., 1., n, 'π'; s.alive = a.alive
    def sense(s):
        w = s.seq[s.t // 64]; k = s.t // 64
        for r in s.seq: r.floor, r.harm, r.wide = s.floor, s.harm, s.wide
        w.room = 'µ' if k != 1 else Walk.second
        if s.t % 64 == 0 and k:
            p = s.seq[k - 1]; w.store, w.alive = p.store.clone(), p.alive.clone()
            if hasattr(w, 'met'): w.met = torch.full_like(w.met, -1)
            if k == 2: turn = torch.rand(s.n, generator=s.g, device=DEV) < .5; w.role = torch.where(turn[:, None], (w.role + 1 + torch.randint(0, 2, (s.n, 1), generator=s.g, device=DEV)) % 3, w.role)      # it may have changed while nobody was there
        w.sense(); w.lived = w.alive; f = lambda x, z: x.float() if torch.is_tensor(x) else torch.zeros(*z, device=DEV); s.look, s.store, s.lamp, s.sound, s.alive = w.look, w.store, f(w.lamp, (s.n,)), f(w.sound, (s.n, 8)), w.alive; s.clean = w.clean if hasattr(w, 'clean') else s.sound
    def step(s, a): w = s.seq[s.t // 64]; out = w.step(a); s.savour, s.alive, s.store = (w.savour if hasattr(w, 'savour') else out[0]), w.alive, w.store; s.t += 1; return out
I.WORLDS['π'] = Walk; I.FLOOR['π'] = .5
# ---- the old self says what it would have done
@torch.no_grad()
def word(p, X, st=None):
    m, T, n, _ = X.shape; st = J.fresh(m, n, opts=OP) if st is None else st; L_, V_, F_ = [], [], []
    for t in range(T): x = X[:, t]; lg, v, fo, st = J.beat(p, x[..., :24].view(m, n, K, D), x[..., 32], x[..., 33], x[..., 24:32], x[..., 34:], st, OP); L_.append(lg.log_softmax(2)); V_.append(v); F_.append(fo)
    return (torch.stack(L_, 1), torch.stack(V_, 1), torch.stack(F_, 1)), st
def word_walk(p, X):      # a memory for every place
    X = X.clone(); X[:, [64, 128, 192], :, 34:] = 0.; a, sa = word(p, X[:, :64]); b, _ = word(p, X[:, 64:128]); c, _ = word(p, X[:, 128:192], sa); d, _ = word(p, X[:, 192:]); return tuple(torch.cat(z, 1) for z in zip(a, b, c, d))
def study(th, opt, Ks, g, opts, lr, cuts, parts=4):
    for _ in range(EPO):
        qs = [torch.randperm(k[1].shape[2], generator=g, device=DEV).chunk(parts) for k in Ks]
        for j in range(parts):
            c = sum((k[6].index_select(2, q_[j]) & 1).sum((1, 2)).float() for k, q_ in zip(Ks, qs)); d = 0
            for k, q_, cu in zip(Ks, qs, cuts):
                for h in q_[j].chunk(cu): d = d + E.push(th, *[x.index_select(2, h) for x in k], opts, clip=-1., cnt=c)
            opt.step(th, d, lr)
def exams(p, u, seed=99502):
    pl = [(k, 512) for k in 'yIL892ADGHKNPRm']; r = Y.lives(p, pl, OP, seed, True, floors=(.2,)); Voice.ALL = True; v = Y.lives(p, [('µ', 2048)], OP, seed + 1, True, floors=(.2,))['µ'][0]; w = Y.lives(p, [('µ', 2048)], OP, seed + 1, True, floors=(.2,), reset=True)['µ'][0]; Voice.ALL = False
    for m, s in enumerate(BIRTHS): say(f"   {'twin, names as in childhood' if m in OLD else 'grown up with voices':28s} {s} u {u} | called by people never heard, words never heard: {float(v[m]):.3f} (memory wiped at every look {float(w[m]):.3f}) | childhood mean {float(torch.stack([r[k][0][m] for k, _ in pl]).mean()):.3f} | " + ' '.join(f'{k} {float(r[k][0][m]):.2f}' for k, _ in pl))
F0 = [f'out/snap/one5_yIL892ADGHKNPRJm_{s}_u300.pt' for s in BIRTHS]; th = E.load(F0); own = J.load(F0); opt = E.Adam(th); opts = torch.full((M,), OP, dtype=torch.int32, device=DEV); g = torch.Generator(device=DEV).manual_seed(DICE); torch.manual_seed(DICE); BASE = {'y': 48, 'I': 48, 'L': 64, 'A': 64, 'D': 32, 'G': 96, 'H': 128, 'K': 128, 'N': 128, 'P': 48, 'R': 48, 'J': 48, 'm': 96, '8': 32, '9': 64, '2': 64, 'µ': int(os.environ.get('NAMED', 640))}; SEQ = 'yIL892ADGHKNPRJm'
say(time.strftime('%Y-%m-%d %H:%M:%S'), 'START', ARG, 'births', BIRTHS, 'twins', OLD, '| words', len(VT[False][1]), 'to live with,', len(VT[True][1]), 'for exams | films', len(FT[False][0]), len(FT[True][0]))
with torch.no_grad(): exams(own, 0)
for u in range(1, UPS + 1):
    if (time.time() - t0) / 60 > MINUTES: say('time is up'); UPS = u - 1; break
    Ks, cuts, heed = [], [], {}; Walk.second = SEQ[(u * 7) % 16]; Voice.FULL = min(1., (u - .5) / CLEAR) if CLEAR else 1.
    for T_, pl in ((64, list(BASE.items())), *(((256, [('π', WALKS)]),) if WALKS else ()), *(((256, [('&', 256), ('@', 64)]),) if LONG and u % 4 == 2 else ())):
        with torch.no_grad():
            n = sum(c for _, c in pl); CL = [None] * T_; at, s_ = {}, 0
            for k, c in pl: at[k] = (s_, s_ + c); s_ += c
            floors = ((0.,), (.2,))[u % 2] if T_ == 64 else (.2,); names_ = [k for k, _ in pl if k in 'µπ']; ix_ = {k: (torch.arange(M, device=DEV)[:, None] * n + at[k][0] + torch.arange(at[k][1] - at[k][0], device=DEV)).flatten() for k in names_}
            def watch(t, ws, acts):
                c = torch.zeros(M * n, 8, device=DEV)
                for w in ws:
                    if w.room in names_: c[ix_[w.room]] = w.clean
                CL[t] = c.view(M, n, 8)
            Z = Y.lives(E.named(th), pl, OP, DICE * 100000 + u * 10 + (T_ > 64) + 2 * (pl[0][0] == '&'), act=True, floors=floors, rec=True, T=T_, watch=watch if names_ else None)[1]; X, a, LP, V, R, mk, _, hand, DT, FE = Z; X2 = X
            if names_: X2 = X.clone(); C_ = torch.stack(CL, 1); [X2[:, :, at[k][0]:at[k][1], 24:32].copy_(C_[:, :, at[k][0]:at[k][1]]) for k in names_]
            lt, vt, ft = word_walk(own, X2) if pl[0][0] == 'π' else word(own, X2)[0]; aT = torch.multinomial(lt.exp().reshape(-1, A), 1, generator=g)[:, 0].view(M, T_, n); al = (mk & 1).float(); same = lt.exp().gather(3, a.long()[..., None])[..., 0]
            for k, (b0, b1) in at.items():
                if k != 'π': heed[k] = ((same[:, :, b0:b1] * al[:, :, b0:b1]).sum((1, 2)) / al[:, :, b0:b1].sum((1, 2)).clamp(min=1)).tolist()
                else: [heed.__setitem__(f'π{v + 1}', ((same[:, v * 64:v * 64 + 64] * al[:, v * 64:v * 64 + 64]).sum((1, 2)) / al[:, v * 64:v * 64 + 64].sum((1, 2)).clamp(min=1)).tolist()) for v in range(4)]
            call = X[..., 33] > 0; b0, b1 = at.get('µ', (0, 0))
            if b1: cc = (call[:, :, b0:b1] & (X[:, :, b0:b1, 24:32].abs().sum(3) > 0)).float() * al[:, :, b0:b1]; heed['at a call'] = ((same[:, :, b0:b1] * cc).sum((1, 2)) / cc.sum((1, 2)).clamp(min=1)).tolist()
            last = torch.zeros(M, T_, n, E.XL, device=DEV); last[:, 1:] = X[:, :-1, :, :24]; last *= ((opts & E.AFTER) > 0).view(M, 1, 1, 1); EL, EW = E.gone(DT, opts); WT = torch.ones_like(LP)
            if CALL != 1 and names_:
                for k in names_: b_ = slice(*at[k]); WT[:, :, b_] += (CALL - 1) * ((X[:, :, b_, 33] > 0) & (X[:, :, b_, 24:32].abs().sum(3) > 0)).float()
            Ks.append((X, aT.to(torch.uint8), LP, WT, vt, ft.gather(3, aT[..., None])[..., 0] / 10, mk, hand, last, EL, EW)); cuts.append(max(1, n * T_ // 32768))
    with torch.no_grad(): study(th, opt, Ks, g, opts, LR * (1 if u <= .7 * UPS else .3), cuts)
    if u <= 2 or u % 4 == 0 or u == UPS: say(time.strftime('%H:%M:%S'), u, f'{(time.time() - t0) / u:.1f} s a round, card {torch.cuda.max_memory_allocated() / 2 ** 30:.1f} GB | how likely the old self finds what the pupil does {BIRTHS} twins {OLD[:-2]}, roughness up to {Voice.FULL:.2f}:', ' '.join(f"{k} {'/'.join('%.2f' % x for x in heed[k])}" for k in ('at a call', 'µ', 'π1', 'π2', 'π3', 'π4', '9', '8', 'K', 'N', 'm') if k in heed), '| broken', opt.bad.int().tolist())
    if u % EVERY == 0 or u == UPS:
        p = E.named(th); torch.save({f'{s}_{"twin" if m in OLD else "voice"}': {k: v[m].clone().cpu() for k, v in p.items()} for m, s in enumerate(BIRTHS)}, HERE + f'{TAG}_u{u}.pt')
        with torch.no_grad(): exams(p, u)
say(time.strftime('%H:%M:%S'), 'END', TAG)
