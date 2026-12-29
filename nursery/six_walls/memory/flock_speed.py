"""Uncut lives whose links change while they live, with links that forget less (12-30 02:15, wall 1).  All copies in one process (flock.py), learning on the card meanwhile; nothing lived is kept beyond the last minutes.
A part = PART looks (an eighth of a day of 51,200).  python night/live/flock_life.py TAG PARTS DICE FILE      ARMS='c7/.5/2e-5/plain;c7/0/2e-5/dreamR*4;..'  one arm a copy:  KINDS new kinds in the order met, PER parts each / share of the day in rooms of childhood / step / how the links are kept, words joined by +
  plain        one layer of links, every push stays
  chain        three layers behind one another (Benna & Fusi 2016): what is lived pushes the first, which leans on the second, which leans on the third; CHAIN=tau1,C2,tau2,C3 in pushes
  sieve        every evening each link keeps only as much of its way as is beyond what chance would have moved it (sum of the parts against the sum of their squares, James-Stein)
  dreamR*x     in every push it also hears what its older self would do in rooms of a dream (dreamroom.py: nobody ever lived them), with weight x; the older self is that of last evening
  dreamK*x     the same in the true rooms of its childhood: the ceiling of a perfect dream       ..@birth: the older self stays that of birth
  sure         (12-30, seat of memory, wall 6; this file is a copy of flock_life.py with these words added) every link finds its own speed while living: it moves only as far as its own last hours of pushes agreed with one another; step = the Adam rate it stands in for.  SURE=hours window in pushes
  cell         every CELL finds its own speed: how far its pushes agreed with those of the last hours, over how much they shook what the child knew; summed over its whole life and carried from kind to kind (cells.py); the whole brain is shaken as much as with even speeds
  cellR        the same, the found speeds wiped at the door of every new kind (the twin)      even   the same with all cells alike (what the first two start from)
  sureF        the same, and less the more the link meant to the rooms of childhood      kept*  carries a slow mark of which links have served new learning (see learn)
Read: exam with an empty memory in the same never-seen rooms (sheet EXAM); day 0 must agree between copies."""
import sys, os, time, subprocess, re; ARG = sys.argv[1:]; sys.path[:0] = ['fast9', '.', 'gates', 'body', 'night/live']; sys.argv = ['x', '-']
from pathlib import Path
import torch, numpy as np, anyroom as Y, rt, dreamroom
for x in os.environ.get('ROOMFILES', '').split(','): x and __import__(x)
from multiprocessing.connection import Listener
torch.cuda.set_per_process_memory_fraction(float(os.environ.get('GB', 4)) / (torch.cuda.get_device_properties(0).total_memory / 2 ** 30)); E, J, I, DEV, A = Y.E, Y.J, Y.I, Y.DEV, Y.A
src = (Path('fast9') / 'learn.cu').read_text(); old = 'for (int c = 0; c < 4; c++) { G[c] = g * ((c == a) - p[c]); lg += l[c] * G[c]; }'; new = 'float q_[4] = {0, 0, 0, 0}; if (clip < 0) { unsigned pk = __float_as_uint(adv[row]); q_[0] = (pk & 1023) / 1023.f; q_[1] = (pk >> 10 & 1023) / 1023.f; q_[2] = (pk >> 20 & 1023) / 1023.f; q_[3] = fmaxf(0.f, 1.f - q_[0] - q_[1] - q_[2]); } for (int c = 0; c < 4; c++) { G[c] = clip < 0 ? w * (p[c] - q_[c]) : g * ((c == a) - p[c]); lg += l[c] * G[c]; }'
assert src.count(old) == 1 and not E._four; E._four.append(rt.build(src.replace(old, new), ('-maxrregcount=160', '-DTK=4')))      # clip below 0: pulled towards the whole opinion of the older self (its chances of the four acts, packed ten bits each into adv), not towards single acts drawn from it: no noise where the two agree
TAG, PARTS, DICE, FILE = ARG[0], int(ARG[1]), int(ARG[2]), ARG[3]; PART, SPAN, WARM, LEN, EP = int(os.environ.get('PART', 6144)), 512, 256, 256, int(os.environ.get('EP', 4)); PER = int(os.environ.get('PER', 16)); SHEET = int(os.environ.get('EXAM', 515006)); OP = 1901858568; CHILD = 'yIL892ADGHKNPRJm'; EVEN = int(os.environ.get('EVEN', 8)); ND, NB = int(os.environ.get('ND', 128)), int(os.environ.get('NB', 16))
ARMS = os.environ['ARMS'].split(';'); M = len(ARMS); KINDS, OLD, LR, RULE = zip(*[x.split('/') for x in ARMS]); NEW = sorted(set(''.join(KINDS)) - {'-'}); assert not set(NEW) & set('CES' + CHILD); LR = torch.tensor([float(x) for x in LR], device=DEV)[:, None]; has = lambda w: torch.tensor([w in r for r in RULE], device=DEV); many = lambda w: torch.tensor([float((re.search(w + r'\*([\d.]+)', r) or [0, 1])[1]) if w in r else 0. for r in RULE], device=DEV)
f = lambda x: ' '.join('%.2f' % float(v) for v in x); W = f'../memory_seat/{TAG}'; os.makedirs(W, exist_ok=True); torch.manual_seed(DICE); g = torch.Generator(device=DEV).manual_seed(DICE); opts = torch.full((M,), OP, dtype=torch.int32, device=DEV); FILES = FILE.split(','); WHO = [m * len(FILES) // M for m in range(M)]; th = E.load([FILES[w] for w in WHO]); opt = E.Adam(th); hand = 0 | 1 << 2 | 2 << 4 | 3 << 6
T1, C2, T2, C3 = [float(x) for x in os.environ.get('CHAIN', '200,4,3200,8').split(',')]; chain = has('chain').float()[:, None]; U2, U3 = th.clone(), th.clone(); sieve = has('sieve'); W0, SA, SB, LAST = th.clone(), torch.zeros_like(th), torch.zeros_like(th), th.clone(); lam = many('dreamR') + many('dreamK'); Dk, Dr = has('dreamK').nonzero()[:, 0], has('dreamR').nonzero()[:, 0]; Dx = torch.cat([Dk, Dr]); SW = float(os.environ.get('SURE', '100')); sureF = has('sureF'); sure = has('sure') & ~sureF; mine = has('sure'); MP = torch.load('../memory_seat/signal_map.pt'); FO = MP['old']['sq'].to(DEV); FE_ = FO[FO > 0].mean() * .01; own_v = FO.expand_as(th).clone() / 4; used_ = (FO > 0).float(); sm, sv, sw = torch.zeros_like(th), torch.zeros_like(th), [0., 0.]; LR0 = LR.clone(); KF = float(os.environ.get('KF', '6.6e-3')); isC, isR = has('cell'), has('cellR'); isE = has('even'); own3 = isC | isE; mine = mine | own3
LRm = torch.where(mine[:, None], LR0, torch.zeros_like(LR0)); LR = torch.where(mine[:, None], torch.zeros_like(LR0), LR0); Q2 = torch.load('../memory_seat/signal_map2.pt'); F2 = Q2['F'].to(DEV); a_ = (F2 > 0) / (F2 + Q2['eps']); row = torch.load('../memory_seat/shapes.pt')['row'].to(DEV); nr = int(row.max()) + 1; rs = lambda x: torch.zeros(len(x), nr, device=DEV).index_add_(1, row, x); w_r = rs(((a_ * F2) ** 2 / 4)[None])[0]; Ag, Sh = torch.zeros(M, nr, device=DEV), torch.zeros(M, nr, device=DEV); m1, mw = torch.zeros_like(th), [0.]; N0 = 10.
def speeds(): ab = (Ag.sum(1, keepdim=True) / Sh.sum(1, keepdim=True).clamp(min=1e-30)).clamp(min=1e-6); W = (Sh + N0 * w_r).clamp(min=1e-20); r = ((Ag + N0 * ab * w_r) / W).clamp(min=0); return r / ((r ** 2 * W).sum(1, keepdim=True) / W.sum(1, keepdim=True)).sqrt().clamp(min=1e-30)
older = th.clone(); follow = (~has('@birth')).float()[:, None]
@torch.no_grad()
def exam(n=150, nn=1000, sheet=None, reset=False): a = [Y.lives(E.named(th[m:m + 1]), [(k, n) for k in CHILD] + [(k, nn) for k in NEW], OP, sheet or SHEET, True, reset=reset, floors=(.2,)) for m in range(M)]; return torch.stack([torch.cat([x[k][0] for x in a]) for k in CHILD]), {k: torch.cat([x[k][0] for x in a]) for k in NEW}
@torch.no_grad()
def word(p, X):      # what brains p would do, looking out of the dreamer's eyes
    m, T, n, _ = X.shape; st = J.fresh(m, n, opts=OP); L_, V_, F_ = [], [], []
    for t in range(T): x = X[:, t]; lg, v, fo, st = J.beat(p, x[..., :24].reshape(m, n, 3, 8), x[..., 32], x[..., 33], x[..., 24:32], x[..., 34:], st, OP); L_.append(lg.reshape(m, n, A).softmax(2)); V_.append(v.reshape(m, n)); F_.append(fo.reshape(m, n, A))
    return torch.stack(L_, 1), torch.stack(V_, 1), torch.stack(F_, 1)
@torch.no_grad()
def dream(seed):      # rooms nobody lived; the dreamer acts, the older self says what it would have done
    out = []
    for ix, pl in ((Dk, [(k, ND // 16) for k in CHILD]), (Dr, [('~', ND)])):
        if not len(ix): continue
        X, a, LP, V, R, mk, _, hd, DT, FE = Y.lives(E.named(th[ix]), pl, OP, seed, act=True, floors=(0., .2), rec=True)[1]; q, v, fo = word(E.named(older[ix]), X); q3 = (q[..., :3] * 1023).round().long(); pk = (q3[..., 0] | q3[..., 1] << 10 | q3[..., 2] << 20).to(torch.int32).view(torch.float32); last = torch.zeros(*a.shape, E.XL, device=DEV); last[:, 1:] = X[:, :-1, :, :24]; last *= ((opts[ix] & E.AFTER) > 0).view(-1, 1, 1, 1); EL, EW = E.gone(DT, opts[ix]); out.append((X, a, LP, pk, v, fo.gather(3, a.long()[..., None])[..., 0] / 10, mk, hd, last, EL, EW))
    return [torch.cat(x) for x in zip(*out)] if out else None
@torch.no_grad()
def learn(L, Dm):
    n = (L.shape[1] - WARM) // LEN; at = (torch.arange(n) * LEN)[:, None] + torch.arange(WARM + LEN); q = torch.from_numpy(L)[:, at].transpose(1, 2).to(DEV); X, a, r, s, lp, v = q[..., :51].contiguous(), q[..., 51].to(torch.uint8).contiguous(), q[..., 52].contiguous(), q[..., 53].contiguous(), q[..., 54].contiguous(), q[..., 58].contiguous(); mk = torch.ones_like(a, memory_format=torch.contiguous_format); mk[:, :WARM] = 0; one = torch.ones_like(r); r[:, -1] = v[:, -1] / 10
    adv = E.gae(r, v, mk, .95, .95, one); m_ = (mk & 1).float(); s2 = lambda x: x.sum((1, 2), keepdim=True); mu = s2(adv * m_) / s2(m_); ad = (adv - mu) / ((s2((adv - mu) ** 2 * m_) / s2(m_)).sqrt() + 1e-6); last = torch.zeros(*a.shape, E.XL, device=DEV); last[:, 1:] = X[:, :-1, :, :24]; last *= ((opts & E.AFTER) > 0).view(M, 1, 1, 1); EL, EW = E.gone(one, opts); Z = (X, a, lp, ad.contiguous(), (adv + v).contiguous(), s, mk, torch.full_like(a, hand), last, EL, EW)
    if mine.any():      # how far every link's last pushes agreed: their mean squared, less what chance alone would leave, over their mean square (0..1); looked up before the present minutes are counted
        w1, w2 = sw; gate = ((sm / w1) ** 2 - sv / w1 * (w2 / w1 ** 2)).clamp(min=0) / (sv / w1 + 1e-30) if w1 > 0 else torch.zeros_like(th); sway = torch.where(sureF[:, None], KF / (FO + FE_), used_ / (own_v + 1e-12).sqrt()) * gate * LRm; sway = torch.where(own3[:, None], LRm / EP * a_ * torch.where(isC[:, None], speeds()[:, row], torch.ones_like(th)), sway)
    for e_ in range(EP):
        for q_ in torch.randperm(n, generator=g, device=DEV).chunk(min(2, n)):
            d = E.push(th, *[x.index_select(2, q_) for x in Z], opts, cnt=(mk.index_select(2, q_) & 1).sum((1, 2)).float())
            if Dm is not None: h = torch.randint(0, ND, (NB,), generator=g, device=DEV); k = [x.index_select(2, h) for x in Dm]; d[Dx] += E.push(th[Dx], *k, opts[Dx], clip=-1., cnt=(k[6] & 1).sum((1, 2)).float().clamp(min=1) / lam[Dx])
            if mine.any():
                dd = torch.where(d.isfinite(), d, torch.zeros_like(d)); dd = dd * (20. / (dd.square().sum(1, keepdim=True).sqrt() + 1e-6)).clamp(max=1.); th.sub_(sway * dd)
                if e_ == 0:
                    if mw[0] > 0: Ag.add_(rs(a_ * dd * m1 / mw[0])); Sh.add_(rs(a_ ** 2 * dd * dd * F2))
                    m1.lerp_(dd, .03); mw[0] = .97 * mw[0] + .03
                if e_ == 0: b = 1 - 1 / SW; sm.lerp_(dd, 1 - b); sv.lerp_(dd * dd, 1 - b); own_v.lerp_(dd * dd, 5e-4); sw[0] = b * sw[0] + 1 - b; sw[1] = b * b * sw[1] + (1 - b) ** 2
            opt.step(th, d, LR); f1 = chain * (th - U2) / T1; f2 = chain * (U2 - U3) / T2; th.sub_(f1); U2.add_(f1 / C2 - f2); U3.add_(f2 / C3)
def plan(d):      # the visits of part d: a letter for every copy at every visit
    V = PART // 64; rg = torch.Generator().manual_seed(DICE * 100000 + d); child = [CHILD[(j + d * 5) % 16] for j in range(V)]; o = torch.randperm(V, generator=rg).tolist(); u = torch.rand(V, generator=rg).tolist(); new_ = [KINDS[m][min((d - 1) // PER, len(KINDS[m]) - 1)] for m in range(M)]; return [''.join(child[j] if new_[m] == '-' or (i + .5) / V < float(OLD[m]) else new_[m] for m in range(M)) for i, j in [(i, o[i]) for i in torch.randperm(V, generator=rg).tolist()]]
brain = lambda: {k: v.contiguous().numpy() for k, v in E.named(th.cpu()).items()}
pipe = rf'\\.\pipe\{TAG}_{os.getpid()}'; hear = Listener(pipe, family='AF_PIPE'); ps = subprocess.Popen([sys.executable, 'night/live/flock.py', pipe, str(M), str(DICE), os.environ.get('THREADS', '4')]); C = hear.accept(); assert C.recv() == 'up'
SEE, EVE = [int(x) for x in os.environ.get('SEE', '1,2,4').split(',') if x], int(os.environ.get('EVE', 8)); base = None
def tell(d, more=''):
    o, z = exam(); dn = o - base[0] if base else None; print(time.strftime('%m-%d %H:%M'), TAG, 'part', d, more, '| broken', int(opt.bad.sum()), flush=True)
    for m in range(M): print(f'   {ARMS[m]:34s} childhood {o[:, m].mean():.3f}', '' if dn is None else f'({dn[:, m].mean():+.3f}) worst {" ".join("%s%+.2f" % (CHILD[i], dn[i, m]) for i in dn[:, m].argsort()[:3])}', '|', ' '.join(f'{k} {float(z[k][m]):.3f}' for k in NEW), flush=True)
    torch.save((o.cpu(), {k: v.cpu() for k, v in z.items()}), f'{W}/x{d}.pt'); return o, z
print(time.strftime('%Y-%m-%d %H:%M'), 'START', ARG, 'PER', PER, 'PART', PART, 'EP', EP, 'CHAIN', T1, C2, T2, C3, 'ND', ND, 'NB', NB, 'sheet', SHEET, 'files', FILES, flush=True); base = tell(0); assert all(float((base[0][:, m] - base[0][:, WHO.index(WHO[m])]).abs().max()) < 1e-6 for m in range(M)), 'the copies of one brain are not alike on day 0: the exam is broken'
tail = None; S, V = PART // SPAN, SPAN // 64
for d in range(1, PARTS + 1):
    if (d - 1) % PER == 0: Ag[isR] = 0; Sh[isR] = 0      # the twin forgets what it found at the door of every new kind
    t0 = time.time(); P = plan(d); right, asked, fed, busy, slept = torch.zeros(M, 2), torch.zeros(M, 2), np.zeros(M), 0., 0.; Dm = dream(DICE * 10000 + d) if len(Dx) else None; slept = time.time() - t0
    for i in range(S):
        if i == 0: C.send((brain(), P[:V]))
        L, y = C.recv()
        if i + 1 < S: C.send((brain(), P[(i + 1) * V:(i + 2) * V]))      # the next minutes are lived while these are learnt from
        fed += y; o_ = np.isin(L[..., 55].astype(int), [ord(c) for c in CHILD])
        for j, w in enumerate((~o_, o_)): right[:, j] += torch.from_numpy((L[..., 56] * L[..., 57] * w).sum(1)); asked[:, j] += torch.from_numpy((L[..., 57] * w).sum(1))
        t1 = time.time(); learn(L if tail is None else np.concatenate([tail, L], 1), Dm); tail = L[:, -WARM:].copy(); busy += time.time() - t1
    way = th - LAST; SA += way; SB += way ** 2; LAST.copy_(th)
    if d % EVEN == 0:      # evening
        keep = (W0 + SA * (1 - SB / (SA ** 2).clamp(min=1e-20)).clamp(min=0))[sieve]; th[sieve] = keep; LAST.copy_(th); older.lerp_(th, follow)
    torch.save(dict(part=d, th=th.cpu(), U2=U2.cpu(), U3=U3.cpu(), arms=ARMS), f'{W}/now.part'); os.replace(f'{W}/now.part', f'{W}/now.pt')
    if d % EVE == 0 or (d - 1) % PER + 1 in SEE: tell(d, f'| while living, right in the new {f(right[:, 0] / asked[:, 0].clamp(min=1))} in the old {f(right[:, 1] / asked[:, 1].clamp(min=1))} | fed {f(fed / PART)} | {time.time() - t0:.0f} s, learning {busy:.0f} s, dreaming {slept:.0f} s'); torch.save([{k_: v[m].clone().cpu() for k_, v in E.named(th).items()} for m in range(M)], f'{W}/d{d}.pt')
C.send(None); ps.wait(); print('END', TAG, flush=True)
