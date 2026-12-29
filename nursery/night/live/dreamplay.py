"""Does playing in dreams make a child quicker in real rooms it never saw?  (12-30 02:20, walls 1, 2 and 6)
Copies of one brain live rooms that nobody ever lived (dreamroom.py '?': the rule is drawn by lot for every life), learning as always from their own wholeness; the older self (of birth) keeps the childhood by its word.
Control: the same number of lives spent in the rooms of its childhood.   Exam: 43 kinds never lived by any of them (not C E S: gate 4; not z l: kept for the strict test), and childhood.
python night/live/dreamplay.py TAG UPDATES LIVES STEP DICE FILE     ARMS='play*4;child;play;half*4'"""
import sys, os, time; ARG = sys.argv[1:]; sys.path[:0] = ['fast9', '.', 'gates', 'body', 'night/live']; sys.argv = ['x', '-']
from pathlib import Path
import torch, anyroom as Y, rt, dreamroom
for x in os.environ.get('ROOMFILES', '').split(','): x and __import__(x)
torch.cuda.set_per_process_memory_fraction(float(os.environ.get('GB', 4)) / (torch.cuda.get_device_properties(0).total_memory / 2 ** 30)); E, J, I, DEV, A = Y.E, Y.J, Y.I, Y.DEV, Y.A
src = (Path('fast9') / 'learn.cu').read_text(); old = 'for (int c = 0; c < 4; c++) { G[c] = g * ((c == a) - p[c]); lg += l[c] * G[c]; }'; new = 'float q_[4] = {0, 0, 0, 0}; if (clip < 0) { unsigned pk = __float_as_uint(adv[row]); q_[0] = (pk & 1023) / 1023.f; q_[1] = (pk >> 10 & 1023) / 1023.f; q_[2] = (pk >> 20 & 1023) / 1023.f; q_[3] = fmaxf(0.f, 1.f - q_[0] - q_[1] - q_[2]); } for (int c = 0; c < 4; c++) { G[c] = clip < 0 ? w * (p[c] - q_[c]) : g * ((c == a) - p[c]); lg += l[c] * G[c]; }'
assert src.count(old) == 1 and not E._four; E._four.append(rt.build(src.replace(old, new), ('-maxrregcount=160', '-DTK=4')))
TAG, UPS, B, LR, DICE, FILE = ARG[0], int(ARG[1]), int(ARG[2]), float(ARG[3]), int(ARG[4]), ARG[5]; KEEP = int(os.environ.get('KEEP', 8)); OP = 1901858568; CHILD = 'yIL892ADGHKNPRJm'; ARMS = os.environ.get('ARMS', 'play*4;child;play;half*4').split(';'); M = len(ARMS); DR = os.environ.get('DREAM', '?'); NEWK = ''.join(k for k in sorted(I.WORLDS) if len(k) == 1 and k not in CHILD + 'CESzl~^d?_=' + DR); EP, PARTS = int(os.environ.get('EP', 2)), 4; ND = int(os.environ.get('ND', 512)); EVERY = int(os.environ.get('EVERY', 25)); SHEET = int(os.environ.get('EXAM', 515008))
W = f'night/live/{TAG}'; os.makedirs(W, exist_ok=True); torch.manual_seed(DICE); g = torch.Generator(device=DEV).manual_seed(DICE); opts = torch.full((M,), OP, dtype=torch.int32, device=DEV); th = E.load([FILE] * M); opt = E.Adam(th); older = th.clone(); lam = torch.tensor([float(a.split('*')[1].split('@')[0]) if '*' in a else 0. for a in ARMS], device=DEV); LRS = torch.tensor([float(a.split('@')[1]) if '@' in a else LR for a in ARMS], device=DEV)[:, None]; Dx = lam.nonzero()[:, 0]; kids = [(k, B // 16) for k in CHILD]; half = [(k, B // 32) for k in CHILD]
PLAN = [[(DR, B)] if a.startswith('play') else kids if a.startswith('child') else [(DR, B // 2)] + half for a in ARMS]
def word(p, X):
    m, T, n, _ = X.shape; st = J.fresh(m, n, opts=OP); L_, V_, F_ = [], [], []
    for t in range(T): x = X[:, t]; lg, v, fo, st = J.beat(p, x[..., :24].reshape(m, n, 3, 8), x[..., 32], x[..., 33], x[..., 24:32], x[..., 34:], st, OP); L_.append(lg.reshape(m, n, A).softmax(2)); V_.append(v.reshape(m, n)); F_.append(fo.reshape(m, n, A))
    return torch.stack(L_, 1), torch.stack(V_, 1), torch.stack(F_, 1)
def rest(X, a, DT, o): last = torch.zeros(*a.shape, E.XL, device=DEV); last[:, 1:] = X[:, :-1, :, :24]; last *= ((o & E.AFTER) > 0).view(-1, 1, 1, 1); return (last, *E.gone(DT, o))
def look(u):
    t0 = time.time(); p = E.named(th); r = {}; pl_ = [(k, 200) for k in CHILD] + [(k, 200) for k in NEWK] + [(DR, 1200)]; [r.update(Y.lives(p, pl_[i:i + 12], OP, SHEET + i, True, floors=(.2,))) for i in range(0, len(pl_), 12)]; o = torch.stack([r[k][0] for k in CHILD]); z = torch.stack([r[k][0] for k in NEWK]); look.b = look.b or (o, z); print(time.strftime('%m-%d %H:%M'), TAG, 'update', u, f'{time.time() - t0:.0f} s exam | broken {int(opt.bad.sum())}', flush=True)
    for m in range(M): d = z[:, m] - look.b[1][:, m]; w = d.argsort(); print(f'   {ARMS[m]:10s} childhood {o[:, m].mean():.3f} ({(o[:, m] - look.b[0][:, m]).mean():+.3f}) | never lived, {len(NEWK)} kinds: {z[:, m].mean():.3f} ({d.mean():+.4f}), better by .03 in {int((d > .03).sum())}, worse in {int((d < -.03).sum())}; most {" ".join("%s%+.2f" % (NEWK[i], d[i]) for i in w.flip(0)[:6])} least {" ".join("%s%+.2f" % (NEWK[i], d[i]) for i in w[:4])} | in dreams {float(r[DR][0][m]):.3f}', flush=True)
    torch.save((o.cpu(), z.cpu(), NEWK), f'{W}/x{u}.pt')
look.b = None
print(time.strftime('%Y-%m-%d %H:%M'), 'START', ARG, 'ARMS', ARMS, 'dream', DR, 'EP', EP, 'never lived', NEWK, flush=True)
with torch.no_grad():
    look(0); t0 = time.time()
    for u in range(1, UPS + 1):
        Zs = []; groups = []
        for m in range(M):
            if groups and PLAN[groups[-1][0]] == PLAN[m]: groups[-1].append(m)
            else: groups.append([m])
        for q_ in groups: Zs.append(Y.lives(E.named(th[q_[0]:q_[-1] + 1]), PLAN[q_[0]], OP, DICE * 100000 + u * 10 + q_[0], act=True, floors=(0., .2), rec=True)[1])
        X, a, lp, v, r, mk, _, hd, DT, s = [torch.cat(x) if x[0] is not None else None for x in zip(*Zs)]; del Zs; last, EL, EW = rest(X, a, DT, opts); adv = E.gae(r, v, mk, .95, .95, DT); m_ = (mk & 1).float(); s2 = lambda x: x.sum((1, 2), keepdim=True); mu = s2(adv * m_) / s2(m_); ad = (adv - mu) / ((s2((adv - mu) ** 2 * m_) / s2(m_)).sqrt() + 1e-6); Z = (X, a, lp, ad.contiguous(), (adv + v).contiguous(), s, mk, hd, last, EL, EW)
        if len(Dx) and (u - 1) % KEEP == 0: X_, a_, LP_, V_, R_, mk_, _, hd_, DT_, _ = Y.lives(E.named(th[Dx]), [(k, ND // 16) for k in CHILD], OP, DICE * 100000 + u * 10 + 9, act=True, floors=(0., .2), rec=True)[1]; q, vo, fo = word(E.named(older[Dx]), X_); q3 = (q[..., :3] * 1023).round().long(); pk = (q3[..., 0] | q3[..., 1] << 10 | q3[..., 2] << 20).to(torch.int32).view(torch.float32); Dm = (X_, a_, LP_, pk, vo, fo.gather(3, a_.long()[..., None])[..., 0] / 10, mk_, hd_, *rest(X_, a_, DT_, opts[Dx]))
        for _ in range(EP):
            hs = torch.randperm(ND, generator=g, device=DEV)[:256].chunk(PARTS)
            for j, q_ in enumerate(torch.randperm(B, generator=g, device=DEV).chunk(PARTS)):
                c = (mk.index_select(2, q_) & 1).sum((1, 2)).float(); d = sum(E.push(th, *[x.index_select(2, h) for x in Z], opts, cnt=c) for h in q_.chunk(max(1, B * 64 * M // PARTS // 32768)))
                if len(Dx): k = [x.index_select(2, hs[j]) for x in Dm]; d[Dx] += E.push(th[Dx], *k, opts[Dx], clip=-1., cnt=(k[6] & 1).sum((1, 2)).float().clamp(min=1) / lam[Dx])
                opt.step(th, d, LRS * (1 if u < .75 * UPS else .3))
        if u in (1, 3, 10): print(f'   {(time.time() - t0) / u:.1f} s an update', u, flush=True)
        if u % EVERY == 0 or u == UPS: print(f'   {(time.time() - t0) / u:.1f} s an update', flush=True); look(u); torch.save([{k_: x[m].clone().cpu() for k_, x in E.named(th).items()} for m in range(M)], f'{W}/u{u}.pt')
print('END', TAG, flush=True)
