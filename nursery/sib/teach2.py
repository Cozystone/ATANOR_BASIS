"""Siblings teach one another (12-29, the founder's thought: "형제들이 나눠서 넘었으면 ... 상호습득시켜볼수도").
Four births that each have holes of their own live in the rooms of their childhood; in every room the sibling who is best there sits beside, hears and feels exactly what the pupil hears and feels, and says at every look what it would have done.
The pupil acts by itself and is moved towards the sibling's word: choice, worth and foresight.  Where nobody is better, the teacher is the pupil's own self of before the lesson, so that nothing old is lost.  No food, no reward is used here.
Family: policy distillation (Rusu 2015), Actor-Mimic (Parisotto 2015), learning without forgetting (Li & Hoiem 2016), DAgger (Ross 2011).  Not new; new only for this child.
python sib/teach2.py TAG UPDATES DICE LR MAP.json      MAP: {"pupil": pattern with SEED, "teach": {room: file or "self"}, "lives": {room: lives}, "long": {room: lives of 256 looks}}   ONLYSELF=1: the control, everyone hears only its own old self"""
import sys, os, time, json; ARG = sys.argv[1:]; sys.path[:0] = ['fast9', '.']; sys.argv = ['x', '-']
from pathlib import Path
import torch, engine as E, plain_5 as J, anyroom as Y, infant2 as I, rt
DEV, A, K, D = I.DEV, I.A, I.K, I.D; OP = 1901858568; SEEDS = (4283, 4284, 4285, 4286); M = 4
src = (Path('fast9') / 'learn.cu').read_text(); old = 'float k = expf(l[a] * sc - mx - logf(sm) - lp0[row]), ad = adv[row], kc = fminf(fmaxf(k, 1 - clip), 1 + clip)'; new = 'float k = clip < 0 ? 1.f : expf(l[a] * sc - mx - logf(sm) - lp0[row]), ad = adv[row], kc = clip < 0 ? k : fminf(fmaxf(k, 1 - clip), 1 + clip)'
assert src.count(old) == 1 and not E._four; E._four.append(rt.build(src.replace(old, new), ('-maxrregcount=160', '-DTK=4')))      # clip below 0: the plain push towards a word that was said, not the clipped ratio
TAG, UPS, DICE, LR = ARG[0], int(ARG[1]), int(ARG[2]), float(ARG[3]); MAP = json.load(open(ARG[4])); SELF = bool(os.environ.get('ONLYSELF')); EPO = int(os.environ.get('EPO', 2)); LOG = open(f'sib/{TAG}.log', 'a')
def say(*x): s = ' '.join(map(str, x)); print(s, flush=True); LOG.write(s + '\n'); LOG.flush()
@torch.no_grad()
def word(p, X):
    """what brains p (m of them) would do, looking out of the pupil's eyes: X m T n 51 -> choice (log chances), worth, foresight of every act"""
    m, T, n, _ = X.shape; st = J.fresh(m, n, opts=OP); L_, V_, F_ = [], [], []
    for t in range(T): x = X[:, t]; lg, v, fo, st = J.beat(p, x[..., :24].view(m, n, K, D), x[..., 32], x[..., 33], x[..., 24:32], x[..., 34:], st, OP); L_.append(lg.log_softmax(2)); V_.append(v); F_.append(fo)
    return torch.stack(L_, 1), torch.stack(V_, 1), torch.stack(F_, 1)
def study(th, opt, Ks, g, opts, lr, cuts, parts=4):
    for _ in range(EPO):
        qs = [torch.randperm(k[1].shape[2], generator=g, device=DEV).chunk(parts) for k in Ks]
        for j in range(parts):
            c = sum((k[6].index_select(2, q[j]) & 1).sum((1, 2)).float() for k, q in zip(Ks, qs)); d = 0
            for k, q, cu in zip(Ks, qs, cuts):
                for h in q[j].chunk(cu): d = d + E.push(th, *[x.index_select(2, h) for x in k], opts, clip=-1., cnt=c)
            opt.step(th, d, lr)
F0 = [MAP['pupil'].replace('SEED', str(s)) for s in SEEDS]; th = E.load(F0); own = J.load(F0); opt = E.Adam(th); opts = torch.full((M,), OP, dtype=torch.int32, device=DEV); g = torch.Generator(device=DEV).manual_seed(DICE); torch.manual_seed(DICE)
TE = {k: v for k, v in MAP['teach'].items() if v != 'self' and not SELF}; HOLE = {k: torch.tensor(MAP.get('holes', {}).get(k, [1] * M), device=DEV).bool() for k in TE}; TE = {k: v for k, v in TE.items() if bool(HOLE[k].any())}; files = sorted(set(TE.values())); PT = {f: J.load([f]) for f in files}; t0 = time.time(); say(time.strftime('%Y-%m-%d %H:%M:%S'), 'START', ARG, 'only its own old self' if SELF else 'siblings', 'pushes a round', EPO * 4)
for u in range(1, UPS + 1):
    Ks, cuts, heed = [], [], {}
    for T_, pl in ((64, list(MAP['lives'].items())), (256, list(MAP['long'].items()))):
        if not pl or (T_ == 256 and u % int(os.environ.get('LONGEVERY', 4)) != 2): continue      # long unbroken lives every fourth round
        with torch.no_grad():
            Z = Y.lives(E.named(th), pl, OP, DICE * 100000 + u * 10 + (T_ > 64), act=True, floors=((0.,), (.2,))[u % 2] if T_ == 64 else (0., .2), rec=True, T=T_)[1]; X, a, LP, V, R, mk, _, hand, DT, FE = Z; n = a.shape[2]; lt, vt, ft = torch.zeros(M, T_, n, A, device=DEV), torch.zeros(M, T_, n, device=DEV), torch.zeros(M, T_, n, A, device=DEV); at, s = {}, 0
            for k, c in pl: at[k] = (s, s + c); s += c
            mine = [k for k, _ in pl if k not in TE or not bool(HOLE[k].all())]; ix = torch.cat([torch.arange(*at[k]) for k in mine]).to(DEV) if mine else None
            if mine: l_, v_, f_ = word(own, X.index_select(2, ix)); lt[:, :, ix], vt[:, :, ix], ft[:, :, ix] = l_, v_, f_
            for f in files:
                ks = [k for k, _ in pl if TE.get(k) == f]
                if not ks: continue
                ix = torch.cat([torch.arange(*at[k]) for k in ks]).to(DEV); q = X.index_select(2, ix); c = len(ix); l_, v_, f_ = word(PT[f], q.permute(1, 0, 2, 3).reshape(1, T_, M * c, -1)); un = lambda x: x.view(T_, M, c, *x.shape[3:]).transpose(0, 1); hm = torch.cat([HOLE[k][:, None].expand(M, at[k][1] - at[k][0]) for k in ks], 1)[:, None]; put = lambda all_, x_: all_.index_copy_(2, ix, torch.where(hm.view(M, 1, c, *[1] * (all_.dim() - 3)), un(x_), all_[:, :, ix])); put(lt, l_), put(vt, v_), put(ft, f_)
            aT = torch.multinomial(lt.exp().reshape(-1, A), 1, generator=g)[:, 0].view(M, T_, n); al = (mk & 1).float(); same = lt.exp().gather(3, a.long()[..., None])[..., 0]
            for k, (b0, b1) in at.items(): heed[k] = ((same[:, :, b0:b1] * al[:, :, b0:b1]).sum((1, 2)) / al[:, :, b0:b1].sum((1, 2)).clamp(min=1)).tolist()
            last = torch.zeros(M, T_, n, E.XL, device=DEV); last[:, 1:] = X[:, :-1, :, :24]; last *= ((opts & E.AFTER) > 0).view(M, 1, 1, 1); EL, EW = E.gone(DT, opts)
            Ks.append((X, aT.to(torch.uint8), LP, torch.ones_like(LP), vt, ft.gather(3, aT[..., None])[..., 0] / 10, mk, hand, last, EL, EW)); cuts.append(max(1, n * T_ // 32768))
    with torch.no_grad(): study(th, opt, Ks, g, opts, LR * (1 if u <= .7 * UPS else .3), cuts)
    if u <= 3 or u % 5 == 0 or u == UPS: say(time.strftime('%H:%M:%S'), u, f'{(time.time() - t0) / u:.1f} s a round | how likely the teacher finds what the pupil does (4283 4284 4285 4286):', ' '.join(f"{k} {'/'.join('%.2f' % x for x in heed[k])}" for k in heed), '| broken', opt.bad.int().tolist())
    if u % int(os.environ.get('EVERY', 20)) == 0 or u == UPS:
        p = E.named(th); [torch.save({k: v[m].clone().cpu() for k, v in p.items()}, f'out/snap/{TAG}_yIL892ADGHKNPRJm_{s}_u{u}.pt') for m, s in enumerate(SEEDS)]; pl = [(k, 512) for k in 'yIL892ADGHKNPRm']
        with torch.no_grad(): r = Y.lives(p, pl, OP, 99502, True, floors=(.2,))
        for m, s in enumerate(SEEDS): say('   ', s, 'u', u, ' '.join(f'{k} {float(r[k][0][m]):.2f}' for k, _ in pl))
say(time.strftime('%H:%M:%S'), 'END', TAG)
