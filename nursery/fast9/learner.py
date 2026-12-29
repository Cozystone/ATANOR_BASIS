"""One child's links changing while it lives (12-30 02:40, wall 1): the learning of night/live/flock_life.py for a single life, to be carried by a home (parent/home2.py).
Holds only the last minutes it lived.  learn(): the way of its own wholeness over them, and beside it what its older self would do in rooms of a dream that nobody ever lived (dreamroom.py '~').  evening(): the older self becomes that of today; the brain of the day is kept; an exam on never-seen rooms of its childhood says how the old things stand, and if they fell too far it goes back to the evening before and stops learning."""
import os, time; from pathlib import Path
import torch, anyroom as Y, rt, dreamroom
E, J, I, DEV, A = Y.E, Y.J, Y.I, Y.DEV, Y.A; OP = 1901858568; CHILD = 'yIL892ADGHKNPRJm'; WARM, LEN, EP, ND, NB = 256, 256, 4, 128, 16; HAND = 0 | 1 << 2 | 2 << 4 | 3 << 6
if not E._four:
    src = (Path('fast9') / 'learn.cu').read_text(); old = 'for (int c = 0; c < 4; c++) { G[c] = g * ((c == a) - p[c]); lg += l[c] * G[c]; }'; new = 'float q_[4] = {0, 0, 0, 0}; if (clip < 0) { unsigned pk = __float_as_uint(adv[row]); q_[0] = (pk & 1023) / 1023.f; q_[1] = (pk >> 10 & 1023) / 1023.f; q_[2] = (pk >> 20 & 1023) / 1023.f; q_[3] = fmaxf(0.f, 1.f - q_[0] - q_[1] - q_[2]); } for (int c = 0; c < 4; c++) { G[c] = clip < 0 ? w * (p[c] - q_[c]) : g * ((c == a) - p[c]); lg += l[c] * G[c]; }'
    assert src.count(old) == 1; E._four.append(rt.build(src.replace(old, new), ('-maxrregcount=160', '-DTK=4')))
class Learner:
    @torch.no_grad()
    def __init__(s, file, step, lam):
        s.th = E.load([file]); s.opt = E.Adam(s.th); s.older, s.birth = s.th.clone(), s.th.clone(); s.step, s.lam, s.buf, s.n, s.days, s.on, s.base = torch.tensor([[step]], device=DEV), lam, [], 0, 0, True, None; s.opts = torch.full((1,), OP, dtype=torch.int32, device=DEV); s.g = torch.Generator(device=DEV).manual_seed(int(time.time())); s.seed = int(time.time()) % 10 ** 6; s.p = E.named(s.th)
    def lived(s, x): s.buf.append(x); s.buf = s.buf[-(WARM + 2 * LEN):]
    def keep(s): return dict(th=s.th, older=s.older, birth=s.birth, n=s.n, days=s.days, on=s.on, base=s.base, adam={k: v for k, v in vars(s.opt).items() if torch.is_tensor(v) or isinstance(v, (int, float))}, buf=torch.cat(s.buf) if s.buf else None)
    def back(s, z): s.th.copy_(z['th']); s.older.copy_(z['older']); s.birth.copy_(z['birth']); s.n, s.days, s.on, s.base = z['n'], z['days'], z['on'], z['base']; [setattr(s.opt, k, v) for k, v in z['adam'].items()]; s.buf = list(z['buf'].split(1)) if z['buf'] is not None else []; s.p = E.named(s.th)
    @torch.no_grad()
    def word(s, p, X):
        m, T, n, _ = X.shape; st = J.fresh(m, n, opts=OP); L_, V_, F_ = [], [], []
        for t in range(T): x = X[:, t]; lg, v, fo, st = J.beat(p, x[..., :24].reshape(m, n, 3, 8), x[..., 32], x[..., 33], x[..., 24:32], x[..., 34:], st, OP); L_.append(lg.reshape(m, n, A).softmax(2)); V_.append(v.reshape(m, n)); F_.append(fo.reshape(m, n, A))
        return torch.stack(L_, 1), torch.stack(V_, 1), torch.stack(F_, 1)
    def rest(s, X, a, DT): last = torch.zeros(*a.shape, E.XL, device=DEV); last[:, 1:] = X[:, :-1, :, :24]; last *= ((s.opts & E.AFTER) > 0).view(-1, 1, 1, 1); return (last, *E.gone(DT, s.opts))
    @torch.no_grad()
    def dream(s):
        s.seed += 1; X, a, LP, V, R, mk, _, hd, DT, FE = Y.lives(E.named(s.th), [('~', ND)], OP, s.seed, act=True, floors=(0., .2), rec=True)[1]; q, v, fo = s.word(E.named(s.older), X); q3 = (q[..., :3] * 1023).round().long(); pk = (q3[..., 0] | q3[..., 1] << 10 | q3[..., 2] << 20).to(torch.int32).view(torch.float32); return (X, a, LP, pk, v, fo.gather(3, a.long()[..., None])[..., 0] / 10, mk, hd, *s.rest(X, a, DT))
    @torch.no_grad()
    def learn(s):
        if not s.on or len(s.buf) < WARM + 2 * LEN: return
        if s.n % 12 == 0 or not hasattr(s, 'dm'): s.dm = s.dream() if s.lam else None
        L = torch.cat(s.buf)[None]; at = (torch.arange(2) * LEN)[:, None] + torch.arange(WARM + LEN); q = L[:, at.to(DEV)].transpose(1, 2); X, a, r, sv, lp, v = q[..., :51].contiguous(), q[..., 51].to(torch.uint8).contiguous(), q[..., 52].contiguous(), q[..., 53].contiguous(), q[..., 54].contiguous(), q[..., 55].contiguous(); mk = torch.ones_like(a, memory_format=torch.contiguous_format); mk[:, :WARM] = 0; one = torch.ones_like(r); r[:, -1] = v[:, -1] / 10
        adv = E.gae(r, v, mk, .95, .95, one); m_ = (mk & 1).float(); s2 = lambda x: x.sum((1, 2), keepdim=True); mu = s2(adv * m_) / s2(m_); ad = (adv - mu) / ((s2((adv - mu) ** 2 * m_) / s2(m_)).sqrt() + 1e-6); Z = (X, a, lp, ad.contiguous(), (adv + v).contiguous(), sv, mk, torch.full_like(a, HAND), *s.rest(X, a, one))
        for _ in range(EP):
            for q_ in torch.randperm(2, generator=s.g, device=DEV).chunk(2):
                d = E.push(s.th, *[x.index_select(2, q_) for x in Z], s.opts, cnt=(mk.index_select(2, q_) & 1).sum((1, 2)).float())
                if s.dm is not None: h = torch.randint(0, ND, (NB,), generator=s.g, device=DEV); k = [x.index_select(2, h) for x in s.dm]; d = d + E.push(s.th, *k, s.opts, clip=-1., cnt=(k[6] & 1).sum((1, 2)).float().clamp(min=1) / s.lam)
                s.opt.step(s.th, d, s.step)
        s.n += 1; s.p = E.named(s.th)
    @torch.no_grad()
    def exam(s, th): r = Y.lives(E.named(th), [(k, 200) for k in CHILD], OP, 515030, True, floors=(.2,)); return torch.cat([r[k][0][:1] for k in CHILD]).cpu()
    @torch.no_grad()
    def evening(s, folder, looks, loss, worst, rested=0., rests=1.):
        s.base = s.exam(s.birth) if s.base is None else s.base; o = s.exam(s.th); d = o - s.base; i = int(d.argmin()); bad = bool(d.mean() < -loss or d.min() < -worst or rested > rests); s.days += 1; torch.save({k: x[0].clone().cpu() for k, x in E.named(s.th).items()}, f'{folder}/d{s.days}.pt')
        if bad and s.on: s.th.copy_(s.older); s.on = False; s.p = E.named(s.th)
        else: s.older.copy_(s.th)
        return dict(day=s.days, looks=looks, learnt=s.n, childhood=round(float(o.mean()), 3), change=round(float(d.mean()), 3), worst=CHILD[i], by=round(float(d[i]), 2), rested=round(rested, 2), went_back=bad)
