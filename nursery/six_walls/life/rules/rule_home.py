"""How a home's child learns (home4.py, RULE=rule_home): the law the sixteen copies of the first day lived by (day1.set: turn*5+grow+news@kept, what her ear adds known to the lesson), for ONE life.  Seat life, 12-30 08:30.
As rule_news.py, and
  kept    every stretch is lived over again from the memory she really had at its first look (from an empty one the push points only half the true way: memory, 07:41).  one_child.Being.look tells it before every look (waking)
  pull    what her ear added to the leaning of her hand is known to the lesson, and only her brain is pushed (held)
  night   NIGHT=1e-4 (0: no night) ASKS=60 MANY=32: when the day has been added to what is kept, the links learn to do with an EMPTY memory what she leant to today with a full one, two looks at a time (memory's nights.two_looks) ; up to KEPT=4096 moments of the day at home, those left out at which somebody was telling her something ; they are thrown away in the morning.  An evening that is judged bad undoes the day and the night together
  still   CORE=1 (as it is in rule_news.py): the core's own links stand still
A life that is put to this rule in the middle of a stretch learns from the next whole one on."""
import os, torch, rule_news, kept_pull, nights
from rule_news import E, Y, DEV, OP, WARM, LEN, EP, HAND, TIMES, STILL, NEWS, CORE; J = Y.J
ENV = lambda k, d: type(d)(os.environ.get(k, d)); NIGHT, ASKS, MANY, KEPT, ALL = ENV('NIGHT', 1e-4), ENV('ASKS', 60), ENV('MANY', 32), ENV('KEPT', 4096), WARM + 2 * LEN
E._four.clear(); kept_pull.use(E)      # the engine whose lesson begins from her real memory (learner.py had built the old one)
copy_ = lambda v: [x.clone() for x in v] if isinstance(v, list) else v.clone() if torch.is_tensor(v) else v
class Learner(rule_news.Learner):
    @torch.no_grad()
    def __init__(s, *a): super().__init__(*a); s.heads, s.pulls, s.t, s.off, s.own, s.book, s.seen, s.was, s.walk, s.ng_, s.told_ = {}, [], 0, 0, None, None, 0, None, None, None, None
    @property
    def ng(s):      # the night's own dice, from the seed the home gives after birth
        if s.ng_ is None: s.ng_ = torch.Generator(device=DEV).manual_seed(s.seed + 5)
        return s.ng_
    # ---- while she lives
    def waking(s, b):      # before anything of a look: the memory at the head of every stretch
        if s.t % LEN == s.off: s.heads[s.t] = {k: v.clone() for k, v in kept_pull.pack(b.st).items()}; s.heads = {k: v for k, v in s.heads.items() if k >= s.t - ALL}
    def lived(s, x): super().lived(x.reshape(1, -1)); s.t += 1
    def held(s, b, L): s.pulls.append((L.lg - L.own_lg).reshape(1, -1)); s.pulls = s.pulls[-ALL:]; s.own = L.own_lg.softmax(1)
    def moment(s, x, chances):      # a look at home ; every moment of the day is as likely as any other to be held for the night, with the look before it and what her brain alone leant to
        if not NIGHT or len(s.buf) < 2 or float(x[0, 33]) != 0: return
        if s.book is None: s.book = torch.zeros(KEPT, 106, device=DEV)
        k = s.seen if s.seen < KEPT else int(torch.randint(0, s.seen + 1, (1,), generator=s.ng, device=DEV)); s.seen += 1
        if k < KEPT: s.book[k] = torch.cat([s.buf[-2][0, :51], x.flatten()[:51], (s.own if s.own is not None else chances).flatten()])
    # ---- every 512 looks
    @torch.no_grad()
    def lesson(s):      # the last quarter-hour: 256 looks that lead up to it from the memory she really had, 256 learnt from, twice
        first = [s.t - ALL + j * LEN for j in range(2)]
        if len(s.buf) < ALL or len(s.pulls) < ALL: return None
        if any(t not in s.heads for t in first): s.off = s.t % LEN; return None
        L = torch.cat(s.buf)[None]; at = ((torch.arange(2) * LEN)[:, None] + torch.arange(WARM + LEN)).to(DEV); q = L[:, at].transpose(1, 2); X, a, r, sv, lp, v = q[..., :51].contiguous(), q[..., 51].to(torch.uint8).contiguous(), q[..., 52].contiguous(), q[..., 53].contiguous(), q[..., 54].contiguous(), q[..., 55].contiguous(); mk = torch.ones_like(a, memory_format=torch.contiguous_format); mk[:, :WARM] = 0; one = torch.ones_like(r); r[:, -1] = v[:, -1] / 10
        adv = E.gae(r, v, mk, .95, .95, one); m_ = (mk & 1).float(); s2 = lambda x: x.sum((1, 2), keepdim=True); mu = s2(adv * m_) / s2(m_); sd = (s2((adv - mu) ** 2 * m_) / s2(m_)).sqrt(); ad = (adv - mu) / ((torch.maximum(sd, s.S0) if NEWS else sd) + 1e-6); pl = torch.cat(s.pulls)[None][:, at].transpose(1, 2).contiguous()
        return (X, a, lp, ad.contiguous(), (adv + v).contiguous(), sv, mk, torch.full_like(a, HAND), *s.rest(X, a, one)), {k: torch.cat([s.heads[t][k] for t in first], 1).to(DEV).contiguous() for k in s.heads[first[0]]}, pl, sd
    @torch.no_grad()
    def learn(s):
        got = s.lesson() if s.on else None
        if got is None: return
        Z, START, pl, sd = got; s.said[0] += float(sd); s.said[2] += 1
        for e in range(EP):
            for q_ in torch.randperm(2, generator=s.g, device=DEV).chunk(2):
                d = E.push(s.th, *[x.index_select(2, q_) for x in Z], s.opts, cnt=(Z[6].index_select(2, q_) & 1).sum((1, 2)).float(), start={k: x.index_select(1, q_).contiguous() for k, x in START.items()}, pull=pl.index_select(2, q_).contiguous())
                if STILL: d[:, CORE] = 0.
                if e == 0: s.said[1] += float(d.square().sum(1).sqrt()) / 2
                s.T.step(s.th, d, TIMES * s.step, count=e == 0, floor=s.V0 if NEWS else None); s.opt.k += 1
        s.n += 1; s.p = E.named(s.th)
        if STILL: assert bool((s.th[:, CORE] == s.birth[:, CORE]).all()), 'the core that should stand still has moved'
    # ---- in the evening
    @torch.no_grad()
    def bed(s, life=None):      # the day is added to what is kept, and the night is slept
        T = s.T; s.was = {k: copy_(v) for k, v in T.state().items()}; T.evening(torch.ones(1, dtype=torch.bool)); n = min(s.seen, KEPT); s.told_ = None
        if NIGHT and n >= MANY:
            s.walk = s.walk or nights.Walk(T); b = s.book[:n, None]; dream = nights.two_looks(b[..., :51], b[..., 51:102], b[..., 102:], MANY, s.ng); a, z = nights.night(J, OP, E.named, s.th, T, dream, ASKS, NIGHT, walk=s.walk, still=CORE[None] if STILL else None); s.told_ = (float(a[0]), float(z[0]))
        s.p = E.named(s.th)
    @torch.no_grad()
    def night(s, good):      # good: this evening's brain may stay, and the day stays with what is kept ; else both are undone (the home puts the links back)
        if not good and s.was is not None: T = s.T; T.back(s.was); [x.zero_() for x in T.DL + T.DR]; T.DV.zero_(); T.nd = 0; s.walk = None
        s.was, s.seen = None, 0; s.stamp += 1; s.write()
    # ---- what has to outlive the machine
    def keep(s): return {**super().keep(), 'kept': dict(heads=s.heads, pulls=torch.cat(s.pulls) if s.pulls else None, t=s.t, off=s.off, book=None if s.book is None else s.book[:min(s.seen, KEPT)], seen=s.seen, walk=None if s.walk is None or s.walk.n == 0 else (s.walk.n, s.walk.m, s.walk.v), dice=(s.g.get_state(), s.ng.get_state()))}
    def back(s, z):
        super().back(z); k = z.get('kept')
        if not k: return
        s.heads, s.t, s.off, s.seen = {t: {q: x.to(DEV) for q, x in v.items()} for t, v in k['heads'].items()}, k['t'], k['off'], k['seen']; s.pulls = list(k['pulls'].to(DEV).split(1)) if k['pulls'] is not None else []; s.g.set_state(k['dice'][0].cpu()); s.ng.set_state(k['dice'][1].cpu())
        if k['book'] is not None: s.book = torch.zeros(KEPT, 106, device=DEV); s.book[:len(k['book'])] = k['book']
        if k['walk'] and z['stamp'] == s.stamp: s.walk = nights.Walk(s.T); s.walk.n, s.walk.m, s.walk.v = k['walk']
    def again(s): super().again(); s.heads, s.pulls = {}, []
