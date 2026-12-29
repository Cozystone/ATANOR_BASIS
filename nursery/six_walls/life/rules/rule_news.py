"""How a home's child learns (home3.py, RULE=rule_news): turn*5+grow+news@still, the lead's law of 12-30 06:26 (nursery/night/calm/kept_life.py), for one life.  Seat life, 06:40.
As rule_turn.py (every push seen along the axes on which childhood pushes, divided by how hard it pushes there, turned back ; every good evening the day is added to what is kept), and
  news    neither the surprise of the last minutes nor the step is divided by less than what this brain knew in the rooms of its childhood: with as much news as then nothing changes, on a quiet day it is pushed only as much as it was surprised.  Without it a home where nothing happens wore coming-when-called away (.87 -> .15 to .65 in a day)
  still   the core's own links (cell.*: how what is held in mind goes on from look to look) stand still while it lives ; all the others learn.  The core was the one group of links that carried the loss of the call (seat of memory, 06:08).  So kept: called .87 .86 .89, hungry .94 .94 .94 after a day (as it was born .86, .94), childhood within .004, and four fifths of what a free core learns of new kinds (c5)
Both measures of childhood are taken once with the axes and lie in the same file beside the life.  CORE=0: the core learns too ; NEWS=0: without news (then it is rule_turn.py)."""
import os, time, torch, rule_turn, learner
from learner import E, Y, DEV, OP, CHILD, WARM, LEN, EP, HAND
AX, TIMES, STILL, NEWS = rule_turn.AX, rule_turn.TIMES, os.environ.get('CORE', '1') == '1', os.environ.get('NEWS', '1') == '1'
CORE = torch.zeros(max(b for a, b, z in E.OFF.values()), dtype=torch.bool, device=DEV)
for k_, (a_, b_, z_) in E.OFF.items():
    if k_.startswith('cell.'): CORE[a_:b_] = True
class Learner(rule_turn.Learner):
    def __init__(s, *a): super().__init__(*a); s.S0, s.V0, s.said, s.birth0 = torch.zeros(1, 1, 1, device=DEV), torch.zeros_like(s.th), [0., 0., 0], s.birth.clone()
    def axes(s, file):
        super().axes(file); z = torch.load(file, map_location=DEV, weights_only=False)
        if 'V0' in z: s.S0, s.V0 = z['S0'], z['V0']
        else:      # how surprised it was in the rooms of its childhood, and how hard they pushed every link, four rooms (256 looks) at a time as when living
            one = s.rooms(); s.S0[:] = one.spread; q = 4 * AX; s.V0.zero_()
            for j in range(q): x = sum(one(j + q * i) for i in range(4)) / 4; s.V0 += (x * (20. / (x.square().sum(1, keepdim=True).sqrt() + 1e-6)).clamp(max=1.)) ** 2 / q
            s.write(); print(f'childhood: spread of the surprise {float(s.S0):.3f}, length of a push {float(s.V0.sum().sqrt()):.3f}', flush=True)
    def write(s): torch.save(dict(T=vars(s.T), birth=s.birth, stamp=s.stamp, **(dict(S0=s.S0, V0=s.V0) if float(s.S0) > 0 else {})), s.file + '.new'); os.replace(s.file + '.new', s.file)
    @torch.no_grad()
    def rooms(s):      # as in rule_turn.py, and how far the surprise there spreads
        X, a, LP, V, R, mk, _, hd, DT, FE, *FT = Y.lives(E.named(s.birth), [(k, AX) for k in CHILD], OP, 910001, act=True, floors=(.2,), T=64, rec=True)[1]; adv = E.gae(R, V, mk, .95, .95, DT); al = adv[(mk & 1) > 0]; Z = (X, a, LP, ((adv - al.mean()) / al.std()).contiguous(), adv + V, FE, mk, hd, *s.rest(X, a, DT), *FT)
        f = lambda j: E.push(s.birth, *[x.index_select(2, torch.tensor([j], device=DEV)) for x in Z][:11], s.opts, cnt=torch.full((1,), 64., device=DEV)).nan_to_num(0, 0, 0); f.spread = float(al.std()); return f
    @torch.no_grad()
    def learn(s):
        if not s.on or len(s.buf) < WARM + 2 * LEN: return
        L = torch.cat(s.buf)[None]; at = (torch.arange(2) * LEN)[:, None] + torch.arange(WARM + LEN); q = L[:, at.to(DEV)].transpose(1, 2); X, a, r, sv, lp, v = q[..., :51].contiguous(), q[..., 51].to(torch.uint8).contiguous(), q[..., 52].contiguous(), q[..., 53].contiguous(), q[..., 54].contiguous(), q[..., 55].contiguous(); mk = torch.ones_like(a, memory_format=torch.contiguous_format); mk[:, :WARM] = 0; one = torch.ones_like(r); r[:, -1] = v[:, -1] / 10
        adv = E.gae(r, v, mk, .95, .95, one); m_ = (mk & 1).float(); s2 = lambda x: x.sum((1, 2), keepdim=True); mu = s2(adv * m_) / s2(m_); sd = (s2((adv - mu) ** 2 * m_) / s2(m_)).sqrt(); ad = (adv - mu) / ((torch.maximum(sd, s.S0) if NEWS else sd) + 1e-6); Z = (X, a, lp, ad.contiguous(), (adv + v).contiguous(), sv, mk, torch.full_like(a, HAND), *s.rest(X, a, one)); s.said[0] += float(sd); s.said[2] += 1
        for e in range(EP):
            for q_ in torch.randperm(2, generator=s.g, device=DEV).chunk(2):
                d = E.push(s.th, *[x.index_select(2, q_) for x in Z], s.opts, cnt=(mk.index_select(2, q_) & 1).sum((1, 2)).float())
                if STILL: d[:, CORE] = 0.
                if e == 0: s.said[1] += float(d.square().sum(1).sqrt()) / 2
                s.T.step(s.th, d, TIMES * s.step, count=e == 0, floor=s.V0 if NEWS else None); s.opt.k += 1
        s.n += 1; s.p = E.named(s.th)
        if STILL: assert bool((s.th[:, CORE] == s.birth[:, CORE]).all()), 'the core that should stand still has moved'
    def night(s, good): super().night(good); good or s.T.DV.zero_()
    def tell(s): n = max(1, s.said[2]); x = (round(s.said[0] / n, 3), round(s.said[1] / n, 3), round(float((s.th - s.birth).norm()), 3)); s.said = [0., 0., 0]; return x      # since it was last asked: spread of the surprise, length of a push ; how far the links stand from birth
