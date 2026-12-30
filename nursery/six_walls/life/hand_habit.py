"""hand_habit.py (12-30 09:55, seat life ; a trial on copies, nothing of it is in the child ; first written as habit.py, a name that is taken in nursery).  THE HAND'S QUICK NUMBERS.
Why: with still links a life gets better inside one house only where a name opens the glass (move/birth_try.pt).  Her mouth has numbers of its own that learn from her belly whether to speak now (mouth/ear_memory.py, speak) ; her hand has none: it knows what feeds, not how things are done in this house.
What: the very same rule for the hand, in the widest form (the lead, 09:33).  Each number-row is a sum over her own inner 176 numbers (and one that is always 1), nought at birth, added to what the hand leans to.  Learnt by nothing but the change of her own belly ; how far back an act is credited (.9 x .8), the step (.05) and the sixth of it for what is expected are those of the mouth.  Nothing about houses, glasses, things or names is in it.
  kinds, life by life:  0 none     1 manner: again (where it went last) | rest, which with 'another' as the nought are all a hand can do     2 bare: its four acts as they are, left middle right rest: not even 'again' is given     3 one number: as 1, but it does not look at what is inside her (is the brain needed?)
Family: actor and critic with traces (Barto, Sutton, Anderson 1983), as the mouth ; habit beside aim (dorsal striatum: Yin & Knowlton 2006)
    H = Habit(n, dev, kind)      lg = H.lean(lg, core, gain)  before the act is drawn      H.went(p, a)  after      keep() back(d)"""
import torch
class Habit:
    STEP, GAM, LAM, C = .05, .9, .8, 176; MIND = ('th', 'ph', 'ea', 'ec', 'hm', 'hv', 'V0', 'ready', 'last')
    def __init__(s, n, dev='cpu', kind=None, step=None):
        z = lambda *k: torch.zeros(n, *k, device=dev); s.n, s.dev, s.th, s.ph, s.ea, s.ec, s.hm, s.hv, s.V0, s.ready, s.last = n, dev, z(4, 1 + s.C), z(1 + s.C), z(4, 1 + s.C), z(1 + s.C), z(s.C), z(s.C) + .1, z(), z(), z().long() - 1; s.i = torch.arange(n, device=dev); s.kind = z().long() + 1 if kind is None else kind.to(dev); s.on, s.bare, s.blind = (s.kind > 0).float(), s.kind == 2, s.kind == 3; s.STEP = s.STEP if step is None else step
    def feels(s, h): c = torch.where(s.ready[:, None] == 0, h, s.hm); f = ((h - c) / (s.hv + 1e-4).sqrt()).clamp(-3, 3) * (3 / s.C) ** .5; s.hv = s.hv + .005 * ((h - c).square() - s.hv); s.hm = c + .005 * (h - c); return torch.cat([torch.ones_like(f[:, :1]), f * ~s.blind[:, None]], 1)      # as the mouth reads them
    def spread(s, x): ag, rs = torch.zeros(s.n, 4, device=s.dev), torch.zeros(s.n, 4, device=s.dev); ag[s.i, s.last.clamp(min=0)] = x[:, 0] * (s.last >= 0); rs[:, 3] = x[:, 1]; return torch.where(s.bare[:, None], x, ag + rs) * s.on[:, None]      # what the rows add to the four acts
    @torch.no_grad()
    def lean(s, lg, core, gain):
        s.f = f = s.feels(core.reshape(s.n, -1).float()); s.V = (f * s.ph).sum(1); d = (10 * gain + s.GAM * s.V - s.V0) * s.ready * s.on; s.ph = s.ph + .05 / 6 * d[:, None] * s.ec; s.th = s.th + s.STEP * d[:, None, None] * s.ea; s.sh = s.spread((s.th * f[:, None]).sum(2)); return lg.float() + s.sh
    @torch.no_grad()
    def went(s, p, a): l_ = s.last.clamp(min=0); did = torch.nn.functional.one_hot(a, 4).float(); e2 = torch.stack([((a == s.last).float() - p[s.i, l_]) * (s.last >= 0), did[:, 3] - p[:, 3], 0 * p[:, 0], 0 * p[:, 0]], 1); e = torch.where(s.bare[:, None], did - p, e2); k = s.GAM * s.LAM; s.ea = k * s.ea + e[..., None] * s.f[:, None]; s.ec = k * s.ec + s.f; s.V0, s.ready = s.V, torch.ones_like(s.ready); s.last = torch.where(a < 3, a, s.last)
    def keep(s): return {k: getattr(s, k).clone() for k in s.MIND}
    def back(s, d): [setattr(s, k, d[k].to(s.dev).clone()) for k in s.MIND]; return s
