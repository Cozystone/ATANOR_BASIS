"""The least mouth, as a thing to plug in (12-30, speech).  Many lives side by side, one look at a time; nothing is reared beforehand.
WHAT to call   the thing her own hand wants most among what she sees; when it would rather rest she has nothing to say              (her old brain)
ITS NAME       the sheet read backwards: what was heard together with the touch of such a look.  Laid by the board's own law: only what was not foretold, held as firmly and as long as her own two old gates say.
               The sound is laid as eight numbers more under na's patch LL (the look with itself, 81 cells): under the raw look alone twelve names already run into one another (na, 04:53; many_names.py)      (this life; nothing learnt)
WHEN           six numbers, learnt while she lives, from nothing but the change of her own belly (wholeness) less a breath of .02 a word, against what she herself expected (six numbers more).  At birth all are nought but the first: quiet, about one look in ten.
               They weigh: always 1 | belly | nothing in hand | how loud the name sounds in her | how much she called lately | how much she touched lately
Told to nobody: that a call brings anything, that somebody listens, when to call.
  m = Voice(n, places, dev);   v, y = m.look(h, W, b, lg, look, felt, snd, belly, gain, g)      h: her core n x 176 | W, b: her two gates (1 or n) x 2 x 176 | lg: n x 4 | look: n x 3 x 8 | felt: n x 17 | snd: n x 8*places | gain: what the last look changed in her wholeness (nothing taken off) -> v: n x places (said or not), y: n x places x 8 (the sound)
  on = which lives are at home now (the others are left as they are)      m.keep() / m.back(d): what goes over the night"""
import torch; from torch.nn import functional as F
PACE = (.5, 3.); unit = lambda x: x / (x.square().sum(-1, keepdim=True) + .01).sqrt()
class Voice:
    BREATH, NOISE, GAM, LAM, QUIET = .02, .15, .9, .8, -2.2; KEEP = ('S', 'th', 'ph', 'ea', 'ec', 'called', 'touched', 'V0', 'words', 'ready')
    def __init__(s, n, places=1, dev='cpu', rate=.05): z = lambda *k: torch.zeros(n, *k, device=dev); s.n, s.P, s.dev, s.rate, s.i = n, places, dev, rate, torch.arange(n, device=dev); s.S, s.th, s.ph, s.ea, s.ec = z(8 * places, 81), z(6), z(6), z(6), z(6); s.th[:, 0] = s.QUIET; s.called, s.touched, s.V0, s.words, s.ready = z(), z(), z(), z(), z(); s.learns = torch.ones(n, device=dev)
    def cells(s, x): o = torch.cat([unit(x), torch.zeros_like(x[..., :1])], -1); return (o[..., :, None] * o[..., None, :]).flatten(-2)      # na's patch LL: the look (with the cell of rest) times itself
    def lay(s, h, W, b, felt, snd, on): g = torch.einsum('nqh,nh->nq', W.expand(s.n, -1, -1), h) + b; u = s.cells(felt[:, :8]); keep = (g[:, 1] + PACE[1]).sigmoid(); firm = 2 * (g[:, 0] + PACE[0]).sigmoid() * (snd.abs().sum(1) > 0) * (felt[:, :8].abs().sum(1) > 0); S = s.S * keep[:, None, None] + ((snd - (s.S @ u[..., None])[..., 0]) * firm[:, None])[..., None] * u[:, None]; s.S = torch.where(on[:, None, None], S, s.S)
    def name(s, look): return torch.einsum('nsc,n...c->n...s', s.S, s.cells(look))
    @torch.no_grad()
    def look(s, h, W, b, lg, look, felt, snd, belly, gain, g, on=None, mute=None):
        n, i = s.n, s.i; on = torch.ones(n, dtype=torch.bool, device=s.dev) if on is None else on; s.lay(h, W, b, felt, snd, on); tch = (felt[:, :8].abs().sum(1) > 0).float(); j = lg.argmax(1); s.can = (j < 3).float(); s.m = m = s.name(look[i, j.clamp(max=2)]).view(n, s.P, 8); s.loud = loud = m.square().sum(-1).add(1e-6).sqrt(); touched = .9 * s.touched + tch
        base = torch.stack([torch.ones_like(belly), 4 * (belly - .5), 1 - 2 * tch, torch.zeros_like(belly), 2 * s.called / (1 + s.called) - 1, touched / 5 - 1], 1); f = base[:, None].repeat(1, s.P, 1); f[:, :, 3] = 2 * loud - 1; fv = base.clone(); fv[:, 3] = (2 * loud - 1).amax(1); V = (fv * s.ph).sum(1)
        d = (10 * (gain - s.BREATH * s.words) + s.GAM * V - s.V0) * s.ready * on; s.d = d; s.ph = s.ph + s.rate * d[:, None] * s.ec / 6; s.th = s.th + s.rate * d[:, None] * s.ea * s.learns[:, None]      # what came against what was expected
        p = (f * s.th[:, None]).sum(2).sigmoid() * s.can[:, None]; v = (torch.rand(n, s.P, generator=g, device=s.dev) < p).float() * on[:, None]
        if mute is not None: v = v * ~mute[:, None]
        y = 1.4 * F.normalize(m, dim=2) + s.NOISE * torch.randn(n, s.P, 8, generator=g, device=s.dev); w = lambda new, old: torch.where(on.view(n, *[1] * (new.dim() - 1)), new, old); free = 1. if mute is None else (~mute).float()[:, None]
        s.ec, s.ea = w(s.GAM * s.LAM * s.ec + fv, s.ec), w(s.GAM * s.LAM * s.ea + (((v - p) * s.can[:, None])[:, :, None] * f).sum(1) * free, s.ea); s.V0, s.words, s.ready, s.touched, s.called = w(V, s.V0), w(v.sum(1), s.words), w(torch.ones(n, device=s.dev), s.ready), w(touched, s.touched), w(.9 * s.called + (v.sum(1) > 0), s.called); return v, y
    def keep(s): return {k: getattr(s, k).clone().cpu() for k in s.KEEP}
    def back(s, d): [setattr(s, k, d[k].to(s.dev)) for k in s.KEEP]; return s
