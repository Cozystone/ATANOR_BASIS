"""voice6.py with other makes to choose from (12-30 05:15, speech).  Everything that is not told here is as in voice6.py.
FEEL       what decides whether she speaks is read from
   six        the six feelings of voice6: always 1, belly, nothing in hand, how loud the name, called lately, touched lately
   three      only: always 1, belly, nothing in hand
   core       always 1 and her own inner state: the 176 numbers of her old brain, each against its own slow mean and spread (all weights nought at birth: nothing tells which of them matters)
   threecore  both
TOGETHER=1 one decision for the whole call: she says all that the thing is called (with two places: both words)"""
import os, torch, voice6; from torch.nn import functional as F
class Voice(voice6.Voice):
    KEEP = voice6.Voice.KEEP + ('hm', 'hv')
    def __init__(s, n, places=1, dev='cpu', rate=.05, feel=None, together=None):
        super().__init__(n, places, dev, rate); s.feel, s.together = feel or os.environ.get('FEEL', 'six'), os.environ.get('TOGETHER') == '1' if together is None else together
        k = {'six': 6, 'three': 3, 'core': 177, 'threecore': 179}[s.feel]; z = lambda *q: torch.zeros(n, *q, device=dev); s.th, s.ph, s.ea, s.ec = z(k), z(k), z(k), z(k); s.th[:, 0] = s.QUIET; s.hm, s.hv = z(176), z(176) + .1
    def feels(s, h, belly, tch, loud, touched, on):      # n x places x k, and what she expects from: n x k
        n = s.n; one = torch.ones_like(belly); three = torch.stack([one, 4 * (belly - .5), 1 - 2 * tch], 1)
        if s.feel == 'six': base = torch.cat([three, torch.stack([torch.zeros_like(belly), 2 * s.called / (1 + s.called) - 1, touched / 5 - 1], 1)], 1); f = base[:, None].repeat(1, loud.shape[1], 1); f[:, :, 3] = 2 * loud - 1; fv = base.clone(); fv[:, 3] = (2 * loud - 1).amax(1); return f, fv
        if s.feel == 'three': return three[:, None].repeat(1, loud.shape[1], 1), three
        new = (s.ready == 0)[:, None]; s.hm = torch.where(new, h, s.hm); c = (h - s.hm) / (s.hv + 1e-4).sqrt(); o = on.float()[:, None]; s.hm, s.hv = s.hm + .005 * o * (h - s.hm), s.hv + .005 * o * ((h - s.hm).square() - s.hv)
        c = c.clamp(-3, 3) * (3 / 176) ** .5; fv = torch.cat([one[:, None], c], 1) if s.feel == 'core' else torch.cat([three, c], 1); return fv[:, None].repeat(1, loud.shape[1], 1), fv
    @torch.no_grad()
    def look(s, h, W, b, lg, look, felt, snd, belly, gain, g, on=None, mute=None):
        n, i = s.n, s.i; on = torch.ones(n, dtype=torch.bool, device=s.dev) if on is None else on; s.lay(h, W, b, felt, snd, on); tch = (felt[:, :8].abs().sum(1) > 0).float(); j = lg.argmax(1); s.can = (j < 3).float(); s.m = m = s.name(look[i, j.clamp(max=2)]).view(n, s.P, 8); s.loud = loud = m.square().sum(-1).add(1e-6).sqrt(); touched = .9 * s.touched + tch
        f, fv = s.feels(h, belly, tch, loud.mean(1, keepdim=True) if s.together else loud, touched, on); V = (fv * s.ph).sum(1); d = (10 * (gain - s.BREATH * s.words) + s.GAM * V - s.V0) * s.ready * on; s.d = d; s.ph = s.ph + s.rate * d[:, None] * s.ec / 6; s.th = s.th + s.rate * d[:, None] * s.ea * s.learns[:, None]
        p = (f * s.th[:, None]).sum(2).sigmoid() * s.can[:, None]; v = (torch.rand(n, p.shape[1], generator=g, device=s.dev) < p).float() * on[:, None]
        if mute is not None: v = v * ~mute[:, None]
        e = (((v - p) * s.can[:, None])[:, :, None] * f).sum(1); v = v.expand(n, s.P) if s.together else v; y = 1.4 * F.normalize(m, dim=2) + s.NOISE * torch.randn(n, s.P, 8, generator=g, device=s.dev); w = lambda new, old: torch.where(on.view(n, *[1] * (new.dim() - 1)), new, old); free = 1. if mute is None else (~mute).float()[:, None]
        s.ec, s.ea = w(s.GAM * s.LAM * s.ec + fv, s.ec), w(s.GAM * s.LAM * s.ea + e * free, s.ea); s.V0, s.words, s.ready, s.touched, s.called = w(V, s.V0), w(v.sum(1), s.words), w(torch.ones(n, device=s.dev), s.ready), w(touched, s.touched), w(.9 * s.called + (v.sum(1) > 0), s.called); return v, y
