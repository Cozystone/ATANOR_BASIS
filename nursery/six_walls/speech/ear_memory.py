"""ear_memory.py: her ear's own memory, read forwards and backwards (12-30 06:40, seat speech; the lead took this shape at 06:26; 07:15: two switches that take away what we gave).  It stands on its own: torch only, no common names, sys.path is not touched; load it by its full path:
    import importlib.util as U; q = U.spec_from_file_location('ear_memory', '.../mouth/ear_memory.py'); Em = U.module_from_spec(q); q.loader.exec_module(Em)
    E = Em.Ear(n)      n lives side by side, 7 KB a life, never more
  at every look, AFTER the brain has thought (lg: the raw leanings of the hand, n x 4) and BEFORE the act is drawn:
    lg = E.hear(lg, look, felt, snd, lamp, on, deaf)      look n x 3 x 8 | felt n x 17 | snd n x 8: what sounded in the room, never her own voice coming back | lamp n | on n (bool): who stands in a home that can hear (None: all) | deaf n (bool): for a twin whose hand hears nothing (give the true snd and lamp all the same: the sheet is still written).   Draw the act from what comes back
    say, sound = E.speak(core, a, gain, g, on, hush)      core n x 176 (st[0]) | a: the act drawn | gain: how much her wholeness changed through the look before | g: a generator | hush: who may not speak    -> say n (0. 1.), sound n x 8 (what she says; at the next look it is what her brain hears, without the lamp, if nothing else sounds)
    say2, sound2 = E.double(g)      the same chance and the same thought at the same look, other dice.  Leaves no trace (for ga's glass that opens by itself)
    E.keep() / E.back(d)
  Ear(n, dev, raw=True)     THE HOME NO LONGER TELLS HER EAR WHICH WORD IT IS (asked by the life seat, 07:06).  Give snd as it is: 7 x (the eight numbers of the recording - M0, what was usual in childhood), 0 where nothing sounds.  What is usual in a voice is read off her own sheet: three quarters of the mean of what belongs to the three things in view.  Before the brain thinks: heard = E.tidy(look, snd), that is what her brain gets (her own voice goes to it as it is)
  Ear(n, dev, lamp='hers')  NOTHING ABOUT THE LAMP IS GIVEN.  How much she heeds a sound is two numbers, one when the lamp is lit and one when it is not, both nought at birth, both learnt from her belly.  What the things in view are asked about is only the news in a sound: what her own hand does not explain, the very error by which the sheet learns; so the name of what she touches herself pulls nowhere.  And a sound is taken for the name of what she has just touched less, the better it fits another thing in view
ONE MEMORY    a sheet of 81 cells (look x look) that carries 8 sound numbers.  Any sound that comes with a touch, and is not said to her (no lamp), is laid over the look of what was touched, a fifth of what is not yet there; .999 of it stays from look to look.
  forwards    when somebody speaks to her (the lamp is lit) every thing in view is asked how well its own sound goes with the sound heard; that, times how much she heeds it, is added to the leaning of her hand
  backwards   when she speaks, what sounds is what the same sheet holds of the thing her hand wants
Whose is what   HERS, learnt as she lives: which sound belongs to what; how much she heeds a word (one number, nought at birth); when to speak (177 numbers over her own inner 176, born quiet).  The last two change by nothing but the change of her own belly less .02 a word.
  OURS: the make of the sheet (look x look), a fifth, .999; that a word is heeded only when somebody speaks to her, and that such a word is not written over what she has just touched, for it names something else (the maker's mend, 06:43: LITLAID=True is the old way); that speaking says the sound of what her hand wants; the steps .05 (when), 1 (heed), how far back a word is credited (.9 x .8), the price of a word"""
import torch
class Ear:
    KEEPS, FIFTH, STEP, HEED, GAM, LAM, PRICE, BORN, C, LITLAID = .999, .2, .05, 1., .9, .8, .02, -2.2, 176, False
    LOUD = 1.4      # how loud a sound is to her brain
    MIND = ('Q', 'heeds', 'eh', 'th', 'ph', 'ea', 'ec', 'hm', 'hv', 'V0', 'ready', 'words')
    def __init__(s, n, dev='cpu', raw=False, lamp='ours'):
        s.raw, s.hers = raw, lamp == 'hers'
        z = lambda *k: torch.zeros(n, *k, device=dev); s.n, s.dev, s.Q, s.heeds, s.eh, s.th, s.ph, s.ea, s.ec, s.hm, s.hv, s.V0, s.ready, s.words = n, dev, z(8, 81), z(), z(), z(1 + s.C), z(1 + s.C), z(1 + s.C), z(1 + s.C), z(s.C), z(s.C) + .1, z(), z(), z(); s.th[:, 0] = s.BORN; s.hk = z(3)
        if s.hers: s.heeds, s.eh = z(2), z(2)      # lit, not lit
    near1 = staticmethod(lambda x: x / (x.square().sum(-1, keepdim=True) + .01).sqrt())
    def cells(s, x): c = torch.cat([s.near1(x), torch.zeros_like(x[..., :1])], -1); return (c[..., :, None] * c[..., None, :]).flatten(-2)
    def own(s, look): return torch.einsum('ndc,n...c->n...d', s.Q, s.cells(look))      # the sound that belongs to a look
    def usual(s, look): return .75 * s.own(look).mean(1) if s.raw else 0.      # what is usual in a voice: no word numbers, only her own sheet
    @torch.no_grad()
    def tidy(s, look, snd): snd = snd.float(); return s.LOUD * torch.nn.functional.normalize(snd - s.usual(look.float()) + 1e-9, dim=1) * (snd.abs().sum(1) > 0).float()[:, None] if s.raw else snd      # what her brain hears
    def fit(s, x, y, U): return (s.near1(s.own(x) - (U[:, None] if s.raw else 0.)) * s.near1(y)[:, None]).sum(2).clamp(min=0)      # how well the own sound of each look goes with the sound y
    @torch.no_grad()
    def hear(s, lg, look, felt, snd, lamp, on=None, deaf=None):
        on = torch.ones(s.n, dtype=torch.bool, device=s.dev) if on is None else on; look, felt, snd = look.float(), felt.float(), snd.float(); u = s.cells(felt[:, :8]); hand = felt[:, :8].abs().sum(1) > 0; y, U = s.tidy(look, snd), s.usual(look); s.U = U; there = ((snd.abs().sum(1) > 0) & hand & ((lamp <= 0) | s.LITLAID | s.hers)).float()
        if s.hers: there = there * (1 - (s.fit(look, y, U).amax(1) - s.fit(felt[:, None, :8], y, U)[:, 0]).clamp(min=0))
        Q = s.Q * s.KEEPS + ((snd - (s.Q @ u[..., None])[..., 0]) * (s.FIFTH * there)[:, None])[..., None] * u[:, None]; s.Q = torch.where(on[:, None, None], Q, s.Q)
        may = (on & (True if deaf is None else ~deaf)).float()[:, None]; s.look, s.lit = look, torch.stack([lamp > 0, lamp <= 0], 1).float()
        if s.hers: mine = s.own(felt[:, :8]); mine = s.LOUD * s.near1(mine - U) if s.raw else mine; new = (y - mine * hand.float()[:, None]) * (snd.abs().sum(1) > 0).float()[:, None]; s.hk = (s.near1(s.own(look) - (U[:, None] if s.raw else 0.)) * new[:, None] / s.LOUD).sum(2).clamp(min=0) * may; h = (s.heeds * s.lit).sum(1)
        else: s.hk = s.fit(look, y, U) * s.lit[:, :1] * may; h = s.heeds
        s.lg = torch.cat([lg[:, :3].float() + h[:, None] * s.hk, lg[:, 3:].float()], 1); return s.lg
    def feels(s, h, on): c = torch.where(s.ready[:, None] == 0, h, s.hm); f = ((h - c) / (s.hv + 1e-4).sqrt()).clamp(-3, 3) * (3 / s.C) ** .5; w = on[:, None]; s.hv = torch.where(w, s.hv + .005 * ((h - c).square() - s.hv), s.hv); s.hm = torch.where(w, c + .005 * (h - c), s.hm); return torch.cat([torch.ones_like(f[:, :1]), f], 1)
    def voice(s, z): m = torch.nn.functional.normalize(s.own(s.look[torch.arange(s.n, device=s.dev), s.lg[:, :3].argmax(1)]) - s.U + 1e-9, dim=1) + .15 / 1.4 * z; return 1.4 * torch.nn.functional.normalize(m, dim=1)
    @torch.no_grad()
    def speak(s, core, a, gain, g=None, on=None, hush=None, u=None, z=None):
        on = torch.ones(s.n, dtype=torch.bool, device=s.dev) if on is None else on; f = s.feels(core.float().reshape(s.n, -1), on); w, k = on[:, None], s.GAM * s.LAM; V = (f * s.ph).sum(1); d = (10 * (gain - s.PRICE * s.words) + s.GAM * V - s.V0) * s.ready * on
        s.ph = s.ph + .05 / 6 * d[:, None] * s.ec; s.th = s.th + s.STEP * d[:, None] * s.ea; s.p = torch.sigmoid((f * s.th).sum(1)); u = torch.rand(s.n, generator=g, device=s.dev) if u is None else u; z = torch.randn(s.n, 8, generator=g, device=s.dev) if z is None else z; s.may = on if hush is None else on & ~hush; v = ((u < s.p) & s.may).float()
        s.ec = torch.where(w, k * s.ec + f, s.ec); s.ea = torch.where(w, k * s.ea + ((v - s.p) * s.may)[:, None] * f, s.ea); pr = s.lg.softmax(1); e = (s.hk * (torch.nn.functional.one_hot(a, 4).float() - pr)[:, :3]).sum(1); s.heeds = s.heeds + s.HEED * (d[:, None] if s.hers else d) * s.eh; s.eh = torch.where(w if s.hers else on, k * s.eh + (e[:, None] * s.lit if s.hers else e), s.eh)
        s.V0, s.ready, s.words = torch.where(on, V, s.V0), torch.where(on, 1., s.ready), torch.where(on, v, s.words); return v, s.voice(z) * v[:, None]
    @torch.no_grad()
    def double(s, g=None): v = ((torch.rand(s.n, generator=g, device=s.dev) < s.p) & s.may).float(); return v, s.voice(torch.randn(s.n, 8, generator=g, device=s.dev)) * v[:, None]
    def keep(s): return {k: getattr(s, k).clone() for k in s.MIND}
    def back(s, d): [setattr(s, k, d[k].to(s.dev).clone()) for k in s.MIND]; return s
if __name__ == '__main__':      # against load_np.py: python ear_memory.py FILE.npz [raw] [hers]      (what load_np.py wrote with TRACE=FILE.npz and LITLAID=0 HEEDS=0 ; raw: RAW=1 ; hers: NEWS=2 LITLAID=2 HEEDS=2)
    import sys, numpy as np; Z = np.load(sys.argv[1]); t_ = lambda k, t: torch.tensor(Z[k][t]); n = Z['lg'].shape[1]; raw, hers = 'raw' in sys.argv, 'hers' in sys.argv; E = Ear(n, raw=raw, lamp='hers' if hers else 'ours'); worst = [0.] * 4
    for t in range(len(Z['lg'])):
        lg = E.hear(t_('lg', t).float(), t_('look', t), t_('felt', t), t_('raw' if raw else 'snd', t) * t_('others', t).float()[:, None], t_('lamp', t)); v, y = E.speak(t_('core', t), t_('a', t).long(), t_('gain', t).float(), u=t_('u', t).float(), z=t_('z', t).float())
        for j, (x, w) in enumerate(((lg, Z['lg2'][t]), (E.p, Z['p'][t]), (y, Z['y'][t] * Z['v'][t][:, None]), (E.heeds, Z['heeds'][t] if hers else Z['heeds'][t][:, 0]))): worst[j] = max(worst[j], float(np.abs(x.numpy() - w).max()))
    print('looks', len(Z['lg']), 'lives', n, '| largest difference: leaning %.1e, chance to speak %.1e, what she says %.1e, how much she heeds %.1e' % tuple(worst), '| words', int(Z['v'].sum()))
