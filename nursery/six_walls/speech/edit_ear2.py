import ast, os
f = 'load_np.py'; s = open(f, encoding='utf-8').read()
def r(a, b, k=1):
    global s; assert s.count(a) == k, (a[:90], s.count(a)); s = s.replace(a, b)
r("(un((QE @ cells(felt[:, :8])[..., None])[..., 0] - U_ + 1e-9) if RAW else", "(1.4 * us((QE @ cells(felt[:, :8])[..., None])[..., 0] - U_) if RAW else")
r("snd=snd, others=others, lamp=lamp,", "snd=snd, raw=raw_, others=others, lamp=lamp,"); r("heeds=gh[:, 0].copy()", "heeds=gh.copy()")
ast.parse(s); open(f + '.new', 'w', encoding='utf-8', newline='\n').write(s); os.replace(f + '.new', f)
f = 'ear_memory.py'; s = open(f, encoding='utf-8').read()
r('''"""ear_memory.py: her ear's own memory, read forwards and backwards (12-30 06:40, seat speech; the lead took this shape at 06:26).''', '''"""ear_memory.py: her ear's own memory, read forwards and backwards (12-30 06:40, seat speech; the lead took this shape at 06:26; 07:15: two switches that take away what we gave).''')
r("    E.keep() / E.back(d)\n", """    E.keep() / E.back(d)
  Ear(n, dev, raw=True)     THE HOME NO LONGER TELLS HER EAR WHICH WORD IT IS (asked by the life seat, 07:06).  Give snd as it is: 7 x (the eight numbers of the recording - M0, what was usual in childhood), 0 where nothing sounds.  What is usual in a voice is read off her own sheet: three quarters of the mean of what belongs to the three things in view.  Before the brain thinks: heard = E.tidy(look, snd), that is what her brain gets (her own voice goes to it as it is)
  Ear(n, dev, lamp='hers')  NOTHING ABOUT THE LAMP IS GIVEN.  How much she heeds a sound is two numbers, one when the lamp is lit and one when it is not, both nought at birth, both learnt from her belly.  What the things in view are asked about is only the news in a sound: what her own hand does not explain, the very error by which the sheet learns; so the name of what she touches herself pulls nowhere.  And a sound is taken for the name of what she has just touched less, the better it fits another thing in view
""")
r("    MIND = (", "    LOUD = 1.4      # how loud a sound is to her brain\n    MIND = (")
r("    def __init__(s, n, dev='cpu'):\n", "    def __init__(s, n, dev='cpu', raw=False, lamp='ours'):\n        s.raw, s.hers = raw, lamp == 'hers'\n")
r("s.th[:, 0] = s.BORN; s.hk = z(3); s.last = None", "s.th[:, 0] = s.BORN; s.hk = z(3)\n        if s.hers: s.heeds, s.eh = z(2), z(2)      # lit, not lit")
r("    @torch.no_grad()\n    def hear(", """    def usual(s, look): return .75 * s.own(look).mean(1) if s.raw else 0.      # what is usual in a voice: no word numbers, only her own sheet
    @torch.no_grad()
    def tidy(s, look, snd): snd = snd.float(); return s.LOUD * torch.nn.functional.normalize(snd - s.usual(look.float()) + 1e-9, dim=1) * (snd.abs().sum(1) > 0).float()[:, None] if s.raw else snd      # what her brain hears
    def fit(s, x, y, U): return (s.near1(s.own(x) - (U[:, None] if s.raw else 0.)) * s.near1(y)[:, None]).sum(2).clamp(min=0)      # how well the own sound of each look goes with the sound y
    @torch.no_grad()
    def hear(""")
r("look, felt, snd = look.float(), felt.float(), snd.float(); u = s.cells(felt[:, :8]); there = ((snd.abs().sum(1) > 0) & (felt[:, :8].abs().sum(1) > 0) & ((lamp <= 0) | s.LITLAID)).float(); Q =", """look, felt, snd = look.float(), felt.float(), snd.float(); u = s.cells(felt[:, :8]); hand = felt[:, :8].abs().sum(1) > 0; y, U = s.tidy(look, snd), s.usual(look); s.U = U; there = ((snd.abs().sum(1) > 0) & hand & ((lamp <= 0) | s.LITLAID | s.hers)).float()
        if s.hers: there = there * (1 - (s.fit(look, y, U).amax(1) - s.fit(felt[:, None, :8], y, U)[:, 0]).clamp(min=0))
        Q =""")
r("        s.hk = (s.near1(s.own(look)) * s.near1(snd)[:, None]).sum(2).clamp(min=0) * ((lamp > 0) & on & (True if deaf is None else ~deaf)).float()[:, None]; s.look, s.lg = look, torch.cat([lg[:, :3].float() + s.heeds[:, None] * s.hk, lg[:, 3:].float()], 1); return s.lg", """        may = (on & (True if deaf is None else ~deaf)).float()[:, None]; s.look, s.lit = look, torch.stack([lamp > 0, lamp <= 0], 1).float()
        if s.hers: mine = s.own(felt[:, :8]); mine = s.LOUD * s.near1(mine - U) if s.raw else mine; new = (y - mine * hand.float()[:, None]) * (snd.abs().sum(1) > 0).float()[:, None]; s.hk = (s.near1(s.own(look) - (U[:, None] if s.raw else 0.)) * new[:, None] / s.LOUD).sum(2).clamp(min=0) * may; h = (s.heeds * s.lit).sum(1)
        else: s.hk = s.fit(look, y, U) * s.lit[:, :1] * may; h = s.heeds
        s.lg = torch.cat([lg[:, :3].float() + h[:, None] * s.hk, lg[:, 3:].float()], 1); return s.lg""")
r("m = torch.nn.functional.normalize(s.own(s.look[torch.arange(s.n, device=s.dev), s.lg[:, :3].argmax(1)]) + 1e-9, dim=1)", "m = torch.nn.functional.normalize(s.own(s.look[torch.arange(s.n, device=s.dev), s.lg[:, :3].argmax(1)]) - s.U + 1e-9, dim=1)")
r("s.heeds = s.heeds + s.HEED * d * s.eh; s.eh = torch.where(on, k * s.eh + (s.hk * (torch.nn.functional.one_hot(a, 4).float() - pr)[:, :3]).sum(1), s.eh)", "e = (s.hk * (torch.nn.functional.one_hot(a, 4).float() - pr)[:, :3]).sum(1); s.heeds = s.heeds + s.HEED * (d[:, None] if s.hers else d) * s.eh; s.eh = torch.where(w if s.hers else on, k * s.eh + (e[:, None] * s.lit if s.hers else e), s.eh)")
r("n = Z['lg'].shape[1]; E = Ear(n);", "n = Z['lg'].shape[1]; raw, hers = 'raw' in sys.argv, 'hers' in sys.argv; E = Ear(n, raw=raw, lamp='hers' if hers else 'ours');")
r("t_('snd', t) * t_('others', t).float()[:, None], t_('lamp', t));", "t_('raw' if raw else 'snd', t) * t_('others', t).float()[:, None], t_('lamp', t));")
r("(E.heeds, Z['heeds'][t])", "(E.heeds, Z['heeds'][t] if hers else Z['heeds'][t][:, 0])")
r("# against load_np.py: python ear_memory.py FILE.npz (what load_np.py wrote with TRACE=FILE.npz, LITLAID=0)", "# against load_np.py: python ear_memory.py FILE.npz [raw] [hers]      (what load_np.py wrote with TRACE=FILE.npz and LITLAID=0 HEEDS=0 ; raw: RAW=1 ; hers: NEWS=2 LITLAID=2 HEEDS=2)")
ast.parse(s); open(f + '.new', 'w', encoding='utf-8', newline='\n').write(s); os.replace(f + '.new', f); print('ok')
