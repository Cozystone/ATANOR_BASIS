L = 'WORK/nursery/night/live/join_life2.py'; t = open(L, encoding='utf-8', newline='').read()
def put(a, b):
    global t; assert t.count(a) == 1, (t.count(a), a[:100]); t = t.replace(a, b)
put("  CUT=1        (12-30 07:00)", """  ..@here      (needs CUT=1 ; seat of memory with the lead, 12-30 07:00, wall 6) it learns at a place only as far as learning comes to something THERE: every visit has a push of its own, weighed before it is lived by what the earlier visits to places that look so have shown: did the way the links went in the last hours (against a self that trails TAU=7 quarter-hours behind) lessen what this place complains of?
               a place never seen: as open as can be ; one where nothing more comes of it: shut but for LEAK ; long not seen: slowly open again.  What a place looks like: the sparse code of the view at the door (na's scene.py), what came of it: one regression on that code (Kalman, 256 x 257 numbers for ever).  Nobody tells it where it is.
               Family: learning progress (Schmidhuber 1991 ; Oudeyer & Kaplan 2007), first order (IDBD, Sutton 1992 ; vSGD, Schaul 2013).   ..@fresh  the simplest twin: only how new the view is, no matter whether anything came of it
  CUT=1        (12-30 07:00)""")
put("def living(z):      # the memory", """GATED, FRESH = has('@here'), has('@fresh'); TOLL = bool((GATED | FRESH).any()); assert CUT or not TOLL, 'a push for every visit: CUT=1'
if TOLL:
    if '../na_check' not in sys.path: sys.path.append('../na_check')
    import scene; EYE = scene.Scene((torch.zeros(1, 1, 1, device=DEV),), {}); WD = 256; HA, HP = torch.zeros(M, WD, device=DEV), torch.eye(WD, device=DEV).repeat(M, 1, 1); LAG = th.clone(); TAU, LOW, HIGH, LEAK, FADE_ = [float(os.environ.get(k_, v_)) for k_, v_ in (('TAU', 7), ('LOW', .05), ('HIGH', .20), ('LEAK', .05), ('HEREFADE', 1 / 512))]; HERE_SAID = torch.zeros(M, 2, 4, device=DEV)
def each(k, q_, st):      # the push of every visit by itself: copies x visits x links
    n_ = len(q_); fold = lambda x: x.index_select(2, q_).movedim(2, 1).reshape(M * n_, x.shape[1], 1, *x.shape[3:]).contiguous(); o = opts.repeat_interleave(n_); z = [fold(x) for x in k]; return push(th.repeat_interleave(n_, 0), z, o, cnt=(z[6] & 1).sum((1, 2)).float(), nofeel=NOFEEL.repeat_interleave(n_), start={a_: v.index_select(1, q_).reshape(M * n_, 1, *v.shape[2:]).contiguous() for a_, v in st.items()}).view(M, n_, -1)
def living(z):      # the memory""")
put("    for e_ in range(EP):\n", """    if TOLL:      # before anything of these visits is learnt from: how far each door is open
        door = EYE.code(X[:, 0, :, :24].reshape(M, n, 3, 8)); hope = 1 + torch.einsum('mnw,mw->mn', door, HA); new_ = torch.einsum('mnw,mwv,mnv->mn', door, HP, door); wide_ = torch.where(GATED[:, None], ((hope - LOW) / (HIGH - LOW)).clamp(LEAK, 1), torch.where(FRESH[:, None], new_.clamp(LEAK, 1), 1.)); gone_ = th - LAG; span_ = (TURN.turn(gone_).square() / TURN.W.clamp(min=1e-30)).sum(1).sqrt().clamp(min=1e-12); at_h = (q[:, 0, :, 55].round() == ord(HERE_)).float()
    for e_ in range(EP):
""")
put("            d = push(th, [x.index_select(2, q_) for x in Z], opts,", """            if TOLL:
                g_ = each(Z, q_, START); g_ = torch.where(g_.square().sum(2, keepdim=True).isfinite(), g_, torch.zeros_like(g_)); d = g_.mean(1); dw = (g_ * wide_[:, q_, None]).mean(1); cl = (20. / (d.square().sum(1, keepdim=True).sqrt() + 1e-6)).clamp(max=1.); d, dw = d * cl, dw * cl
                if bool(FROZEN.any()): d, dw = d.masked_fill(FROZEN, 0.), dw.masked_fill(FROZEN, 0.)
                old_ = th[:, CORE[0]] if slow_ else None; TURN.step(th, dw, turn_ * LR, count=False, now=calm, floor=V0)
                if e_ == 0:
                    TURN.step(th, d, 0. * LR, count=True, floor=V0); SAID['push'] += dw.square().sum(1).sqrt(); SAID['m'] += 1
                    for i_, v_ in enumerate(q_.tolist()):      # what came of it here: does the way of the last hours lie down the slope of this visit?
                        t_v = TURN.turn(g_[:, i_]); came_ = (-(g_[:, i_] * gone_).sum(1) / span_ / (TURN.W * t_v * t_v).sum(1).sqrt().clamp(min=1e-12)).clamp(-1, 1); c_ = door[:, v_]; Pc = torch.bmm(HP, c_[:, :, None])[:, :, 0]; k_ = Pc / (1 + (c_ * Pc).sum(1, keepdim=True)); err = came_ - 1 - (HA * c_).sum(1); HA += k_ * err[:, None]; HP -= k_[:, :, None] * Pc[:, None]; HA *= 1 - FADE_; HP += FADE_ * (torch.eye(WD, device=DEV) - HP)
                        for w_, on_ in ((0, at_h[:, v_]), (1, 1 - at_h[:, v_])): HERE_SAID[:, w_] += torch.stack([on_, on_ * wide_[:, v_], on_ * came_, on_ * new_[:, v_]], 1)
                if slow_: th[:, CORE[0]] = old_ + (th[:, CORE[0]] - old_) * torch.where(SLOW > 0, SLOW, torch.ones_like(SLOW))
                continue
            d = push(th, [x.index_select(2, q_) for x in Z], opts,""")
put("def plan(d):      # the visits of part d", """    if TOLL: LAG.lerp_(th, 1 / TAU)
def plan(d):      # the visits of part d""")
put("    if d % EVEN == 0:      # evening\n", """    if TOLL: hs = HERE_SAID / HERE_SAID[:, :, :1].clamp(min=1); print(f'      doors: how far open, at home {f(hs[:, 0, 1])} outside {f(hs[:, 1, 1])} | did the last hours help here, at home {f(hs[:, 0, 2])} outside {f(hs[:, 1, 2])} | how new the view, at home {f(hs[:, 0, 3])} outside {f(hs[:, 1, 3])}', flush=True); HERE_SAID.zero_()
    if d % EVEN == 0:      # evening
""")
compile(t, L, 'exec'); open(L, 'w', encoding='utf-8', newline='').write(t); print('written')
