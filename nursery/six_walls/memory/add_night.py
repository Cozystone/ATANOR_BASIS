# (12-30 04:58, seat 기억) the words +night and +hand, and a home that stays, for the uncut day (asked for by the lead: board, day, night and belief in one copy).  Everything is as before where they are not asked for.
def edit(p, pairs):
    t = open(p, encoding='utf-8', newline='').read()
    for a, b in pairs:
        assert t.count(a) == 1, (p, t.count(a), a[:90]); t = t.replace(a, b)
    open(p, 'w', encoding='utf-8', newline='').write(t)
edit('flock.py', [
 ("OP = gift.OP if FOOD else 1901858568;", "CHANCES, HAND = os.environ.get('CHANCES') == '1', os.environ.get('HAND') == '1'; OP = gift.OP if FOOD else 1901858568;"),
 ("        brain, visits = got; p =", "        if got[0] == 'shift': I.WORLDS['\\u2302'].come_other(got[1]); continue\n        brain, visits = got; bel, seen_ = 0., 0; p ="),
 ("w.store = store[ix].clone(); ws.append((ix, w))", "w.store = store[ix].clone(); hasattr(w, 'came') and w.came(ix); ws.append((ix, w))"),
 ("reshape(M, -1)] if FOOD else [])], 1))", "reshape(M, -1)] if FOOD else []), *([lp.exp()] if CHANCES else [])], 1))\n                if HAND and t >= 8: bel, seen_ = bel + J.belief(p, st[5][..., J.GB:J.GB + J.G1]).reshape(M, -1), seen_ + 1"),
 ("c.send((torch.stack(line, 1).numpy(), fed.numpy()))", "c.send((torch.stack(line, 1).numpy(), fed.numpy(), *(((bel / seen_).numpy(),) if HAND else ())))")])
edit('flock_life.py', [
 ("  dreamK*x     the same in the true rooms", "  ..+night     (needs turn) every evening the links learn to do with an EMPTY memory what was done at home that day with a full one: NSTEPS pulls (60) of rate NRATE (1e-4), nights.py, the law of the night is ga's; the moments of the day at home are kept till then and no longer.  HOME=.25: that share of the visits is at home, roomTie.py: one of three things hurts there, which one belongs to the copy and stays; SHIFT=n: after n evenings another one\n  ..+hand      (needs the board of pairs) every evening how much each voice is believed before anything is felt leans to how much it was believed that day (na's hand.py: ETA .5, MIX .8)\n  dreamK*x     the same in the true rooms"),
 ("AX = int(os.environ.get('AX', 12)); c_, d_", "AX = int(os.environ.get('AX', 12)); c_, d_"),
 ("turn_, grow, calm, TURN = many('turn')[:, None], has('grow'), has('+now'), None\n", """turn_, grow, calm, TURN = many('turn')[:, None], has('grow'), has('+now'), None
nightly, hands, AT_HOME, SHIFT, NSTEPS, NRATE, HERE_ = has('+night'), has('+hand'), float(os.environ.get('HOME_', 0)), int(os.environ.get('SHIFT', 0)), int(os.environ.get('NSTEPS', 60)), float(os.environ.get('NRATE', 1e-4)), '\\u2302'; CH4 = 4 if bool(nightly.any()) else 0; os.environ.update(CHANCES='1' if CH4 else '0', HAND='1' if bool(hands.any()) else '0'); DAYBOOK, WALK, BELIEF = [], None, []
if AT_HOME: import roomTie
if CH4: import nights; assert AT_HOME and bool((turn_[nightly] > 0).all()); ng = torch.Generator().manual_seed(DICE + 5)
if bool(hands.any()):
    at_ = lambda k: slice(*E.OFF[k][:2]); ETA, MIX = float(os.environ.get('ETA', .5)), float(os.environ.get('MIX', .8))
    def voices(): x = torch.cat([th[:, at_('bank.trust')][:, 1:], th[:, at_('pair.trust')]], 1); return torch.cat([x, x.logsumexp(1, keepdim=True) + th[:, at_('bank.old')][:, 1:]], 1)
    BASE = voices().softmax(1); PI = BASE.clone()
    def lean(Q, who): L_ = ((1 - MIX) * BASE + MIX * Q).log(); w_ = who[:, None]; a_, b_, c_ = at_('bank.trust'), at_('pair.trust'), at_('bank.old'); th[:, a_.start + 1:a_.stop] = torch.where(w_, L_[:, :J.GB], th[:, a_.start + 1:a_.stop]); th[:, b_] = torch.where(w_, L_[:, J.GB:J.GV], th[:, b_]); th[:, c_.start + 1:c_.stop] = torch.where(w_, L_[:, J.GV:] - L_[:, :J.GV].logsumexp(1, keepdim=True), th[:, c_.start + 1:c_.stop])
def at_home(tag):      # what the empty mind goes to at home, of its touches: on what hurts there, on what hurts at the next copy's; how often it rests
    q = roomTie.asked(J, OP, E.named(th)).cpu(); i_ = torch.arange(M); b_ = roomTie.bad_of(i_).cpu(); t_ = q[:, :3].sum(1).clamp(min=1e-6); print(f'      at home with an empty mind, {tag}: of the touches on what hurts here {f(q[i_, b_] / t_)} | on what hurts at the next one\\'s {f(q[i_, (b_ + 1) % 3] / t_)} (lot .33) | rests {f(q[:, 3])}', flush=True); return q
"""),
 ("*((q[..., 59:].contiguous(),) if FOOD else ())", "*((q[..., 59:q.shape[-1] - CH4].contiguous(),) if FOOD else ())"),
 ("    V = PART // 64; rg =", "    V = PART // 64; home_ = lambda vs: vs if not AT_HOME else [HERE_ * M if int((i_ + 1) * AT_HOME) > int(i_ * AT_HOME) else v_ for i_, v_ in enumerate(vs)]; rg ="),
 ("return [''.join(child[j]", "return home_([''.join(child[j]"),
 ("for i, j in [(i, o[i]) for i in torch.randperm(V, generator=rg).tolist()]]", "for i, j in [(i, o[i]) for i in torch.randperm(V, generator=rg).tolist()]])"),
 ("    for i in range(S):\n        if i == 0: C.send(", "    if SHIFT and d == SHIFT * EVEN + 1: C.send(('shift', 1)); roomTie.SHIFT[0] = 1; print('      from here on another thing hurts at home, and what hurt feeds', flush=True)\n    home = np.zeros((M, 3)); homen = 0\n    for i in range(S):\n        if i == 0: C.send("),
 ("        L, y = C.recv()\n", "        L, y, *more_ = C.recv(); BELIEF += more_\n"),
 ("        fed += y; o_ = np.isin(L[..., 55].astype(int), [ord(c) for c in CHILD])\n        for j, w in enumerate((~o_, o_)):", "        fed += y; o_ = np.isin(L[..., 55].astype(int), [ord(c) for c in CHILD]); h_ = L[0, :, 55].astype(int) == ord(HERE_)\n        if h_.any(): home += np.stack([L[:, h_, 56].sum(1), (L[:, h_, 51] == 3).sum(1), np.full(M, h_.sum())], 1)\n        if h_.any() and CH4: DAYBOOK.append((L[:, h_, :51].copy(), L[:, h_, -4:].copy()))\n        for j, w in enumerate((~o_ & ~h_, o_)):"),
 ("        if TURN and bool(grow.any()): TURN.evening(grow)\n", """        if TURN and bool(grow.any()): TURN.evening(grow)
        if bool(hands.any()): b_ = torch.from_numpy(np.mean(BELIEF, 0)).to(DEV); BELIEF.clear(); PI = ((1 - ETA) * PI + ETA * b_).clamp(min=1e-3 / PI.shape[1]); PI /= PI.sum(1, keepdim=True); lean(PI, hands); print('      believed most, copy by copy:', ' / '.join(' '.join(f'{([str(z_) for z_ in range(J.GB)] + J.PAT + ["old"])[k_]} {float(PI[m_, k_]):.2f}' for k_ in PI[m_].argsort(descending=True)[:3].tolist()) for m_ in hands.nonzero()[:, 0].tolist()), flush=True)
        if AT_HOME: at_home('before the night')
        if CH4: X_, C_ = (torch.from_numpy(np.concatenate(z_, 1)).transpose(0, 1).to(DEV) for z_ in zip(*DAYBOOK)); DAYBOOK.clear(); WALK = WALK or nights.Walk(TURN); far_ = nights.night(J, OP, E.named, th, TURN, nights.of_the_day(X_, C_, int(os.environ.get('NMANY', 32)), ng), NSTEPS, NRATE, which=nightly, walk=WALK); print(f'      night, from {len(X_)} looks at home: how far an empty mind is from what was done, first {f(far_[0])} last {f(far_[1])}', flush=True); at_home('after the night')
"""),
 ("| belly empty {f(fed / PART)}", "' + (f'at home fed {f(home[:, 0] / home[:, 2])} rests {f(home[:, 1] / home[:, 2])} ' if AT_HOME else '') + f'| belly empty {f(fed / PART)}")])
