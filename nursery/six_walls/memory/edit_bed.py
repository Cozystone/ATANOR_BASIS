def edit(path, pairs):
    t = open(path, encoding='utf-8').read()
    for a, b in pairs: assert t.count(a) == 1, (path, t.count(a), a[:90]); t = t.replace(a, b)
    open(path, 'w', encoding='utf-8', newline='\n').write(t)
L = 'WORK/nursery/night/live/'
edit(L + 'join_life2.py', [
 ("nightly, hands, AT_HOME,", "abed = has('+bed'); nightly, hands, AT_HOME,"),
 (" = has('+night'), has('+hand'), float(", " = has('+night') | has('+bed'), has('+hand'), float("),
 ("WALK = WALK or nights.Walk(TURN); far_ = nights.night(J, OP, E.named, th, TURN, nights.of_the_day(X_, C_, int(os.environ.get('NMANY', 32)), ng), NSTEPS,",
  "WALK = WALK or nights.Walk(TURN); far_ = nights.night(J, OP, E.named, th, TURN, asleep(X_, C_, int(os.environ.get('NMANY', 32))), NSTEPS,"),
 ("@torch.no_grad()\ndef learn(L, Dm, states=None):", """def asleep(X, chances, n):      # what is dreamt of tonight: moments of the day (+night), or, with nothing written down (+bed), what it saw last at home, its three things dealt anew at any belly, and what it would do there now with the memory of this evening ; the empty mind is to do the same
    day_ = nights.of_the_day(X, chances, n, ng)
    if not bool(abed.any()): return day_
    C.send('state'); full = tuple(x.to(DEV) for x in torch.load(io.BytesIO(C.recv()), weights_only=False)[0]); me = {k: v.clone() for k, v in E.named(th).items()}; view = X[-1, :, :24].reshape(M, 3, 8)
    def scenes(k): q = torch.rand(M, n, 3, generator=g, device=DEV).argsort(2); x = torch.zeros(M, 1, n, 51, device=DEV); x[:, 0, :, :24] = view[:, None].expand(M, n, 3, 8).gather(2, q[..., None].expand(M, n, 3, 8)).flatten(2); x[:, 0, :, 32] = torch.rand(M, n, generator=g, device=DEV) * .8 + .2; return x
    now_ = nights.as_i_am_now(J, OP, me, full, scenes); b_ = abed.view(-1, 1, 1, 1)
    def dream(k): (x1, w1), (x2, w2) = day_(k), now_(k); return torch.where(b_, x2, x1.to(DEV)), torch.where(b_, w2, w1.to(DEV))
    return dream
@torch.no_grad()
def learn(L, Dm, states=None):"""),
 ("import sys, os, time, subprocess, re; ARG", "import sys, os, io, time, subprocess, re; ARG"),
 ("  CUT=1        (12-30 07:00)", "  ..+bed       (12-30 07:20, asked for by the judge: nothing written down) as +night, but no look of the day is kept for it: she dreams of what she saw last at home, its things dealt anew, at any belly, and the empty mind learns to do what she would do there now with the memory of this evening (nights.as_i_am_now ; ga's form that stores nothing)\n  CUT=1        (12-30 07:00)"),
 # the measure of childhood is taken once for a birth and a form of the brain, and kept in a file
 ("    c_, d_ = many_rooms([(k, 1) for k in CHILD], AX, 910001, (.2,)), many_rooms([('~', 16)], AX, 910002, (0., .2)) if bool(dreamt.any()) else None; who_ = [kinds_.index(k_) for k_ in vk]\n",
  "    KEPT_AXES = [f\"night/live/axes/{os.environ.get('GIFTDIR', 'plain')}_{re.search(r'_(\\d+)_u', FILES[b_]).group(1) if re.search(r'_(\\d+)_u', FILES[b_]) else 'x'}_{AX}.pt\" for b_, _ in kinds_]; HAVE = bool(news.all()) and not bool(dreamt.any()) and all('_x_' not in x and os.path.exists(x) for x in KEPT_AXES)\n"
  "    if HAVE:\n"
  "        k_ = [torch.load(x, map_location=DEV) for x in KEPT_AXES]; who_ = list(range(len(kinds_))); ix_ = [kinds_.index((WHO[m], 0)) for m in range(M)]; TURN = turned.Turned.__new__(turned.Turned); st_k = lambda k: [torch.stack([z['turn'][k][i] for z in k_]) for i in range(len(k_[0]['turn'][k]))] if isinstance(k_[0]['turn'][k], list) else torch.stack([z['turn'][k] for z in k_]) if torch.is_tensor(k_[0]['turn'][k]) else k_[0]['turn'][k]; [setattr(TURN, k, st_k(k)) for k in k_[0]['turn']]; [setattr(TURN, k, v) for k, v in k_[0]['rest'].items()]; TURN.at = [tuple(z) for z in TURN.at]; TURN.ix = TURN.ix.to(DEV); TURN.M = len(kinds_); TURN.deal(ix_); LIVES_ = [z['lives'] for z in k_]; S0, V0 = torch.stack([z['S0'] for z in k_])[ix_][:, None, None], torch.stack([z['V0'] for z in k_])[ix_]; print(f'turned rule: the measure of {len(k_)} births as it was kept in {KEPT_AXES} ; childhood\\'s surprise has a spread of {f(S0[:, 0, 0])} ; {time.time() - t_:.0f} s', flush=True)\n"
  "    else:\n"
  "      c_, d_ = many_rooms([(k, 1) for k in CHILD], AX, 910001, (.2,)), many_rooms([('~', 16)], AX, 910002, (0., .2)) if bool(dreamt.any()) else None; who_ = [kinds_.index(k_) for k_ in vk]\n"),
])
t = open(L + 'join_life2.py', encoding='utf-8').read(); a = t.index("    TURN = turned.Turned(E, 16 * AX, c_ if d_ is None"); b = t.index("    del c_, d_\n", a) + len("    del c_, d_\n"); block = t[a:b]
block = ''.join('  ' + x + '\n' for x in block.rstrip('\n').split('\n')).replace('      del c_, d_\n', """      if bool(news.all()) and not bool(dreamt.any()):      # one birth, one file: whatever the rule needs of childhood
        os.makedirs('night/live/axes', exist_ok=True)
        for q_, (b_, _) in enumerate(kinds_):
            m_ = WHO.index(b_); one_ = lambda v: [x[m_].cpu().clone() for x in v] if isinstance(v, list) else v[m_].cpu().clone() if torch.is_tensor(v) else v; torch.save(dict(turn={k: one_(v) for k, v in TURN.state().items()}, rest=dict(damp=TURN.damp, long=TURN.long, keep=TURN.keep, rho0=TURN.rho0, top=TURN.top, free=TURN.free, at=TURN.at, ix=TURN.ix.cpu()), S0=S0[m_, 0, 0].cpu(), V0=V0[m_].cpu(), lives=LIVES_[q_]), KEPT_AXES[q_])
      del c_, d_
""")
t = t[:a] + block + t[b:]; open(L + 'join_life2.py', 'w', encoding='utf-8', newline='\n').write(t)
