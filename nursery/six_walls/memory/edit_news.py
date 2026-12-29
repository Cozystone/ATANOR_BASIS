import sys
def edit(path, pairs):
    t = open(path, encoding='utf-8').read()
    for a, b in pairs: assert t.count(a) == 1, (path, t.count(a), a[:90]); t = t.replace(a, b)
    open(path, 'w', encoding='utf-8', newline='\n').write(t)
L = 'WORK/nursery/night/live/'
edit(L + 'turned.py', [
 ('def step(s, th, d, rate, count=True, now=None):', 'def step(s, th, d, rate, count=True, now=None, floor=None):      # floor (links): the step is never divided by less than this mean squared push (the lead\'s +news)'),
 ('if s.w: quick = ((s.m / s.w) ** 2 / (s.v / s.w).clamp(min=1e-12).sqrt() * s.used)', 'if s.w: v_ = (s.v / s.w).clamp(min=1e-12); quick = ((s.m / s.w) ** 2 / (v_ if floor is None else torch.maximum(v_, floor)).sqrt() * s.used)'),
])
edit(L + 'join_life.py', [
 ('; ..@slow*x  the core\'s own links', "; ..+news  (the lead's, 05:00) neither the surprise of the last minutes nor the step is divided by less than what this brain knew in the rooms of its childhood ; ..@slow*x  the core's own links"),
 ("    return lambda j: push(w, [x.index_select(2, torch.tensor([j], device=DEV)) for x in Z], o, cnt=torch.full((len(w),), 64., device=DEV)).nan_to_num(0, 0, 0)\n",
  "    f_ = lambda j: push(w, [x.index_select(2, torch.tensor([j], device=DEV)) for x in Z], o, cnt=torch.full((len(w),), 64., device=DEV)).nan_to_num(0, 0, 0); m_ = (mk & 1).float(); s_ = lambda x: x.sum((1, 2), keepdim=True); mu = s_(adv * m_) / s_(m_); f_.spread = (s_((adv - mu) ** 2 * m_) / s_(m_)).sqrt()[:, 0, 0]; return f_\n"),
 ("turn_, grow, calm, TURN = many('turn')[:, None], has('grow'), has('+now'), None\n",
  "turn_, grow, calm, TURN = many('turn')[:, None], has('grow'), has('+now'), None; news, S0, V0 = has('+news'), torch.zeros(M, 1, 1, device=DEV), None      # +news: S0 the spread of childhood's surprise, V0 how hard its rooms push every link, four rooms (256 looks) at a time as when living ; both of the brain as it was born into this life\n"),
 ("def many_rooms(plan, k, seed, floors): each = sum(n_ for _, n_ in plan); h_ = min(k, max(1, 768 // (VC * each))); ps_ = [rooms_of([(x_, n_ * h_) for x_, n_ in plan], seed + 7 * i_, floors, th[vs], opts[vs]) for i_ in range(-(-k // h_))]; return lambda j: ps_[j // (h_ * each)](j % (h_ * each))",
  "def many_rooms(plan, k, seed, floors): each = sum(n_ for _, n_ in plan); h_ = min(k, max(1, 768 // (VC * each))); ps_ = [rooms_of([(x_, n_ * h_) for x_, n_ in plan], seed + 7 * i_, floors, th[vs], opts[vs]) for i_ in range(-(-k // h_))]; f_ = lambda j: ps_[j // (h_ * each)](j % (h_ * each)); f_.spread = sum(p_.spread for p_ in ps_) / len(ps_); return f_"),
 ("lives of 64 looks; kept for one brain {TURN.size} numbers beside {th.shape[1]} links; {time.time() - t_:.0f} s', flush=True); del c_, d_\n",
  "lives of 64 looks; kept for one brain {TURN.size} numbers beside {th.shape[1]} links; {time.time() - t_:.0f} s', flush=True)\n"
  "    if bool(news.any()):\n"
  "        t_ = time.time(); born_ = torch.tensor(who_, device=DEV); of_ = lambda x: torch.stack([x[born_ == b].mean(0) for b in range(len(kinds_))])[[kinds_.index((WHO[m], int(dreamt[m]))) for m in range(M)]]; ro_ = torch.randperm(16 * AX, generator=torch.Generator().manual_seed(5)).tolist(); q_ = min(4 * AX, max(12, 192 * len(kinds_) // VC)); V0, long_ = 0., 0.\n"
  "        for j in range(q_): x = sum(c_(ro_[4 * j + i]) for i in range(4)) / 4; n_ = x.square().sum(1, keepdim=True).sqrt(); long_ = long_ + n_ / q_; V0 = V0 + (x * (20. / (n_ + 1e-6)).clamp(max=1.)) ** 2 / q_\n"
  "        S0, V0 = torch.where(news, of_(c_.spread), 0.)[:, None, None], of_(V0) * news[:, None]; print(f'news: childhood\\'s surprise has a spread of {f(S0[:, 0, 0])}, a push of 256 looks there is {f(of_(long_)[:, 0])} long, from {q_ * VC // len(kinds_)} pushes a brain ; {time.time() - t_:.0f} s', flush=True)\n"
  "    del c_, d_\n"),
 ("mu = s2(adv * m_) / s2(m_); ad = (adv - mu) / ((s2((adv - mu) ** 2 * m_) / s2(m_)).sqrt() + 1e-6);",
  "mu = s2(adv * m_) / s2(m_); sd_ = (s2((adv - mu) ** 2 * m_) / s2(m_)).sqrt(); ad = (adv - mu) / (torch.maximum(sd_, S0) + 1e-6); SAID['spread'] += sd_[:, 0, 0]; SAID['n'] += 1;"),
 ("if TURN: TURN.step(th, d, turn_ * LR, count=e_ == 0, now=calm)      # each minute counts once",
  "if TURN: TURN.step(th, d, turn_ * LR, count=e_ == 0, now=calm, floor=V0); SAID['push'] += d.square().sum(1).sqrt().nan_to_num(0, 0, 0) * (e_ == 0); SAID['m'] += e_ == 0      # each minute counts once"),
 ("KEPT_, NOFEEL, SLOW, CHECKED, HELD = ", "SAID = dict(spread=torch.zeros(M, device=DEV), n=0, push=torch.zeros(M, device=DEV), m=0); KEPT_, NOFEEL, SLOW, CHECKED, HELD = "),
 ("    way = th - LAST; SA += way; SB += way ** 2; LAST.copy_(th)\n",
  "    way = th - LAST; SA += way; SB += way ** 2; LAST.copy_(th); print(f'      part {d}: spread of the surprise {f(SAID[\"spread\"] / max(SAID[\"n\"], 1))} | length of a push {f(SAID[\"push\"] / max(SAID[\"m\"], 1))} | way the links went {f(way.norm(dim=1))}', flush=True); SAID = dict(spread=torch.zeros(M, device=DEV), n=0, push=torch.zeros(M, device=DEV), m=0)\n"),
])
