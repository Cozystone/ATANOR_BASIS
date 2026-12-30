"""(seat 기억, 12-30 08:58) as rule_check.py, for whichever rule is named in RULE (rule_join or rule_dusk): the flock's learner wrote down everything it lived and the links after every learning (WITNESS) ; the child's rule is told the same looks one by one through the very sockets one_child.py uses (waking, lived, held, moment), with the same dice.      RULE=rule_dusk python rule_check2.py WITNESS BRAIN"""
import os, sys, types, torch; os.chdir('WORK/nursery'); sys.dont_write_bytecode = True; W, F = sys.argv[1:3]; sys.path[:0] = ['fast9', '.', 'gates', 'body', 'night/live']; sys.path += ['../na_check', '../memory_seat', '../life_home']; sys.argv = ['x', '-']
import gift; torch.cuda.set_per_process_memory_fraction(1.2 / (torch.cuda.get_device_properties(0).total_memory / 2 ** 30)); import rule_join; R = __import__(os.environ.get('RULE', 'rule_join')); fam = lambda x: float(x.norm())
z = torch.load(W, map_location='cpu', weights_only=False); f = 'night/live/axes/check3.axes'; [os.path.exists(x) and os.remove(x) for x in (f, f[:-5] + '.day', f[:-5] + '.heads')]
def child(): s = R.Learner(F, 2e-5); s.axes(f); return s
s = child(); D = R.DEV; s.g.set_state(z[0][1].cpu()); s.ng.set_state(z[0][2].cpu()); print('the links at the start apart by', float((s.th.cpu() - z[0][3]).abs().max()), flush=True); real_ = R.J.trusted; R.J.trusted = lambda st: st if torch.is_tensor(st) else real_(st); was = s.th.clone(); k_ = 0; real_pack = R.kept_board.pack; nights = sum(x[0] == 'night' for x in z)
for x in z[1:]:
    if x[0] == 'span':
        L = torch.from_numpy(x[1])[0].to(D)
        for t_, q in enumerate(L):
            if t_ % 64 == 0: HEAD_ = {k: v.to(D) for k, v in x[2][t_ // 64].items()}; R.kept_board.pack = lambda st, J_: HEAD_ if isinstance(st, str) else real_pack(st, J_); s.waking(types.SimpleNamespace(st='then'))
            lp = q[-4:].clamp(min=1e-30).log()[None]; b, l = types.SimpleNamespace(st=q[59:-8]), types.SimpleNamespace(lg=lp + q[-8:-4][None], own_lg=lp); s.lived(torch.cat([q[:55], q[58:59]])); s.held(b, l)
            if int(q[55].round()) == ord('\u2302'): s.moment(q[:51], None)
        s.learn()
        if k_ == 0 and s.t % 512 == 0 and s.t // 512 == 1: s2 = child(); s2.back(torch.load(__import__('io').BytesIO((lambda y: (torch.save(s.keep(), y), y.getvalue())[1])(__import__('io').BytesIO())), weights_only=False)); s = s2; print('put off and on again in the middle of the day', flush=True)
    else: s.bed(); a = s.th.cpu() - x[2]; k_ += 1; print(f'evening {k_} of {nights}: far first {s.told_[0]:.3f} ({float(x[1][0][0]):.3f}) last {s.told_[1]:.3f} ({float(x[1][1][0]):.3f}) ; the way gone {fam(s.th - was):.4f}, the two apart {fam(a):.2e} (largest link {float(a.abs().max()):.1e})', flush=True); s.night(True)
s2 = child(); s2.back(s.keep()); print('put off and on again: links apart', float((s2.th - s.th).abs().max()), '| measure apart', float((s2.T.F - s.T.F).abs().max()), float((s2.T.W - s.T.W).abs().max()), flush=True); [os.path.exists(x) and os.remove(x) for x in (f, f[:-5] + '.day', f[:-5] + '.heads')]
