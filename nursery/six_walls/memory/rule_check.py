"""(seat 기억, 12-30 07:55) Does the rule for one child (rule_join.py, for life_home/home4.py) do what the learner of the flock does (night/live/join_life2.py with one copy)?  The flock's learner wrote down everything it learnt from (WITNESS) ; the rule is told the same looks one by one, with the same dice, and the links are compared after every learning and after every night.      python rule_check.py WITNESS BRAIN"""
import os, sys, types, torch; os.chdir('WORK/nursery'); sys.dont_write_bytecode = True; W, F = sys.argv[1:3]; sys.path[:0] = ['fast9', '.', 'gates', 'body', 'night/live']; sys.path += ['../na_check', '../memory_seat', '../life_home']; sys.argv = ['x', '-']
import gift; torch.cuda.set_per_process_memory_fraction(1.2 / (torch.cuda.get_device_properties(0).total_memory / 2 ** 30)); import rule_join as R
z = torch.load(W, map_location='cpu', weights_only=False); s = R.Learner(F, 2e-5); D = R.DEV; f = 'night/live/axes/check.axes'; os.path.exists(f) and os.remove(f); s.axes(f); s.g.set_state(z[0][1].cpu()); s.ng.set_state(z[0][2].cpu()); print('the links at the start apart by', float((s.th.cpu() - z[0][3]).abs().max()), flush=True); looks = 0; trusted, was = R.J.trusted, s.th.clone()
R.J.trusted = lambda st: st      # here what every voice was heard comes from the witness
for x in z[1:]:
    if x[0] == 'span':
        L = torch.from_numpy(x[1])[0].to(D)
        for t in range(len(L)):
            q = L[t]
            if t % 256 == 0: assert s.t == looks; s.heads[s.t] = {k: v.to(D) for k, v in x[2][t // 64 if len(x[2]) > 2 else t // 256].items()}
            s.lived(torch.cat([q[:55], q[58:59]])); s.more.append(q[59:-4][None]); s.more = s.more[-768:]; s.own = q[-4:][None]; looks += 1
            if int(q[55].round()) == ord('\u2302'): s.moment(q[:51], None)
        s.learn(); a = s.th.cpu() - x[3]; print(f'span: learnings {s.n}, the way gone {float((s.th - was).norm()):.4f}, the two apart {float(a.norm()):.2e} (largest link {float(a.abs().max()):.1e})', flush=True)
    else: s.bed(); a = s.th.cpu() - x[2]; print(f'night, from {s.seen} looks at home: far first {s.told_[0]:.3f} ({float(x[1][0][0]):.3f}) last {s.told_[1]:.3f} ({float(x[1][1][0]):.3f}) ; the way gone {float((s.th - was).norm()):.4f}, the two apart {float(a.norm()):.2e}', flush=True); s.night(True)
k = s.keep(); s2 = R.Learner(F, 2e-5); s2.axes(f); s2.back(k); print('put off and on again: links apart', float((s2.th - s.th).abs().max()), '| measure apart', float((s2.T.F - s.T.F).abs().max()), float((s2.T.W - s.T.W).abs().max()), flush=True); os.remove(f)
