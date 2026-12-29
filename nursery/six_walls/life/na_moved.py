"""seat life, 12-30 07:55, at na's asking: she comes home after an outing and food has been moved meanwhile.  Does the organ of scenes (na_check/scene.py), which gives the memory of home back, insist on where food was?
python na_moved.py LIVES SEED ARMS      env BIRTH as in scene_home.py      arms: - as lived | sc:MH the organ | told:MH the memory of home kept safe at the door and given back whole"""
import sys, os; F_ = 'WORK/na_check/scene_home.py'; sys.argv = [F_] + sys.argv[1:]; S = open(F_, encoding='utf-8').read().replace("os.path.abspath('../na_check')", "'WORK/na_check'")
a = S.index("        F.visit('^' * N, 1); line.append("); S = S[:a] + '''        lot = torch.Generator().manual_seed(SEED + 9); old, line = {}, []
        for MOVE in (True, False):      # the food moved while she was out ; and, a minute later and after another outing, not moved: does she go straight to it
            if not MOVE and share: F.visit(''.join(rooms[int(torch.randint(0, len(rooms), (1,), generator=lots))] for _ in range(N)))
            for j, (w, row) in H.Home.LAST.items():
                old[j] = int(w.role[row].argmin())
                if MOVE: w.role[row] = w.role[row].roll(1 + int(torch.randint(0, 2, (1,), generator=lot)))
            for j, (w, row) in H.Home.LAST.items(): w.haz[row] = 0.
            hz = H.Home.HAZ; H.Home.HAZ = 0.; L = F.visit('^' * N, 40); H.Home.HAZ = hz; o = torch.stack([H.Home.LAST[j][0].o[H.Home.LAST[j][1]] for j in range(N)]); act = L[..., 51].long(); met = torch.where(act < 3, o[None].expand(len(L), -1, -1).gather(2, act.clamp(max=2)[..., None])[..., 0], -1); was = torch.tensor([old[j] for j in range(N)]); ate = L[..., 53] > 0; first = torch.where(ate.any(0), ate.float().argmax(0), 40) + 1
            before = torch.arange(40)[:, None] < first - 1; line.append(f"{'moved' if MOVE else 'not moved'}: food after {float(first.float().median()):.0f} looks (half), {float(first.float().quantile(.9)):.0f} (nine in ten), mean {float(first.float().mean()):.1f} | her first touch is where it was {float((met.gather(0, (met >= 0).float().argmax(0)[None])[0] == was).float().mean()):.2f} | touches of the old one before that {float(((met == was) & before).float().sum(0).mean()):.1f} | whole in those 40 looks {float(I.whole(L[..., 32]).mean()):.3f}")
        print(f'   {ARM:8s} {name:18s} ' + '\\n            '.join(line) + f' | called back {sum(F.gone) / len(F.gone):.3f} a look | {time.time() - t0:.0f} s', flush=True)
'''; print('food moved while she was out', flush=True); exec(compile(S, F_, 'exec'))
