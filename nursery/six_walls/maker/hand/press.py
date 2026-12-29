"""Why does the hand still miss one in six?  Does it stop short (then pressing on a little helps), or are there places it cannot get to?"""
import sys, numpy as np, torch, arms as A, hand as Hd
a = A.Arms(1024, 777); films = np.load(Hd.EYE + 'l2_pic.npy', mmap_mode='r'); P, B, who = Hd.looks_at(a, films, 1024); ok = (who >= 0).any(1); pick = np.array([a.r.choice(np.where(w >= 0)[0]) if o else 0 for w, o in zip(who, ok)]); i = np.arange(len(P)); want = who[i, pick]
for d in sys.argv[1:]:
    h = Hd.Hand(); h.load_state_dict(torch.load(Hd.HERE + d, weights_only=True))
    with torch.no_grad(): g, s = h(B[i, pick]); g, s = g.numpy(), s.sigmoid().numpy()
    arm = s.argmax(1); out = []
    for y in (1., 1.03, 1.06, 1.1, 1.15, 1.2): hit, _ = a.stretch(P, arm, np.clip(A.REST + y * (g[i, arm] - A.REST), A.LO - .5, A.HI + .5)); out.append(f'{y}: {(hit == want)[ok].mean():.3f} (wrong one {((hit != want) & (hit >= 0))[ok].mean():.3f})')
    other, _ = a.stretch(P, 1 - arm, g[i, 1 - arm]); first, _ = a.stretch(P, arm, g[i, arm]); x = P[i, want.clip(0)]; miss = ok & (first != want); print(d, '| pressed on by', ' '.join(out), '| either arm would do', round(((first == want) | (other == want))[ok].mean(), 3)); print('   misses by place: left-right', [round(miss[(x[:, 0] >= l) & (x[:, 0] < r)].mean(), 2) for l, r in ((-.24, -.12), (-.12, 0), (0, .12), (.12, .24))], 'near-far', [round(miss[(x[:, 1] >= l) & (x[:, 1] < r)].mean(), 2) for l, r in ((-.17, -.06), (-.06, .06), (.06, .17))])
