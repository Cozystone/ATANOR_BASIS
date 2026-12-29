# My arm went to posture G and came home; a thing that stood at p0 stands at p1 now.  Of which place is G the posture?  (a) p0, as until now  (b) p1: there my hand had pushed it  (c) a thing's half width before p1, seen from p0: the thing lies in front of my hand.
# Flailing arms, real physics, places known exactly (the body's own picture reading is right within 12 dots in .98); the same touches for all three; then 600 aimed reaches at fresh tables, out and back
import sys, time, numpy as np, torch, torch.nn.functional as F
sys.modules.pop('body', None); import body; A, Hd, Fd = body.A, body.Hd, body.Fd; t0 = time.time(); n = 3000; a = A.Arms(n, 21, threads=4, cloth=True); r = a.r; spot = lambda z: np.stack([Hd.spot(z[:, None, 1 + q:3 + q])[:, 0] for q in a.q], 1); D = []
def fly(goal, arm, P): z = np.stack([a.state(x) for x in P]); hit, end = body.act(a, z, arm, goal); return hit, spot(z), spot(end), np.stack([end[:, 3 + q] for q in a.q], 1)
T = []; tries = 0
for _ in range(6):      # first anything at all, then what made something happen once is done again, not quite the same
    P = a.places(n); goal = A.LO + r.random((n, 3)) * (A.HI - A.LO); arm = r.integers(0, 2, n)
    if T: X = np.concatenate(T); m = r.random(n) < .7; k = r.integers(len(X), size=n); goal[m] = X[k[m], 4:7] + r.normal(size=(m.sum(), 3)) * .2; arm[m] = X[k[m], 7].astype(int)
    hit, S0_, S1_, hz = fly(goal, arm, P); i = np.where(hit >= 0)[0]; T.append(np.concatenate([S0_[i, hit[i]], S1_[i, hit[i]], goal[i], arm[i][:, None], hz[i, hit[i]][:, None]], 1)); tries += n; print(f'touched {len(i)} of {n}; moved by, median {np.median(np.linalg.norm(T[-1][:, :2] - T[-1][:, 2:4], axis=1)):.1f} dots | {time.time() - t0:.0f} s', flush=True)
X = np.concatenate(T); X = X[X[:, 8] > .012]; X = X[r.permutation(len(X))]; p0, p1 = X[:, :2], X[:, 2:4]; d = np.linalg.norm(p1 - p0, axis=1, keepdims=True); u = (p1 - p0) / np.maximum(d, 1e-6); lab = [p0, np.where(d > 8, p1, p0), np.where(d > 8, p1 - np.minimum(12, d) * u, p0)]
P = a.places(600); S = Hd.spot(P); pick = r.integers(0, 3, 600); aim = S[np.arange(600), pick]; z = np.stack([a.state(x) for x in P]); wh = lambda xy: Hd.where(Fd.box(xy)).float()
for many in (150, 400, 1200):
    with torch.enable_grad():
        torch.manual_seed(1); net = body.Hands(3); net.load_state_dict({k: v[:1].expand(3, *v.shape[1:]).clone() for k, v in net.state_dict().items()}); opt = torch.optim.AdamW(net.parameters(), 2e-3, weight_decay=1e-3); W_ = torch.stack([wh(l[:many]) for l in lab]); G = ((torch.from_numpy(X[:many, 4:7]).float() - Hd.MID) / Hd.WID); ar = torch.from_numpy(X[:many, 7]).long()
        for _ in range(3000): k = torch.randint(0, many, (96,)); g = net.post(W_[:, k])[:, torch.arange(96), ar[k]]; loss = F.smooth_l1_loss(g, G[k][None].expand(3, -1, -1), reduction='none').mean((1, 2)).sum(); opt.zero_grad(); loss.backward(); opt.step()
    out = []
    for j, name in enumerate(('p0', 'p1', 'before p1')):
        g = (net.post(wh(aim)[None].expand(3, -1, -1))[j].detach() * Hd.WID + Hd.MID).numpy(); line = []
        for y in (1., 1.1):
            for side in (0, 1): hit, _ = body.act(a, z, np.full(600, side), A.REST + y * (g[:, side] - A.REST)); line.append(hit == pick)
        near = (aim[:, 0] > 160).astype(int); same = [np.where(near == 0, line[2 * k], line[2 * k + 1]).mean() for k in range(2)]; out.append(f'{name}: the arm of that side {same[0]:.3f}, pressing on a tenth {same[1]:.3f}, one of the four would {np.any(line, 0).mean():.3f}')
    print(f'{many} touches | ' + ' | '.join(out) + f' | {time.time() - t0:.0f} s', flush=True)
