# A newborn's hand learns slowly because it learns only from touching: one flail in twenty meets something, so 28 minutes bring 95 to 375 lessons (150 would do for .80).  An infant of two months also LOOKS AT ITS HAND while it is out, and feels in its own joints that something is in the way.
# So: while the arm is out one more picture; the far end of what is new in it is where my hand is; and if my joints did not get as far as I told them, my hand is on something hard (the table or a thing): then this posture is the posture of that place.  Every flail that ends on the table is a lesson, no thing needed.
# How the place where I SEE my hand lies to the place where a thing is when I touch it: a straight map for either arm from the few true touches.  Given: whose end is the hand (the end farthest from where my arm comes in).
import sys, time, numpy as np, torch, torch.nn.functional as F, mujoco, cv2
sys.modules.pop('body', None); import body; A, Hd, Fd, Ch = body.A, body.Hd, body.Fd, body.Ch; t0 = time.time(); n = 64; a = A.Arms(n, 31, threads=4, cloth=True); r = a.r; m = a.m; L = np.load(Hd.EYE + 'l2_pic.npy', mmap_mode='r'); spot = lambda z: np.stack([Hd.spot(z[:, None, 1 + q:3 + q])[:, 0] for q in a.q], 1)
site = [m.site(f'{s}/gripper').id for s in ('left', 'right')]; cam = np.array([0, -.42, .62]); f_ = np.array([0, .02, 0.]) - cam; f_ /= np.linalg.norm(f_); x_ = np.cross(f_, [0, 0, 1]); x_ /= np.linalg.norm(x_); y_ = np.cross(-f_, x_); k_ = A.H / 2 / np.tan(np.radians(21)); proj = lambda p: np.array([A.W / 2 + k_ * ((p - cam) @ x_) / ((p - cam) @ f_), A.H / 2 - k_ * ((p - cam) @ y_) / ((p - cam) @ f_)])
def fly(z, arm, goal):      # -> what was met first, how all stands while the arm is out, and when it is home again
    k = len(z); go = np.repeat(a.c0[None], k, 0); go[np.arange(k)[:, None], a.U[arm]] = goal; t = np.arange(1, A.SUB + A.STAY + 1) / A.SUB; w = np.concatenate([np.minimum(1, t), np.maximum(0, 1 - t)])[None, :, None]; st, on = a.pool.rollout(m, a.d, z, a.c0 + (go - a.c0)[:, None] * w); on = on.reshape(k, len(t) * 2, 3, 2)[np.arange(k), :, :, arm] > 0; hit = np.where(on.any((1, 2)), on[np.arange(k), on.any(2).argmax(1)].argmax(1), -1); st = st.reshape(k, len(t) * 2, -1); end = z.copy()
    for q in a.q: end[:, 1 + q:8 + q] = st[:, -1, 1 + q:8 + q]
    return hit, st[:, len(t) - 1], end
def far_end(X0, X1, arm):      # where is my hand?  Of what is new in the picture and as dark and grey as my own arms, the lowest end: my fingers hang down (given)
    d = np.abs(X0.astype(np.int16) - X1).max(2) > 26; hi, lo = X1.max(2).astype(int), X1.min(2).astype(int); on = (d & (hi < 78) & (hi - lo < 24)).astype(np.uint8); on = cv2.morphologyEx(cv2.morphologyEx(on, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8)), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)); c, lab, st, _ = cv2.connectedComponentsWithStats(on, connectivity=8); big = [q for q in range(1, c) if st[q, 4] >= 60]
    if not big: return None
    v, u = np.where(np.isin(lab, big)); far = v >= v.max() - 4; return np.array([np.median(u[far]), v[far].mean()])
R = []; pic = 0.
for _ in range(20):
    P = a.places(n); z = np.stack([a.state(x) for x in P]); arm = r.integers(0, 2, n); goal = A.LO + r.random((n, 3)) * (A.HI - A.LO); H_ = np.array(R) if R else np.zeros((0, 20)); H_ = H_[H_[:, 4] > .1] if len(H_) else H_
    if len(H_): m_ = r.random(n) < .7; k = r.integers(len(H_), size=n); goal[m_] = np.clip(H_[k[m_], :3] + r.normal(size=(m_.sum(), 3)) * .25, A.LO, A.HI); arm[m_] = H_[k[m_], 3].astype(int)      # what ended on something hard is done again, not quite the same
    hit, out, end = fly(z, arm, goal); S0_ = spot(z)
    for i in range(n):
        c = Fd.cloth(r, L); a.lay(c); fl, t_ = r.integers(len(L)), r.integers(5); sk = [L[fl, j, t_] for j in range(3)]; t1 = time.time(); X0, Xo, X1 = a.picture(None, sk, z[i]), a.picture(None, sk, out[i]), a.picture(None, sk, end[i]); mujoco.mj_setState(m, a.show, out[i], A.STATE); mujoco.mj_forward(m, a.show); g3 = a.show.site_xpos[site[arm[i]]].copy(); pic += time.time() - t1; tip = far_end(X0, Xo, arm[i]); xy, _ = Ch.gone(X0, X1); stuck = np.abs(out[i][1 + a.J[arm[i]]] - goal[i]).max()
        R.append([*goal[i], arm[i], stuck, *(tip if tip is not None else (np.nan, np.nan)), *proj(g3), g3[2], hit[i], *(xy if xy is not None else (np.nan, np.nan)), *(S0_[i, hit[i]] if hit[i] >= 0 else (np.nan, np.nan))])
        if len(R) in (3, 7, 11, 15): cv2.imwrite(body.HERE + f'regard2_{len(R)}.png', np.hstack([X0, Xo, X1])[..., ::-1])
R = np.array(R, float); np.save(body.HERE + 'regard2.npy', R); print(f'{len(R)} flails, touched {np.mean(R[:, 10] >= 0):.3f}, {pic / len(R) * 1000:.0f} ms for three pictures | {time.time() - t0:.0f} s', flush=True)
h, st = R[:, 9], R[:, 4]; print('height of the hand while out, tenths:', np.quantile(h, np.arange(0, 1.01, .1)).round(3), '\nhow far the joints stayed behind, tenths:', np.quantile(st, np.arange(0, 1.01, .1)).round(3)); low = h < np.quantile(h, .02) + .03
for c in (.03, .05, .08, .12, .2): print(f'stayed behind by more than {c}: {np.mean(st > c):.2f} of the flails, of them low {low[st > c].mean():.2f}; of the low ones {np.mean(st[low] > c):.2f}')
e = np.linalg.norm(R[:, 5:7] - R[:, 7:9], axis=1); inside = (R[:, 7] > Fd.LEFT - 10) & (R[:, 7] < Fd.RIGHT + 10) & (R[:, 8] > Fd.TOP - 10) & (R[:, 8] < Fd.BOT + 10); print(f'where I see my hand and where it is, dots apart: median {np.nanmedian(e[inside]):.1f}, no end found {np.isnan(e).mean():.2f}; offset left {np.nanmedian((R[:, 5:7] - R[:, 7:9])[inside & (R[:, 3] == 0)], axis=0).round(1)}, right {np.nanmedian((R[:, 5:7] - R[:, 7:9])[inside & (R[:, 3] == 1)], axis=0).round(1)}', flush=True)
P = a.places(600); S = Hd.spot(P); pick = r.integers(0, 3, 600); aim = S[np.arange(600), pick]; zt = np.stack([a.state(x) for x in P]); wh = lambda xy: Hd.where(Fd.box(xy)).float(); near = (aim[:, 0] > 160).astype(int)
def hand(xy, goal, arm, steps=1200, w=None):
    with torch.enable_grad():
        torch.manual_seed(1); net = body.Hands(1); opt = torch.optim.AdamW(net.parameters(), 2e-3, weight_decay=1e-3); W_, G, ar = wh(xy), (torch.from_numpy(goal).float() - Hd.MID) / Hd.WID, torch.from_numpy(arm).long(); w = torch.ones(len(xy)) if w is None else torch.from_numpy(w).float()
        for _ in range(steps): k = torch.multinomial(w, 96, True); g = net.post(W_[k][None])[0, torch.arange(96), ar[k]]; loss = F.smooth_l1_loss(g, G[k]); opt.zero_grad(); loss.backward(); opt.step()
    g = (net.post(wh(aim)[None])[0].detach() * Hd.WID + Hd.MID).numpy(); g = g[np.arange(600), near]; out = []
    for y in (1., 1.1): hit, _, _ = zip(*[fly(zt[q], near[q], np.clip(A.REST + y * (g[q] - A.REST), A.LO - .5, A.HI + .5)) for q in np.array_split(np.arange(600), 10)]); hit = np.concatenate(hit); out.append(((hit == pick).mean(), (hit >= 0).mean()))
    return out
ok_t = ~np.isnan(R[:, 11]); ok_s = ~np.isnan(R[:, 5]); STUCK = .1
for many in (64, 128, 256, 512, 1024):
    q = np.arange(len(R)) < many; t = q & ok_t; line = [f'{many} flails, {int(t.sum())} touches seen']
    if t.sum() >= 2: o = hand(R[t, 11:13], R[t, :3], R[t, 3]); line.append(f'from touches alone meets the wished one {o[0][0]:.3f}, pressing on {o[1][0]:.3f} (anything {o[1][1]:.2f})')
    s_ = q & ok_s & (st > STUCK); both = t & ok_s; fit = {}
    for side in (0, 1):
        b = both & (R[:, 3] == side); Q = np.c_[R[b, 5:7] / 100, np.ones(b.sum())]; D = R[b, 11:13] - R[b, 5:7]; fit[side] = np.linalg.solve(Q.T @ Q + np.diag([3., 3., .1]), Q.T @ D) if b.sum() else np.zeros((3, 2))
    seen = lambda k: np.stack([R[i, 5:7] + np.r_[R[i, 5:7] / 100, 1] @ fit[int(R[i, 3])] for i in np.where(k)[0]]); XY = seen(s_); into = (XY[:, 0] > Fd.LEFT - 25) & (XY[:, 0] < Fd.RIGHT + 25) & (XY[:, 1] > Fd.TOP - 25) & (XY[:, 1] < Fd.BOT + 25); XY, G_, A_ = XY[into], R[s_, :3][into], R[s_, 3][into]
    if len(XY) > 4: o = hand(XY, G_, A_); line.append(f'{len(XY)} looks at the hand on something hard: {o[0][0]:.3f}, pressing on {o[1][0]:.3f} (anything {o[1][1]:.2f})')
    if len(XY) > 4 and t.sum() >= 2: o = hand(np.r_[XY, R[t, 11:13]], np.r_[G_, R[t, :3]], np.r_[A_, R[t, 3]], w=np.r_[np.full(len(XY), .5 / len(XY)), np.full(t.sum(), .5 / t.sum())]); line.append(f'both: {o[0][0]:.3f}, pressing on {o[1][0]:.3f} (anything {o[1][1]:.2f})')
    print(' | '.join(line) + f' | {time.time() - t0:.0f} s', flush=True)
