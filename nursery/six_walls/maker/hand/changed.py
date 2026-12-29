"""seat maker, 12-30: when my arm felt something, where was it?  The being compares the picture before its stretch with the picture after: at one place something stood out before and does not any more.  No empty table, no rule of what a thing is; only 'my act changed this'."""
import numpy as np, cv2
BIG, WIDE = (25, 25), (61, 61)
def stands_out(x): x = x.astype(np.float32); m = cv2.blur(x, BIG); return np.abs(m - cv2.blur(x, WIDE)).sum(2) + cv2.blur(np.abs(x - cv2.blur(x, (9, 9))).sum(2), BIG)
def gone(before, after, least=.12):      # -> (x, y) of what was there and is there no more, how much of a thing-wide patch changed there
    on = (np.abs(before.astype(np.int16) - after).max(2) > 26).astype(np.float32); d = cv2.blur(on, BIG)
    if d.max() < least: return None, float(d.max())
    v, u = np.where(d >= least); a, b, c, e = max(0, v.min() - 62), v.max() + 63, max(0, u.min() - 62), u.max() + 63; d_, on_ = d[a:b, c:e], on[a:b, c:e]; s = (stands_out(before[a:b, c:e]) - stands_out(after[a:b, c:e])) * (d_ >= least) - 1e6 * (d_ < least); y, x = np.unravel_index(s.argmax(), s.shape)      # only around what changed
    v, u = np.mgrid[max(0, y - 22):min(y + 23, s.shape[0]), max(0, x - 22):min(x + 23, s.shape[1])]; m = on_[v, u] * np.exp(-((u - x) ** 2 + (v - y) ** 2) / 2 / 13. ** 2)
    for _ in range(3):      # settles in the middle of what changed around it
        if m.sum() < 1e-3: break
        x, y = (u * m).sum() / m.sum(), (v * m).sum() / m.sum(); m = on_[v, u] * np.exp(-((u - x) ** 2 + (v - y) ** 2) / 2 / 13. ** 2)
    return np.array([x + c, y + a], float), float(d_[int(y), int(x)])
if __name__ == '__main__':
    import arms as A, hand as Hd, find as Fd, torch, time
    L = np.load(Hd.EYE + 'l2_pic.npy', mmap_mode='r'); a = A.Arms(512, 5, cloth=True); r = a.r; P = a.places(512); far = np.full((1, 2), 9.); E = []; know = Hd.Hand(); know.load_state_dict(torch.load(Hd.HERE + 'hand_1.pt', weights_only=True)); S = Hd.spot(P); pick = r.integers(0, 3, 512); g, sure = know.reach(Fd.box(S[np.arange(512), pick]))[:2]; arm = sure.argmax(1); hit, told, end = a.stretch(P, arm, g[np.arange(512), arm], True); print('aimed ones touched', int((hit >= 0).sum())); took = 0.
    for i in np.where(hit >= 0)[0][:300]:
        c = Fd.cloth(r, L); a.lay(Fd.printed(r, c, L, far)[0] if r.random() < .6 else c); f, t_ = r.integers(len(L)), r.integers(5); sk = [L[f, j, t_] for j in range(3)]; b = a.picture(P[i], sk); q = a.picture(None, sk, end[i]); t = time.time(); xy, how = gone(b, q); took += time.time() - t; new = Hd.spot(end[i][1 + a.q[hit[i]]:3 + a.q[hit[i]]][None, None])[0, 0]; E.append((np.linalg.norm(xy - S[i, hit[i]]) if xy is not None else np.nan, np.linalg.norm(new - S[i, hit[i]]), np.linalg.norm(xy - new) if xy is not None else np.nan))
    E = np.array(E); seen = ~np.isnan(E[:, 0]); print('of touched', len(E), 'a change was seen', seen.mean().round(3), '| place off by (dots): median', np.median(E[seen, 0]).round(1), 'within 12:', (E[seen, 0] < 12).mean().round(3), '| the thing moved by, median', np.median(E[:, 1]).round(1), '| fell on the new place instead', ((E[seen, 2] < E[seen, 0]) & (E[seen, 0] > 12)).mean().round(3), '| ms each', round(took / len(E) * 1000, 1))
