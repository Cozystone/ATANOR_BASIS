"""seat maker, 12-30 10:00: tables to be played back in which (1) a thing keeps its place of the three as long as it stands there (seats_np.py, the body's own rule) and (2) it is known what truly stands where each place is kept, also while the eye does not find it.  So a hand may be sent to where something stood a moment ago (people do so in the dark at five months: Clifton 1993), and what comes of it is what truly came of it.
From the diaries that kept places and poses: 29 (two visits, looks of the taught eye) and 37 (three visits; its pieces seen again by the taught eye).   -> kept.npz: look, near (what the eye sees), stands (what truly stands at the kept place, -1 nothing), all 64 x tables x 3"""
import numpy as np, sys, os
HD = 'WORK/maker/'; sys.path.append(HD + 'day'); NEAR_, SURE_AT = 24., 15.
def spot(p):      # hand.py: where a thing at x, y is seen in the picture (320 x 200)
    H, W, HALF = 200, 320, SPOT_HALF; q = p[..., :2]; c = np.array([0, -.42, .62]); f = np.array([0, .02, 0.]) - c; f /= np.linalg.norm(f); x = np.cross(f, [0, 0, 1]); x /= np.linalg.norm(x); y = np.cross(-f, x); v = np.concatenate([q, np.full(q.shape[:-1] + (1,), HALF)], -1) - c; k = H / 2 / np.tan(np.radians(21)); return np.stack([W / 2 + k * (v @ x) / (v @ f), H / 2 - k * (v @ y) / (v @ f)], -1)
SPOT_HALF = .022
def seats(XY, nb, went):      # as body.seat and body.went -> the seat of every found place, and where each of the three places is kept (nan: nowhere)
    T, N = nb.shape; out, keep = np.full((T, N, 3), -1), np.full((T, N, 3, 2), np.nan)
    for i in range(N):
        for t in range(T):
            if t % 64 == 0: P, when = np.full((3, 2), np.nan), np.full(3, -1)
            q = XY[t, i, :nb[t, i]]; D = np.nan_to_num(np.linalg.norm(q[:, None] - P[None], axis=2), nan=1e9) if len(q) else np.zeros((0, 3)); s = [-1] * len(q)
            while D.size and D.min() < NEAR_: a, b = np.unravel_index(D.argmin(), D.shape); s[a] = int(b); D[a] = 1e9; D[:, b] = 1e9
            for a in range(len(q)):
                if s[a] >= 0: continue
                free = [b for b in range(3) if b not in s]; empty = [b for b in free if np.isnan(P[b, 0])]; s[a] = min(empty, key=lambda b: (sum((P[c, 0] < q[a, 0]) != (c < b) for c in range(3) if c != b and not np.isnan(P[c, 0])), abs(b - a))) if empty else min(free, key=lambda b: when[b]); P[s[a]] = q[a]
            for a, b in enumerate(s): P[b] = q[a]; when[b] = t
            out[t, i, :len(q)] = s; keep[t, i] = P
            if not np.isnan(went[t, i, 0]):
                d = np.nan_to_num(np.linalg.norm(P - went[t, i, :2], axis=1), nan=1e9)
                if d.min() < SURE_AT: P[d.argmin()] = went[t, i, 2:]
    return out, keep
def table(look, near, nb, XY, pose, order, e, on=None):
    T, N = nb.shape; S = spot(pose); idx = np.arange(3)[None, None] < nb[:, :, None]; near = np.where(idx, near, -1); went = np.full((T, N, 4), np.nan)
    for t in range(T - 1):
        if t % 64 == 63: continue
        i = np.where(e[t] < 3)[0]; h = order[t, i, e[t, i]]; a, b = S[t, i, h], S[t + 1, i, h]; d = np.linalg.norm(a - b, axis=1); ok = (d > 2) & (d < 80); went[t, i[ok]] = np.concatenate([a[ok], b[ok]], 1)
    s, keep = seats(XY, nb, went); L, Q = np.zeros((T, N, 3, 8), np.float32), np.full((T, N, 3), -1); t, i, a = np.where(s >= 0); L[t, i, s[t, i, a]] = look[t, i, a]; Q[t, i, s[t, i, a]] = near[t, i, a]
    D = np.nan_to_num(np.linalg.norm(keep[:, :, :, None] - S[:, :, None], axis=4), nan=1e9); st = np.where(D.min(3) < SURE_AT, D.argmin(3), -1); seen = np.zeros((T, N, 3), bool); seen[t, i, s[t, i, a]] = True; return L, Q, np.where(seen, Q, st), seen, keep, S
def tell(nm, L, Q, st, seen, keep):
    kept = ~np.isnan(keep[..., 0]) & ~seen; print(nm, L.shape, f'| places seen {seen.mean():.3f}, kept but not seen {kept.mean():.3f}; there something truly stands {(st[kept] >= 0).mean():.3f}')
    last = np.full(Q.shape[1:], -1); same = n = 0
    for t in range(len(Q)):
        if t % 64 == 0: last[:] = -1
        k = kept[t] & (last >= 0); n += k.sum(); same += (st[t][k] == last[k]).sum(); last = np.where(seen[t], Q[t], last)
    print(f'   and it is the thing last seen there {same / n:.3f}'); gap = []
    for i in range(Q.shape[1]):
        for k in range(3):
            see = (Q[:, i] == k).any(1); 
            gap.append([see.mean()])
    print('   a thing is found at', np.mean(gap).round(3), 'of the looks')
cut = lambda x: np.concatenate([x[v * 64:v * 64 + 64] for v in range(len(x) // 64)], 1)
if __name__ == '__main__':
    import torch; torch.set_num_threads(2); sys.path[:0] = ['WORK/nursery', 'WORK/nursery/fast9', HD + 'hand', HD + 'eye']; out = []
    import arms as A; SPOT_HALF = float(A.HALF); print('half height', SPOT_HALF)
    d = np.load(HD + 'hand/diary_pieces_body_g5_29.npz'); e = np.load(HD + 'hand/looks29_by_eye.npz')['tables, same = same thread'].astype(np.float32); S = spot(d['pushed']); idx = np.arange(3)[None, None] < d['nb'][:, :, None]; tt, ii, jj = np.where(idx & (d['near'] >= 0)); print('check of the places: a found thing is seen this far (dots, median, .95) from where its pose says', np.quantile(np.linalg.norm(S[tt, ii, d['near'][tt, ii, jj]] - d['XY'][tt, ii, jj], axis=1), [.5, .95]).round(1)); x = table(e, d['near'], d['nb'], d['XY'], d['pushed'], d['order'], d['e']); tell('diary 29', *x[:5]); out.append([cut(y) for y in x[:4]])
    import torch.nn.functional as F_, body as Bd
    d = np.load(HD + 'hand/diary_living_body_g5_37.npz'); E = Bd.Eyes(1, torch.load(HD + 'eye/eye_3.pt', weights_only=True, map_location='cpu')); E.eval(); P = d['piece']; T, N = P.shape[:2]; z = []
    with torch.no_grad():
        for q in np.array_split(P.reshape(-1, 24, 24, 3), 40): z.append(E(((torch.from_numpy(q).float() / 255 - .45) * 3).permute(0, 3, 1, 2)[None])[0].numpy())
    z = np.concatenate(z).reshape(T, N, 3, 8); x = table(z, d['near'], d['nb'], d['XY'], d['pushed'], d['order'], d['e']); tell('diary 37', *x[:5]); out.append([cut(y) for y in x[:4]])
    L, Q, st, seen = (np.concatenate(q, 1) for q in zip(*out)); np.savez_compressed(HD + 'day/kept.npz', look=L.astype(np.float16), near=Q.astype(np.int8), stands=st.astype(np.int8), seen=seen); print('written', L.shape)
