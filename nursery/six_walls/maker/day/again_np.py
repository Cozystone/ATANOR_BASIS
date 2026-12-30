"""seat maker, 12-30 10:35: the eye does not find a thing now.  Does what she DOES decide whether it is found at the next look?  If so there is something to be learnt at the true table about looking for what is out of sight; if not, seeking is worth nothing there with this body.  Diaries 29, 37: acts 0-2 a place, 3 rest."""
import numpy as np, sys; sys.path.append('WORK/maker/day'); import seat_bank as B; B.SPOT_HALF = .026; tot = {}
def add(k, x): a = tot.setdefault(k, [0, 0]); a[0] += int(np.sum(x)); a[1] += int(np.size(x))
for nm in ('hand/diary_pieces_body_g5_29.npz', 'hand/diary_living_body_g5_37.npz'):
    d = np.load(B.HD + nm); nb, near, S, XY = d['nb'], d['near'], B.spot(d['pushed']), d['XY']; T, N = nb.shape; near = np.where(np.arange(3)[None, None] < nb[:, :, None], near, -1); e = d['e']; print(nm, {k: d[k].shape for k in d.files if d[k].ndim >= 2 and k not in ('piece', 'pieces')}, 'acts', np.bincount(e.ravel().astype(int) + 1)[:6]) if 'x' not in tot else None
    w = d['wish'] if 'wish' in d.files else None
    for t in range(T - 1):
        if t % 64 == 63: continue
        moved = np.linalg.norm(S[t + 1] - S[t], axis=2)
        for k in range(3):
            lost = ~(near[t] == k).any(1); back = (near[t + 1] == k).any(1); i = np.where(lost)[0]; m = moved[i]; any_ = m.max(1) > 3; self_ = m[:, k] > 3
            add('all looks at which it is lost: found at the next', back[i]); add('  nothing on the table moved', back[i[~any_]]); add('  something else was pushed', back[i[any_ & ~self_]]); add('  it was pushed itself, unseen', back[i[self_]])
            near_ = np.linalg.norm(S[t, i] - S[t, i, k][:, None], axis=2); near_[:, k] = 1e9; close = near_.min(1) < 40; add('  another thing stands close to it (40 dots)', back[i[close]]); add('  it stands alone', back[i[~close]]); add('     alone, nothing moved', back[i[~close & ~any_]]); add('     alone, something moved', back[i[~close & any_]]); add('     close, nothing moved', back[i[close & ~any_]]); add('     close, something moved', back[i[close & any_]])
            full = nb[t, i] == 3; add('  three places were filled with other things', back[i[full]]); add('  a place was free (the finder saw nothing there)', back[i[~full]])
            j = np.where(~lost)[0]; add('FOUND now: lost at the next', ~back[j])
for k, (a, b) in tot.items(): print(f'{k:60s} {a / max(1, b):.3f}   ({b})')
