# At the true table (diary_whole2_31: 128 lives, three tables): when somebody calls, how often is the called thing not before her at that look, and when it shows itself in the next looks, what does her hand do?  This is what calling a look to mind could be worth here.
import numpy as np
z = np.load('hand/diary_whole2_31.npz'); near, nb, named, lamp, role, e, act = (z[k] for k in ('near', 'nb', 'named', 'lamp', 'role', 'e', 'act')); T, N = lamp.shape; shown = np.arange(3)[None, None] < nb[:, :, None]; there = lambda t, i, k: bool(((near[t, i] == k) & shown[t, i]).any()); touched = lambda t, i: near[t, i, e[t, i]] if e[t, i] < 3 else -1
C = [(t, i, int(named[t, i])) for t, i in zip(*np.where(lamp > 0))]; miss = [(t, i, k) for t, i, k in C if not there(t, i, k)]; print('calls', len(C), '| the called one not seen at that look', round(len(miss) / len(C), 3))
back, first, got = [], [], []
for t, i, k in miss:
    end = (t // 64 + 1) * 64; s = None
    for u in range(t + 1, min(end, t + 9)):
        if lamp[u, i] > 0 or (role[u, i] != role[t, i]).any(): break
        if there(u, i, k): s = u; break
    back.append(0 if s is None else s - t)
    if s is not None: first.append(touched(s, i) == k); got.append(role[s, i, k] == 0)
back = np.array(back); print('it shows itself again within 1 2 3 4 .. 8 looks (nothing turned, nobody called since):', [round(float(((back > 0) & (back <= d)).mean()), 2) for d in (1, 2, 3, 4, 8)], '| at that look her hand goes to it', round(float(np.mean(first)), 2), f'(of {len(first)}), and it was what feeds', round(float(np.mean(got)), 2))
seen = [(t, i, k) for t, i, k in C if there(t, i, k)]; print('called and before her: her hand meets it at once', round(float(np.mean([touched(t, i) == k for t, i, k in seen])), 2), '| at all calls', round(float(np.mean([touched(t, i) == k for t, i, k in C])), 2))
