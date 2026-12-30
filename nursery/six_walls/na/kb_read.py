"""reads kb_*.npz (kinds_break.py).  python kb_read.py TAG DICE [BIRTHS]   (12-30 10:55, seat na)"""
import sys, numpy as np; TAG, DICE = sys.argv[1:3]; BR = sys.argv[3].split(',') if len(sys.argv) > 3 else ['4286', '4283', '4284', '4285']; D = 'WORK/na_check/'
VAR = ('as she stands', 'eye as at birth', 'only her eye', 'a perfect eye', 'rule, her eye, no brain')
def share(q):      # items choice lives -> share of SAME among the two, over lives, with a jack-knife over lives
    a = q.sum(0); al = np.arange(a.shape[1]); f = lambda m: a[0, m].sum() / max(a[0, m].sum() + a[1, m].sum(), 1e-9); j = np.array([f(al != k) for k in al]); n = len(al); return f(al), ((n - 1) / n * ((j - j.mean()) ** 2).sum()) ** .5
for b in BR:
    try: z = np.load(D + f'kb_{b}_{DICE}{TAG}.npz')
    except FileNotFoundError: print(b, 'not there yet'); continue
    G, home, W = z['got'].astype(float), z['home'], list(z['ways']); H = home.max() + 1; early, late = home < 2, home >= H // 2; print(f"== {b} | {G.shape[-1]} lives, {H} homes, {(late).sum()} questions a life in the late homes")
    for w, nm in enumerate(W):
        print(f'  {nm:17s} | ' + ' | '.join('%s %.2f>%.2f(%.2f)' % (v, share(G[early][:, x, :, w])[0], *share(G[late][:, x, :, w])) for x, v in enumerate(VAR)))
        r = G[late][:, 0, :, w].mean((0, 2)); r0 = G[early][:, 0, :, w].mean((0, 2)); print(f"      where she goes, first two homes > late: SAME {r0[0]:.2f}>{r[0]:.2f}  LIKE {r0[1]:.2f}>{r[1]:.2f}  stranger {r0[2]:.2f}>{r[2]:.2f}  rests {r0[3]:.2f}>{r[3]:.2f} | wholeness by quarter {' '.join('%.3f' % x for x in z['bel'].reshape(4, -1, len(W)).mean(1)[:, w])} | eats {' '.join('%.3f' % x for x in z['eat'].reshape(4, -1, len(W)).mean(1)[:, w])}")
    w = W.index('names guess'); near = z['same_near'][late]; g = G[late][:, 0, :, w]; cut = np.quantile(near, [1 / 3, 2 / 3]); f = lambda m: (g[:, 0] * m).sum() / max(((g[:, 0] + g[:, 1]) * m).sum(), 1e-9); print(f"  names guess, late: by how near the new value lies to any value met before (cos under {cut[0]:.2f} | between | over {cut[1]:.2f}): {f(near < cut[0]):.2f} | {f((near >= cut[0]) & (near < cut[1])):.2f} | {f(near >= cut[1]):.2f}")
    h = z['half'][late]; print(f"  names guess, late: homes where the kind is the first half {f(~h):.2f}, where it is the last {f(h):.2f}")
