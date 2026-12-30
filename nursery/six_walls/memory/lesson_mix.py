"""lesson_mix.py FILES     (seat 기억, 12-30 10:53)  the pushes kept by lesson_price.py: what is a mixture of two lessons worth (own + c x other), as worth(n) there"""
import sys, torch; P = {}
for f in sys.argv[1:]: z = torch.load(f); [P.setdefault(z['kind'], []).append(x) for x in z['push']]; n0 = z['visits']
SAY = ('own', 'taste', 'mind', 'later', 'truth')
for k, xs in P.items():
    X = torch.stack(xs).double(); B = len(X); C = torch.einsum('bsp,ctp->bcst', X, X); off = ~torch.eye(B, dtype=torch.bool); mean = C[off].mean(0); same = torch.stack([C[b, b] for b in range(B)]).mean(0); noise = (same - mean) * n0; print(k, f'{B} x {n0} visits | length of the mean push own {max(float(mean[0, 0]), 0) ** .5:.4f} taste {float(mean[1, 1]) ** .5:.4f} later {float(mean[3, 3]) ** .5:.4f} truth {float(mean[4, 4]) ** .5:.4f}')
    for o in (1, 3):
        for c in (0, .125, .25, .5, 1, 2, 4, 99): v = torch.zeros(5, dtype=torch.double); v[0], v[o] = 1. if c < 99 else 0., c if c < 99 else 1.; s, ns, t = float(v @ mean @ v), float(v @ noise @ v), float(v @ mean[:, 4]); print(f'   own {"+ %g x" % c if c < 99 else "0, only"} {SAY[o]}: worth of ' + ' '.join(f'{n} {max(t, 0) ** 2 / (float(mean[4, 4]) * (s + ns / n)):.3f}' for n in (32, 192, 768)))
