"""Does the ratchet turn BACKWARDS when only the answer comes one tick late ?  By the drawing's own proof C :
   visit = up to T tries from one habit d, P = chance that a try is right, m = E[stroke | right try] - d, so E[stroke | not right] - d = - m P/(1-P)
   answer at once     : drift = g * ( sum_{t<T} (1-P)^t P m  -  (1-P)^T m P/(1-P) ) = g * m * (1 - (1-P)^(T-1))              (the drawing's formula, > 0 for the right limb)
   answer a tick late : the lived stroke of an answered visit is a fresh draw (mean d, drift 0) ; the visit that falls back still lives its own last stroke (known not to be right)
                        drift = - g * (1-P)^T * m P/(1-P)                                                            = - g * m * P (1-P)^(T-1)       (< 0 for the right limb)
   everything late (falling back too) : drift = 0
   here both formulas are held against direct simulation (numbers of ratchet_late.py : same drift, other chance numbers)."""
import numpy as np
r = np.random.default_rng(11); sg = .35; th = .6; g = .1; T = 3; n = 2000000
print('%5s %6s %7s | %9s %9s | %9s %9s   (drift of the right limb per visit, times 1000)' % ('d', 'P', 'm', 'at once', 'simulated', '1 late', 'simulated'))
for d in (.1, .2, .4, .6, 1.):
    h = np.zeros(6); h[0] = d; a = h + sg * r.normal(size=(n, 6)); q = np.abs(a); ok = (q.argmax(1) == 0) & (q[:, 0] > th); P = ok.mean(); m = a[ok, 0].mean() - d
    f0 = g * m * (1 - (1 - P) ** (T - 1)); f1 = -g * m * P * (1 - P) ** (T - 1)
    k = n // 4; A = h + sg * r.normal(size=(k, T, 6)); Q = np.abs(A); R = (Q.argmax(2) == 0) & (Q[:, :, 0] > th); first = np.where(R.any(1), R.argmax(1), T - 1); lived = A[np.arange(k), first, 0]; s0 = g * (lived - d).mean()
    late = np.where(R.any(1), d + sg * r.normal(size=k), A[:, T - 1, 0]); s1 = g * (late - d).mean()
    print('%5.2f %6.3f %7.3f | %+9.2f %+9.2f | %+9.2f %+9.2f   (+- %.2f)' % (d, P, m, 1000 * f0, 1000 * s0, 1000 * f1, 1000 * s1, 1000 * g * sg / k ** .5))
