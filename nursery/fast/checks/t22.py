# the shorter look ahead of the choosing: births at .95 are pushed exactly as before, births at .6 by surprises worked out slowly here; the worth's target stays the same for all
import sys; sys.argv = sys.argv[:1]
import torch, engine as E
from engine import *
M, n = 4, 512; th = born([1, 2, 3, 4]); op = torch.full((M,), 3, dtype=torch.int32, device=DEV); Z = live(th, rooms([{k: n // 8 for k in 'ADGHKNPR'}] * M), 77, opts=op); X, a, LP, V, R, mk, _, hand = Z; T = R.shape[1]; al = (mk & 1).float()
def slow(gam, lam):      # the text-book form, one beat at a time from the end
    adv, last = torch.zeros_like(R), torch.zeros(M, n, device=DEV)
    for t in reversed(range(T)):
        on = al[:, t + 1] if t < T - 1 else torch.zeros_like(last); nxt = V[:, t + 1] if t < T - 1 else on; last = 10 * R[:, t] + gam * nxt * on - V[:, t] + gam * lam * last * on; adv[:, t] = last
    return adv
for l in (.95, .6): f = gae(R, V, mk, .95, l); print(f'lambda {l}: largest difference to the slow form {float(((f - slow(.95, l)) * al).abs().max()):.1e}, size {float((f * al).abs().max()):.2f}')
seen = []; old = E.push
def spy(th, X, a, lp0, adv, ret, *r, **k): seen.append((adv.clone(), ret.clone())); return old(th, X, a, lp0, adv, ret, *r, **k)
def go(near):
    seen.clear(); E.push = spy; t = th.clone(); o = Adam(t); g = torch.Generator(device=DEV).manual_seed(5); learn(t, o, Z, g, opts=op, near=near); E.push = old; return t, list(seen)
t0, s0 = go(None); t1, s1 = go(torch.tensor([.95, .6, .95, .6], dtype=torch.float64, device=DEV)); d = (t1 - t0).abs().amax(1).tolist(); print('largest change of a weight against the old learner, births at .95 .6 .95 .6:', [f'{x:.1e}' for x in d]); print('targets of the worth the same for all:', all(torch.equal(a_[1], b_[1]) for a_, b_ in zip(s0, s1)), '| surprises the same only at .95:', [all(torch.equal(a_[0][m], b_[0][m]) for a_, b_ in zip(s0, s1)) for m in range(M)])
assert d[0] == d[2] == 0 and min(d[1], d[3]) > 0; print('ok')
