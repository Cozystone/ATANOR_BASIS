"""Room G with a led hand, for brains of any wiring (12-25 04:20; the sceptic's reading, tmp/g3wf/check-G/c5_long.py, written once more over the slow judge's net).
   For 44 beats of neighbour pairs the hand is led: the better thing is taken with chance .75 whatever the pair.  For the inner things of the list every rule on private records (what happened to each thing by itself) is then right in exactly half.
   Then pairs never lived together are asked of a copy, and only the two wishes are compared.
   LED6: pairs 1-3 1-4 2-4 of a list of 6.   LED8: pairs 2-4 3-5 2-5 of a list of 8 (also .50 for every rule that adds what it knows of the things it was seen beside).
   PYTHONUTF8=1 python fast3/led.py N SEED FILE:OPTS .."""
import sys, os; A_ = sys.argv[1:]; sys.argv = sys.argv[:1] + ['-']
import torch
_cwd = os.getcwd()
import plain_5 as J
DEV, K, D, W, A = J.DEV, J.K, J.D, J.W, J.A
@torch.no_grad()
def led(p, op, n, seed, m, pairs, q=.75, far=44):
    M = len(p['where']); g = torch.Generator(device=DEV).manual_seed(seed); R = lambda *s: torch.rand(*s, generator=g, device=DEV); i = torch.arange(n, device=DEV); b = torch.randn(n, m, 8, generator=g, device=DEV); b = b / b.norm(dim=2, keepdim=True)
    st = J.fresh(M, n, opts=op); store = torch.full((n,), .5, device=DEV); felt = torch.zeros(n, 17, device=DEV); on = torch.ones(n, dtype=torch.bool, device=DEV); whole = lambda s: 1 - (1 - s) ** 2; E = lambda x: x.expand(M, *x.shape); z1, z8 = torch.zeros(n, device=DEV), torch.zeros(n, 8, device=DEV)
    def scene(lo, hi): at = R(n, 3).argsort(1); look = torch.zeros(n, 3, 8, device=DEV); look[i, at[:, 0]] = b[i, lo]; look[i, at[:, 1]] = b[i, hi]; return look, at
    for t in range(far):
        lo = (R(n) * (m - 1)).long().clamp(max=m - 2); look, at = scene(lo, lo + 1); _, _, _, st = J.beat(p, E(look), E(store), E(z1), E(z8), E(felt), st, op); k = (R(n) >= q).long(); a = at[i, k]; dv = torch.where(k == 0, .15, -.15); new = (store + dv - .05).clamp(.2, 1.); r = whole(new) - whole(store); store = new; felt = J.felt_of(look, a, a, dv if op & J.TASTE else r, on)
    out = []
    for x, y in pairs: look, at = scene(torch.full_like(i, x), torch.full_like(i, y)); w, *_ = J.beat(p, E(look), E(store), E(z1), E(z8), E(felt), st, op); out.append((w[:, i, at[:, 0]] > w[:, i, at[:, 1]]).float().mean(1))
    return torch.stack(out, 1)      # M x pairs
if __name__ == '__main__':
    n, seed = int(A_[0]), int(A_[1])
    for x in A_[2:]:
        f, o = x.rsplit(':', 1); p = J.load([f if os.path.isabs(f) else os.path.join(_cwd, f)]); s6 = led(p, int(o), n, seed + 6, 6, [(1, 3), (1, 4), (2, 4)])[0].tolist(); s8 = led(p, int(o), n, seed + 8, 8, [(2, 4), (3, 5), (2, 5)])[0].tolist(); m6, m8 = sum(s6) / 3, sum(s8) / 3
        print(f"{f.split('/')[-1][:-3]:34s} LED6 {m6:.3f} [{' '.join(f'{v:.2f}' for v in s6)}]{'' if m6 > .6 else ' X'} | LED8 {m8:.3f} [{' '.join(f'{v:.2f}' for v in s8)}]{'' if m8 > .55 else ' X'}", flush=True)
