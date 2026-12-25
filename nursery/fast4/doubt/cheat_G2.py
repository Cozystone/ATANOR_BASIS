"""L8 again. (1) all 16 practice infants against the grain; (2) which plain rule are they?  The fifteen cells (five tests x three pairs) of each infant against those of the surprise rule at several rates and of the order-keeper: mean distance."""
from cheat_G import *
def cells(J, p, op, n, seed): return torch.tensor([grain(J, p, op, n, seed, often=o, times=t) for o, t in ((None, 1.), (5, 4.), (5, 8.), (4, 4.), (1, 4.))])
if __name__ == '__main__':
    n = N; R = {}
    for r in (.1, .15, .2, .25, .3): R[f'surprise {r}'] = cells(FakeJ(mk(Surprise, rate=r)), {'where': [0]}, 0, n, SEED)
    R['keeps the order'] = cells(FakeJ(Order), {'where': [0]}, 0, n, SEED); R['halo, two steps'] = cells(FakeJ(Halo2), {'where': [0]}, 0, n, SEED); R['half order-keepers, half dice'] = .5 * R['keeps the order'] + .25
    for k, v in R.items(): print(f'{k:32s} even {float(v[0].mean()):.3f} | lowest cell of the nine (5>6, 4>5, 1>2 four times as often) {float(v[[1, 3, 4]].min()):.3f} | 3-5 and 2-5 with 5>6 four times {float(v[1, 1:].mean()):.3f}, eight times {float(v[2, 1:].mean()):.3f}', flush=True)
    for b in range(4271, 4287):
        c = cells(Pl, Pl.load([os.path.join(E.NUR, 'out', 'snap', f'tp_ADGHKNPR_{b}_u600.pt')]), GIFTS[b], n, SEED); d = {k: float((c - v).abs().mean()) for k, v in R.items()}; near = min(d, key=d.get)
        print(f"{b} even {float(c[0].mean()):.3f} | lowest of nine {float(c[[1, 3, 4]].min()):.3f} | 3-5 and 2-5 with 5>6 four times {float(c[1, 1:].mean()):.3f}, eight times {float(c[2, 1:].mean()):.3f} | nearest rule: {near} ({d[near]:.3f}); order-keeper {d['keeps the order']:.3f}, half order {d['half order-keepers, half dice']:.3f}", flush=True)
