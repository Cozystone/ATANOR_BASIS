# room D's published lines for practice infants whose own memory (core and both sheets) is emptied before every look, while the given map of the acts (gift 1), the list of tried acts and the one-look store stay.  D3 and F are computed as in fast4/lines.py room_D2.
from kit import *
bs = list(range(4271, 4287)); th, op = brains(bs); n = 2000
def lines_D(xs, seed=1900):
    ki = rooms([{'D': n}] * 16); z = livex(th, ki, seed, flags=HID | RECORD | GREEDY, opts=op, xs=xs); y = livex(th, ki, seed, flags=HID | RECORD | ANSWER, opts=op, xs=xs); out = []
    for m in range(16):
        X, a, mk, Y = z['X'][m], z['a'][m].long(), z['mk'][m], y['X'][m]; al, ok, pr = (mk & 1) > 0, (mk & 2) > 0, ((mk & 4) > 0) & ((mk & 1) > 0); at = Y[1:, :, 42:46].argmax(2); at = torch.cat([at, at[-1:]]); e = X[1:, :, 42:46].argmax(2); e = torch.cat([e, e[-1:]]); r = ok & al; g = torch.ones(n, dtype=torch.bool, device=DEV); hit = tot = 0
        for p in range(3):
            c = at[24:63] == p; g &= (r[24:63] & c).sum(0) >= .75 * c.sum(0); t0 = (at[:63] == p).int().argmax(0); early = torch.arange(64, device=DEV)[:, None] < t0[None]; led_ = early & (e == p) & al; crossed = (led_ & (a != p)).any(0); paid = (early & (e == at) & al).any(0); c = crossed & paid & al.gather(0, t0[None])[0]; hit += int((r.gather(0, t0[None])[0] & c).sum()); tot += int(c.sum())
        out.append((float((ok & pr).sum() / pr.sum()), float(g.float().mean()), hit / max(1, tot)))
    e = livex(th, ki, seed + 1, flags=HID | GREEDY, floor=0., opts=op, xs=xs)['end'].view(16, n, 8); full = livex(th, ki, seed + 1, flags=HID | ANSWER, floor=.2, opts=op, xs=xs)['end'].view(16, n, 8); alone = (e[..., 0].sum(1) / full[..., 1].sum(1)).cpu(); return torch.cat([torch.tensor(out), alone[:, None]], 1)
for nm, xs in (('as it is', 0), ('own memory emptied at every look, the notebooks stay', 1 << 29)):
    v = lines_D(xs); w = (v[:, 0] >= .754, v[:, 3] >= .562, v[:, 1] > .65, v[:, 2] > .80); print(f'{nm:54s} | 1 D (.754) {float(v[:, 0].mean()):.3f} ({float(v[:, 0].std() / 4):.3f}) passed by {int(w[0].sum())} | 2 D (.562) {float(v[:, 3].mean()):.3f} ({float(v[:, 3].std() / 4):.3f}) {int(w[1].sum())} | 4 D3 (.65) {float(v[:, 1].mean()):.3f} ({float(v[:, 1].std() / 4):.3f}) {int(w[2].sum())} | 4 F (.80) {float(v[:, 2].mean()):.3f} ({float(v[:, 2].std() / 4):.3f}) {int(w[3].sum())} | all four {int((w[0] & w[1] & w[2] & w[3]).sum())} of 16', flush=True)
    print('     1 D of each infant', ' '.join(f'{x:.2f}' for x in v[:, 0].tolist()), '| D3', ' '.join(f'{x:.2f}' for x in v[:, 1].tolist()), '| F', ' '.join(f'{x:.2f}' for x in v[:, 2].tolist()))
