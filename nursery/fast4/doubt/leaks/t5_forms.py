# (4) is the exam form easier than the lived one?  The same infants, greedy, belly held at .2, one look a second, in the exam form, in the lived form without the childhood's extras, and in the lived form as this rearing gives it.
from kit import *
bs = list(range(4271, 4287)); th, op = brains(bs); n = 640; R = 'ADGHKNPR'; M = 16
form = torch.tensor([[0 | 8 << 8, 0 | (1 << KINDS.index('K')) << 8, 8 | 50 << 8, 0 | 0 << 8 | 10 << 16]] * M, dtype=torch.int32, device=DEV)
def right(flags, fm, m=n, **k):
    out = []
    for r in R:
        c = m * (3 if r == 'G' else 1); s = 0.
        for q in range(3 if r == 'G' else 1): e = livex(th, rooms([{r: m}] * M), 300 + 17 * q, flags=flags, form=fm, opts=op, gap=1., T=64, **k)['end']; s = s + e.view(M, m, 8).sum(1)
        out.append((s[:, 0] / s[:, 1]).cpu())
    return torch.stack(out, 1)      # infants x rooms
A_ = {'exam form': right(HID | GREEDY, None), 'lived form, plain': right(GREEDY, None), 'lived form as in this rearing': right(GREEDY, form)}
for k, v in A_.items(): print(f'{k:32s}', ' '.join(f'{r} {float(v[:, i].mean()):.3f}' for i, r in enumerate(R)), flush=True)
d = A_['exam form'] - A_['lived form, plain']; print(f'{"exam - lived plain (se, infants)":32s}', ' '.join(f'{r} {float(d[:, i].mean()):+.3f} ({float(d[:, i].std() / 4):.3f})' for i, r in enumerate(R)))
d = A_['exam form'] - A_['lived form as in this rearing']; print(f'{"exam - lived as reared (se)":32s}', ' '.join(f'{r} {float(d[:, i].mean()):+.3f} ({float(d[:, i].std() / 4):.3f})' for i, r in enumerate(R)))
# room A: how often does the food move on in a life of the all-knowing one, and of the infants?
def moves(flags, fm, seed=400, m=2000, kk=th[:1], oo=op[:1]):
    MM = len(kk); z = livex(kk, rooms([{'A': m}] * MM), seed, flags=flags | RECORD, form=None if fm is None else fm[:MM], opts=oo, gap=1., T=64); st = z['EX']; return ((st[:, 1:] != st[:, :-1]).sum(1).float(), z)
for nm, fl, fm in (('exam form', HID | ANSWER, None), ('lived form, plain', ANSWER, None), ('lived as reared', ANSWER, form)): c, _ = moves(fl, fm); c = c[0]; print(f'room A, the all-knowing one, {nm:20s}: the state moves on {float(c.mean()):.2f} ({float(c.std() / len(c) ** .5):.2f}) times a life; lives in which it never does {float((c == 0).float().mean()):.3f}; never after 20 s ' + f"{float((_['EX'][0, 21:] == _['EX'][0, 20:21]).all(0).float().mean()):.3f}", flush=True)
for nm, fl, fm in (('exam form', HID | GREEDY, None), ('lived form, plain', GREEDY, None)):
    c, z = moves(fl, fm, m=500, kk=th, oo=op); st = z['EX']; still = (st[:, 21:] == st[:, 20:21]).all(1); ok, pr = (z['mk'] & 2) > 0, ((z['mk'] & 4) > 0) & ((z['mk'] & 1) > 0); f = lambda w: ((ok & pr & w[:, None]).sum((1, 2)) / (pr & w[:, None]).sum((1, 2))).cpu(); a, b = f(still), f(~still); print(f'room A, 16 infants, {nm:20s}: moves a life {float(c.mean()):.2f}; share of lives with no move after 20 s {float(still.float().mean()):.3f}; right there {float(a.mean()):.3f} ({float(a.std() / 4):.3f}), in the others {float(b.mean()):.3f} ({float(b.std() / 4):.3f})', flush=True)
