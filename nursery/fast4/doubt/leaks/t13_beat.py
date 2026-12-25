# at four looks a second only the first look of a second is asked.  Does the infant do better there than at the three looks nobody asks about (does it know when it counts)?  exam form, belly held, 16 practice infants
from kit import *
bs = list(range(4271, 4287)); th, op = brains(bs); n = 300
print('right share at the first (asked), second, third, fourth look of the asked seconds; first - mean of the others (se over infants)')
for r in 'ADKR':
    z = livex(th, rooms([{r: n}] * 16), 1500 + ord(r), opts=op, gap=.25, T=256); mk = z['mk'].view(16, 64, 4, n); ok, pr, al = (mk & 2) > 0, (mk & 4) > 0, (mk & 1) > 0; sec = (pr & al)[:, :, :1]      # the seconds that are asked
    q = torch.stack([(ok[:, :, k] & sec[:, :, 0]).sum((1, 2)) / sec[:, :, 0].sum((1, 2)) for k in range(4)], 1).cpu(); d = q[:, 0] - q[:, 1:].mean(1); print(f'  {r}: ' + ' '.join(f'{float(x):.3f}' for x in q.mean(0)) + f' | {float(d.mean()):+.4f} ({float(d.std() / 4):.4f})', flush=True); del z
