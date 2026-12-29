"""Why are old things lost: is it that the new thing needs the links of the old, or that small random steps pile up?  (12-30 02:00)
If it is random steps, the MEAN of a copy's evenings (and halfway back to the newborn) keeps the old and still has the new.  Nothing is learnt here, only links averaged.
python night/live/mean_of_days.py SHEET TAG LAST KINDS copy,copy,.."""
import sys, os; ARG = sys.argv[1:]; sys.path[:0] = ['fast9', '.', 'gates', 'body']; sys.argv = ['x', '-']
import torch, anyroom as Y
torch.cuda.set_per_process_memory_fraction(3 / (torch.cuda.get_device_properties(0).total_memory / 2 ** 30)); E = Y.E; OP = 1901858568; CH = 'yIL892ADGHKNPRJm'; SHEET, TAG, LAST, KN = int(ARG[0]), ARG[1], int(ARG[2]), ARG[3]
b = {k: v[0].cpu() for k, v in E.named(E.load(['out/snap/sib1_yIL892ADGHKNPRJm_4286_u24.pt'])).items()}; D = [torch.load(f'night/live/{TAG}/d{d}.pt', map_location='cpu', weights_only=False) for d in range(1, LAST + 1)]
def see(name, q, day0=[]):
    r = Y.lives({k: v[None].to(Y.DEV) for k, v in q.items()}, [(k, 400) for k in CH] + [(k, 1500) for k in KN], OP, SHEET, True, floors=(.2,)); o = torch.tensor([float(r[k][0][0]) for k in CH]); day0 or day0.append(o); d = o - day0[0]; w = d.argsort()[:3]
    print(f'{name:44s} childhood {o.mean():.3f} ({d.mean():+.3f}) worst {" ".join("%s %+.2f" % (CH[i], d[i]) for i in w)} |', ' '.join(f'{k} {float(r[k][0][0]):.3f}' for k in KN), flush=True)
see('day 0', b)
for m in map(int, ARG[4].split(',')):
    e = [x[m] for x in D]; mean = {k: torch.stack([x[k] for x in e]).mean(0) for k in b}; half = {k: (mean[k] + b[k]) / 2 for k in b}
    see(f'copy {m}: its last evening', e[-1]); see(f'copy {m}: mean of its {LAST} evenings', mean); see(f'copy {m}: halfway from day 0 to that mean', half)
