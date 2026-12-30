# the links in life files of home4.py, as a list of named brains:  links_of.py OUT LIFE ..      from nursery ; card (the engine wants it)
import sys, os; OUT, FS = sys.argv[1], sys.argv[2:]; sys.path[:0] = ['fast9', '.', 'gates', 'body', 'night/live']; sys.argv = ['x', '-']
import torch, anyroom as Y; E = Y.E; z = []
for f in FS: q = torch.load(f, map_location=Y.DEV, weights_only=False); z.append({k: x[0].clone().cpu() for k, x in E.named(q['learner']['th']).items()}); print(os.path.basename(f), 'at look', q['looks'], 'learnt', q['learner']['n'], 'days', q['learner']['days'])
torch.save(z, OUT); print('apart, one from the next:', [round(float(sum((a[k] - b[k]).square().sum() for k in a)) ** .5, 4) for a, b in zip(z, z[1:])])
