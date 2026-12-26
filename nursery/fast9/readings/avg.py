"""mean of a birth's own snapshots (slow weights): python tmp/avg.py NEW PATTERN_with_SEED_and_UPD u,u,u seed.."""
import sys, torch
new, pat, us, *ss = sys.argv[1:]
for s in ss:
    d=[torch.load(pat.replace('SEED',s).replace('UPD',u),weights_only=True,map_location='cpu') for u in us.split(',')]
    torch.save({k:(sum(x[k].double() for x in d)/len(d)).to(d[0][k].dtype) if d[0][k].is_floating_point() else d[-1][k] for k in d[0]}, new.replace('SEED',s))
