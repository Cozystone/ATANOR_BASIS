# the new rule of childhood read off the lives themselves: how fast the belly empties at rest, by ripening time
import sys; sys.argv = sys.argv[:1]; sys.path.insert(0, 'fast6')
import torch, engine as E
from engine import *
th = load(['out/snap/tp_ADGHKNPR_4283_u600.pt']); opts = torch.full((1,), 18615561, dtype=torch.int32, device=DEV)
for tight in (0, 4, 8):
    X, a, ph, W_, _, mk, _, _, _, _ = live(th, rooms([{'N': 3000}]), 5, RECORD | 256, opts=opts, gap=1., span=64., T=64, form=torch.tensor([[0, tight << 25, 0, 0]], dtype=torch.int32, device=DEV)); b = X[0, :, :, 32]; al = (mk[0] & 1) > 0; d = ph[0, 1:] - ph[0, :-1]; tau = torch.where((d > 0) & (d < .5), 1 / d.clamp(min=1e-6), torch.full_like(d, float('nan'))).nanmedian(0).values; rest = (a[0, :-1] == 3) & al[1:] & (b[1:] > .01); q = (b[:-1] - b[1:])
    print('tight', tight / 8, ' '.join(f'{ta}: ' + '/'.join('%.3f' % x for x in torch.quantile(q[:, (tau - ta).abs() < .3][rest[:, (tau - ta).abs() < .3]], torch.tensor([.1, .5, .9], device=DEV)).tolist()) for ta in (3, 7, 12, 18)))
