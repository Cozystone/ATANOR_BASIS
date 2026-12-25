# the new rule of childhood read off the lives themselves: the size of a meal taken on time, by ripening time (births of the rearing never see the exam's form here)
import sys; sys.argv = sys.argv[:1]; sys.path.insert(0, 'fast6')
import torch, engine as E
from engine import *
th = load(['out/snap/g3u_ADGHKNPR_3334_u8000.pt']); opts = torch.full((1,), 18615561, dtype=torch.int32, device=DEV)
for small, fl in ((0, 0), (4, 0), (8, 0), (8, HID)):
    X, a, ph, W_, _, mk, _, _, _, _ = live(th, rooms([{'N': 6000}]), 5, RECORD | GREEDY | 256 | fl, opts=opts, gap=1., span=64., T=64, form=torch.tensor([[0, small << 25, 0, 0]], dtype=torch.int32, device=DEV)); b = X[0, :, :, 32]; al = (mk[0] & 1) > 0; tc = (W_[0].long() & 1) > 0; d = ph[0, 1:] - ph[0, :-1]; tau = torch.where((d > 0) & (d < .5), 1 / d.clamp(min=1e-6), torch.full_like(d, float('nan'))).nanmedian(0).values
    ate = tc[:-1] & al[1:] & (ph[0, :-1] >= 1 - 3e-4) & (ph[0, :-1] < 1 + 1e-3) & (b[1:] < .999) & (b[:-1] > .05); q = b[1:] - b[:-1] + .02
    print('small', small / 8, 'exam' if fl else 'lived', ' '.join(f'{ta}: ' + '/'.join('%.3f' % x for x in torch.quantile(q[:, (tau - ta).abs() < .3][ate[:, (tau - ta).abs() < .3]], torch.tensor([.1, .5, .9], device=DEV)).tolist()) for ta in ((3, 4, 7, 12, 18) if not fl else (5, 8, 11, 14, 17)) if int(ate[:, (tau - ta).abs() < .3].sum()) > 20), '| belly at the end %.2f, alive %.2f' % (float(b[-1][al[-1]].mean()), float(al[-1].float().mean())))
