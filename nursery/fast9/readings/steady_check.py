"""how the looks fall in the lives of room N and of another room, with steady = 0 and 4 eighths"""
import sys; sys.path.insert(0, 'fast9'); sys.argv = sys.argv[:1]
import torch, engine as E
from engine import *
import inspect; print([p for p in inspect.signature(live).parameters])
th = load(['out/snap/g3u_ADGHKNPR_3334_u8000.pt'] * 2); opts = torch.tensor([18615561] * 2, dtype=torch.int32, device=DEV); form = torch.zeros(2, 4, dtype=torch.int32, device=DEV); form[1, 1] = 4 << 25
for r in 'NA':
    out = live(th, rooms([{r: 512}] * 2), 7, opts=opts, gap=0., span=64., T=128, uneven=torch.ones(2, device=DEV), form=form); DT = [x for x in out if torch.is_tensor(x) and x.dtype == torch.float32 and x.dim() == 3]
    mk = out[5]; print(r, [tuple(x.shape) for x in DT])
    d = out[8]; al = (mk & 1) > 0
    for m in range(2):
        s = ((d[m] == 1) | ~al[m]).all(0); print(r, 'steady', ['0', '4/8'][m], 'lives whose looks are all one second apart: %.3f' % float(s.float().mean()), '| mean gap in the others %.3f' % float(d[m][:, ~s][al[m][:, ~s]].mean()))
