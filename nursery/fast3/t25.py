# the push of a part added up from pieces is the push of the whole part.  python fast3/t25.py
import sys; sys.argv = sys.argv[:1]
import torch; from engine import *
B = [3, 11, 393, 395]; M = 4; th = born(range(1, 5)); opts = torch.tensor(B, dtype=torch.int32, device=DEV); Z = live(th, rooms([{k: 40 for k in KINDS}] * M), 9, opts=opts); out = []
for cuts in (1, 2, 3):
    w = th.clone(); torch.cuda.reset_peak_memory_stats(); learn(w, Adam(w), Z, torch.Generator(device=DEV).manual_seed(5), opts=opts, epochs=1, parts=2, lr=1e-3, cuts=cuts); out.append(w); print('pieces', cuts, 'largest change of a weight', float((w - th).abs().max()), 'difference to one piece', float((w - out[0]).abs().max()), 'most memory %.2f GB' % (torch.cuda.max_memory_allocated() / 1e9))
