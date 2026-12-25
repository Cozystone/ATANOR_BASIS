# my copy of the kernel with every switch off lives the very same lives as the original
from kit import *
import time
t0 = time.time(); kernel(); print('built', round(time.time() - t0, 1), 's', flush=True)
bs = [4271, 4275, 4279, 4283]; th, op = brains(bs)
for p, (gap, T) in PACES.items():
    kd = rooms([{k: 64 for k in 'ADGHKNPR'}] * 4); t0 = time.time()
    o = live(th, kd, 5, HID | GREEDY | RECORD, floor=.2, opts=op, gap=gap, span=64., T=T); z = livex(th, kd, 5, gap=gap, T=T, opts=op, state=True); torch.cuda.synchronize()
    alive = (o[5] & 1) > 0
    print(p, 'X %.1e act %d marks %d end %.1e felt %.1e' % (float(((o[0] - z['X']) * alive[..., None]).abs().max()), int(((o[1] != z['a']) & alive).sum()), int((o[5] != z['mk']).sum()), float((o[6] - z['end']).abs().max()), float(((o[9] - z['FE']) * alive).abs().max())), round(time.time() - t0, 2), 's', 'most memory %.2f GB' % (torch.cuda.max_memory_allocated() / 1e9), flush=True)
