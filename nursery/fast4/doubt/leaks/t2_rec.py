# lives for the readers: four infants (one an arm), all eight rooms, uneven looks, exam form; and as reared.  The core as handed on is recorded too.
from kit import *
import time
bs = [4271, 4275, 4279, 4283]; th, op = brains(bs); n = 96; kd = rooms([{k: n for k in 'ADGHKNPR'}] * 4)
form = torch.tensor([[0 | 8 << 8, 0 | (1 << KINDS.index('K')) << 8, 8 | 50 << 8, 0 | 0 << 8 | 10 << 16]] * 4, dtype=torch.int32, device=DEV)
for tag, kw in (('exam_u', dict(gap=-1., T=168)), ('exam_4', dict(gap=.25, T=256)), ('reared', dict(gap=0., T=64, span=0., uneven=torch.ones(4, device=DEV), form=form, flags=RECORD, floor=0.))):
    t0 = time.time(); z = livex(th, kd, 21, opts=op, state=True, **kw); torch.save({k: z[k].cpu() for k in ('X', 'a', 'mk', 'DT', 'FE', 'H')} | dict(kinds=kd.cpu().view(4, -1), bs=bs), f'tmp/g3doubt/leaks/t2_{tag}.pt'); print(tag, round(time.time() - t0, 1), 's, most memory %.2f GB' % (torch.cuda.max_memory_allocated() / 1e9), flush=True); del z; torch.cuda.empty_cache()
