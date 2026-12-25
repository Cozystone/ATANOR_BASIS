# record a few lives of four practice infants (one an arm), exam form and as reared, for the checks in double precision
from kit import *
bs = [4271, 4275, 4279, 4283]; th, op = brains(bs); kd = rooms([{k: 24 for k in 'ADGHKNPR'}] * 4)
form = torch.tensor([[0 | 8 << 8 | 0 << 16 | 0 << 24, 0 | (1 << KINDS.index('K')) << 8, 8 | 50 << 8, 0 | 0 << 8 | 10 << 16]] * 4, dtype=torch.int32, device=DEV)      # half=.5 bare=K fed=.5 lampR=.5 miss=.01, as in runs/gate3u.txt
out = {}
for p, (gap, T) in PACES.items(): z = live(th, kd, 11, HID | GREEDY | RECORD, floor=.2, opts=op, gap=gap, span=64., T=T); out[p] = [q.cpu() for q in z]
z = live(th, kd, 12, RECORD, floor=0., opts=op, gap=0., uneven=torch.ones(4, device=DEV), form=form); out['reared'] = [q.cpu() for q in z]
torch.save(dict(kinds=kd.cpu(), bs=bs, op=op.cpu(), out=out), 'tmp/g3doubt/leaks/t1.pt'); print('ok', os.path.getsize('tmp/g3doubt/leaks/t1.pt') / 1e6, 'MB')
