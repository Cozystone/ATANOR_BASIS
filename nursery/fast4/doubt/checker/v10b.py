# two of my readings once more with the independent judge in seconds (slow5.py + the mended bite), on the processor, four infants
import os, sys, time
os.environ['CUDA_VISIBLE_DEVICES'] = '-1'; sys.dont_write_bytecode = True
NUR = 'D:/claude-tmp/claude/s/395610002517/scratchpad/nursery'; sys.path[:0] = [NUR + '/tmp', NUR + '/tmp/g3sec/judge']; sys.argv = sys.argv[:1]
import torch, g3sec_by_second as B, slow5 as S
torch.set_num_threads(6); os.chdir(NUR); Pl = S.Pl; old = Pl.beat; CUT = [None]
def beat(p, look, store, lamp, sound, felt, st, opts, el=None):
    if CUT[0] is not None: last = st[2].clone(); last[..., CUT[0]] = 0; st = (st[0], st[1], last, st[3])
    return old(p, look, store, lamp, sound, felt, st, opts, el)
Pl.beat = beat; bs = (4283, 4284, 4285, 4286); p = Pl.load([f'out/snap/tp_ADGHKNPR_{b}_u600.pt' for b in bs]); op = 18615561
f = lambda q: ' '.join(f'{a:.3f} ({b:.3f})' for a, b in q)
for r, n in (('G', 6000), ('K', 600), ('A', 600), ('R', 600)):
    for nm, c in (('as it is', None), ('look of what stood beside it cut', slice(0, 24))):
        t0 = time.time(); CUT[0] = c; hit, ask, w = S.judge(p, r, n, 2077, op, 1.); print(f'room {r}, {nm:34s}', f([S.share(hit[m], ask[m]) for m in range(4)]), f'{time.time() - t0:.0f} s', flush=True)
CUT[0] = None
for pace in (1., .5, .25, 'u'):
    for nm, o in (('bite felt by the second', op), ('bite felt whole', op & ~16777216)):
        hit, ask, w = S.judge(p, 'N', 500, 2078, o, pace); q = [S.ruler(w, m, 500) for m in range(4)]; print(f'room N, pace {pace}, {nm:24s} middle error from 24 s on (se)', ' '.join(f"{x['from24'][0] if isinstance(x['from24'], (tuple, list)) else x['from24']}" for x in q), flush=True)
