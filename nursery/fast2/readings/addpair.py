# the same price check with one simple question only: "this thing beside that one" (look + what lies beside it).  How far does a one-stroke pair memory carry a grown infant in room G when nobody holds the belly?
import sys; sys.argv = [sys.argv[0]] + ['1', '', '3101'] ; exec(open('tmp/g3lead/addmem.py').read().split("n, ks, fs =")[0])
p = load([f'out/snap/g3b_ADGHKNPR_{b}_u2000.pt' for b in (3101, 3103, 3109)]); one = lambda *s: torch.tensor([[float(x in s) for x in names]], device=DEV)
for nm, q in (('look+beside', one('look', 'beside')), ('look', one('look')), ('both', torch.cat([one('look', 'beside'), one('look')]))):
    for kap in (4., 12.): print('G', f'{nm:12s} sharpness {kap:3.0f}', ' | '.join('B %.0f: alive %.2f whole %.2f' % (B, *life(p, 'G', 512, 5, 3, B, q, False, kap=kap)[1:]) for B in (2., 4., 8., 16.)), flush=True)
