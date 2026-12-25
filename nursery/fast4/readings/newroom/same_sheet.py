"""the earlier brains on the very same sheet of the drawn rules (and of E, C, S, l, i): one judge, one seed"""
import sys, importlib, json, glob; sys.path.insert(0, 'fast4'); sys.argv = sys.argv[:1] + ['-']
import torch; torch.set_num_threads(6)
import plain_5 as J, infant2 as I
for m in ('rooms2', 'rooms3', 'rooms4', 'roomsE', 'roomsK', 'drawrooms', 'broad'): importlib.import_module(m)
S = 'out/snap/tp_ADGHKNPR_%d_u600.pt'
sets = [('drawn sixteen, lived 4M', 0, sorted(glob.glob('out/inffullmany-corr_Z_20[1-4].pt'))), ('drawn four, lived 4M', 0, sorted(glob.glob('out/inffullfour-corr_Y_20[1-4].pt'))), ('eight rooms 4M, no gifts', 0, [f for f in sorted(glob.glob('out/inf*corr_ADGHKNPR_10[12].pt')) if 'plain' in f or 'fullwide' in f][:4])]
sets += [(f'seconds, gifts {o}', o, [S % b for b in range(a, a + 4)]) for o, a in ((18352385, 4271), (18353409, 4275), (18353417, 4279), (18615561, 4283))]
for name, op, f in sets:
    if not f: print(name, 'no file'); continue
    try: p = J.load(f)
    except Exception as e: print(name, repr(e)[:160]); continue
    print(name, [x.split('/')[-1][:-3][-34:] for x in f][:2], {k: ' '.join('%.3f' % x for x in J.sit(p, k, 1500, 9902, op, fed=True)) for k in 'ZEl'}, flush=True)
