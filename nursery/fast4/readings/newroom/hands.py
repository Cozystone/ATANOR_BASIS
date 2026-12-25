"""the eight held-out drawn rules one by one: straight hands (4 c e q) and crossed hands (3 7 p w), earlier brains and new ones, one judge, one sheet"""
import sys, importlib, glob; half = sys.argv[1]; sys.path.insert(0, 'fast4'); sys.argv = sys.argv[:1] + ['-']
import torch; torch.set_num_threads(5)
import plain_5 as J, infant2 as I
for m in ('rooms2', 'rooms3', 'rooms4', 'roomsE', 'roomsK', 'drawrooms', 'broad'): importlib.import_module(m)
S = 'out/snap/tp_ADGHKNPR_%d_u600.pt'
sets = [('many (lived there)', 0, sorted(glob.glob('out/inffullmany-corr_Z_20[1-4].pt'))), ('four (lived there)', 0, sorted(glob.glob('out/inffullfour-corr_Y_20[1-4].pt'))), ('eight rooms, old', 0, sorted(glob.glob('out/inffullplain-corr_ADGHKNPR_10[12].pt')))]
sets += [(f'eight rooms, new {o}', o, [S % b for b in range(a, a + 4)]) for o, a in ((18352385, 4271), (18353409, 4275), (18353417, 4279), (18615561, 4283))]
for name, op, f in (sets[:3] if half == '0' else sets[3:5] if half == '1' else sets[5:]):
    p = J.load(f); v = {k: J.sit(p, k, 600, 9903, op, fed=True) for k in '4ceq37pw'}; m = lambda ks: sum(v[k] for k in ks) / 4
    print(f'{name:26s} straight', ' '.join('%.3f' % x for x in m('4ceq')), '| crossed', ' '.join('%.3f' % x for x in m('37pw')), '|', ' '.join(f'{k} {float(v[k].mean()):.2f}' for k in '4ceq37pw'), flush=True)
