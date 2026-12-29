"""the line of 06:57, read from the printed sheets: python judge9.py 'glob' ; five cuts against the whole in the last third, for the two forms (both heeds learnt | the gate of the lamp)"""
import sys, glob, re; sys.stdout.reconfigure(encoding='utf-8')
for f in sorted(glob.glob(sys.argv[1])):
    R = {}
    for l in open(f, encoding='utf-8'):
        m = re.match(r'^(.{24}) \| ([\d.]+) ([\d.]+) \(', l)
        if m: R[m.group(1).strip()] = float(m.group(3))
    if 'recall ear' not in R: print(f, 'not ready'); continue
    n_ = f.split('house9')[1][:-4]
    for name, w in (('learnt', 'recall ear'), ('gate', 'recall ear lampear')):
        if w not in R: continue
        g = lambda k: R.get(f'{w} {k}', R.get(f'recall ear {k}')); five = {k: g(k) for k in ('mute', 'other', 'any', 'deaf', 'void')}; d = {k: R[w] - x for k, x in five.items() if x is not None}
        print(f"{n_:58s} {name:7s} whole {R[w]:.3f} | " + ' '.join(f'{k} {five[k]:.3f}' for k in d) + f" | least -{min(d.values()):.3f} ({min(d, key=d.get)}) {'STANDS' if R[w] > .8 and min(d.values()) > .05 else 'no'}" + (f" | brain's memory gone {R.get('recall ear blank', 0):.3f}, given {R.get('recall ear given', 0):.3f}, last {R.get('last', 0):.3f}, often {R.get('often', 0):.3f}, table {R.get('table ear', 0):.3f}" if name == 'learnt' else ''))
