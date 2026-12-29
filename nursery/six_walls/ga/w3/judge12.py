import re, glob, sys; sys.stdout.reconfigure(encoding='utf-8')
W = sys.argv[2] if len(sys.argv) > 2 else 'recall ear one news2'; L = 'recall ear lampear'
for f in sorted(glob.glob(sys.argv[1])):
    R = {}
    for l in open(f, encoding='utf-8'):
        m = re.match(r'^(.+?) *\| ([\d.]+) ([\d.]+) \(', l)
        if m: R[m.group(1).strip()] = float(m.group(3))
    if W not in R: print(f, 'not ready'); continue
    d = {k: R[W] - R[f'{W} {k}'] for k in ('mute', 'other', 'any', 'deaf', 'void') if f'{W} {k}' in R}; g = R.get(L, 0)
    print(f"{f[:-4]} | {W}: {R[W]:.3f} (gate {g:.3f}) | " + ' '.join(f"{k} {R[W + ' ' + k]:.3f}" for k in d) + (f" | least -{min(d.values()):.3f} ({min(d, key=d.get)}) {'STANDS' if R[W] > .8 and min(d.values()) > .05 and R[W] > g - .03 else 'no'}" if d else '') + ' | ' + ' '.join(f"{k[len(W) + 1:]} {x:.3f}" for k, x in R.items() if k.startswith(W + ' ') and k[len(W) + 1:] not in d) + ' | gate: ' + ' '.join(f"{k[len(L) + 1:]} {x:.3f}" for k, x in R.items() if k.startswith(L + ' ')) + ' | ' + ' '.join(f"{k} {x:.3f}" for k, x in R.items() if not k.startswith(W) and not k.startswith(L)))
