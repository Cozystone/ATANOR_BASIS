"""the rearing's own exams of a run, room by room, the four births of an arm averaged, age by age.   python tmp/ages.py OUTFILE [TAG] ..."""
import re, sys
for spec in sys.argv[1:]:
    f, _, tag = spec.partition(':'); R = {}
    for l in open(f, encoding='utf-8', errors='replace'):
        m = re.match(r'\d\d:\d\d (\w+?)_(\w+?)_(\d+) (\d+) [\d.]+M \| (.*)', l)
        if not m or (tag and m[1] != tag): continue
        R.setdefault((m[1], int(m[4])), {})[int(m[3])] = {r: float(v) for r, v in re.findall(r'\b([A-Z]) ([\d.]+) [+-]', m[5])}
    for (t, u), d in sorted(R.items()): ks = 'ADGHKNPR'; print(f'{t:5s} u{u:<5d}', ' '.join(f"{k} {sum(x[k] for x in d.values()) / len(d):.3f}" for k in ks), '| A', ' '.join(f"{d[b]['A']:.2f}" for b in sorted(d)), '| N', ' '.join(f"{d[b]['N']:.2f}" for b in sorted(d)), '| G', ' '.join(f"{d[b]['G']:.2f}" for b in sorted(d)))
