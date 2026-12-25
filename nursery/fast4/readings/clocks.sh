# the food clock of a look's infants, one line a wiring.   bash tmp/clocks.sh TAG U N "BIRTH:GIFTS .."
cd /d/claude-tmp/claude/s/395610002517/scratchpad/nursery; L=""; for x in $4; do L="$L out/snap/$1_${R8:-ADGHKNPR}_${x%:*}_u$2.pt:${x#*:}"; done
PYTHONUTF8=1 python fast4/clockN.py $3 5 $L 2>&1 | python -c "
import sys, re
g = {}
for x in sys.stdin:
    m = re.match(r'\S+_(\d+)_u\d+ (\d+) ([\d.]+)/([\d.]+)/([\d.]+)/([\d.]+) \| (\S+)', x)
    if m: g.setdefault(m[2], []).append((m[1], *[float(m[i]) for i in range(3, 7)]))
for k, v in g.items(): print(k, len(v), '| at 1, 2, 4 a second, uneven, mean', ' '.join('%.3f' % (sum(r[i] for r in v) / len(v)) for i in range(1, 5)), '| keep all four:', sum(all(y <= .12 for y in r[1:]) for r in v), '| 4/s each', ' '.join('%.3f' % r[3] for r in v), '| 2/s each', ' '.join('%.3f' % r[2] for r in v))
"
