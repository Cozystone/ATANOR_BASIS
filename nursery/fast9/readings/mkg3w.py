"""write fast9/runs/gate3w.txt, the births of the second judgement.   python tmp/mkg3w.py HH:MM "GIFTS|what is different" ["GIFTS steady=0|.." ..]      arms in the order of least given first; words after the gifts change the childhood of that arm; births from 3337, four an arm (the first three are judged)"""
import sys
from pathlib import Path
when, arms = sys.argv[1], [a.split('|', 1) for a in sys.argv[2:]]; p = Path('fast9/runs/gate3w.txt'); assert not p.exists(), 'there is already such a file'
out = [f'ups=8000 every=300 lives=1024 n=1024 dice=30925 floorA=.724      # the judged births of the second chance of the stricter gate 3; lines, arms and what is given are in research/E31-small-gates.md, written and pushed before these were born (12-25 {when})']; b = 3337
for g, what in arms:
    out.append(f'# {g}: {what}'); g, *w = g.split(); c = dict(x.split('=') for x in 'uneven=1 steady=.5 lampR=.5 easeR=.5 half=.5 miss=.01 easeD=.5 bare=K sharp=1.5 care=.3 lr=.001 cool=.75 fed=.5'.split()); assert all(x.split('=')[0] in c for x in w), w; c.update(x.split('=') for x in w)
    for _ in range(4): out.append(f'g3w {b} ADGHKNPR gifts={g} ' + ' '.join(f'{x}={y}' for x, y in c.items())); b += 1
p.write_text('\n'.join(out) + '\n', encoding='utf-8', newline='\n'); print(p.read_text(encoding='utf-8'))
