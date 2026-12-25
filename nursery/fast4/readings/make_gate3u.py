"""writes fast4/runs/gate3u.txt, the judged births of the stricter gate 3.   python tmp/make_gate3u.py two|three UPS
   two: the parts 8 and 1024 crossed, all or none left out of all; three: 8, 1024 and 262144, each in eight births and out of eight (the rule that chooses is in runs/tlook13.txt)"""
import sys
from pathlib import Path
design, ups = sys.argv[1], int(sys.argv[2]); base = 1 + 256 + 2048 + 524288 + 1048576 + 16777216
p = Path('fast4/runs/gate3u.txt'); assert not Path('trial/gate3u.log').exists(), 'these births are born already'
rec = "uneven=1 lampR=.5 easeR=.5 half=.5 miss=.01 easeD=.5 bare=K sharp=1.5 care=.3 lr=.001 cool=.75 fed=.5"
arms = {'two': [(0, 'the least given'), (8, 'and an untried act is not known'), (1024, 'and a rest is an episode too'), (1032, 'and both')],
        'three': [(262144, 'and all or none in the core'), (8, 'and an untried act is not known'), (1024, 'and a rest is an episode too'), (262144 + 1032, 'and all three')]}[design]; b = 3321
s = [f"ups={ups} every=300 lives=1024 n=1024 dice=30601 floorA=.724      # the judged births of the stricter gate 3; lines and arms are in research/E31-small-gates.md, written and pushed before these were born"]
for g, nm in arms:
    s.append(f"# {base + g} {nm}")
    for _ in range(4): s.append(f"g3u {b} ADGHKNPR gifts={base + g} {rec}"); b += 1
p.write_text('\n'.join(s) + '\n', encoding='utf-8', newline='\n'); print('\n'.join(x[:200] for x in s if x[0] == '#' or x.startswith('ups')))
