"""python short.py file...  : the long lines of go/say, short"""
import re, sys
for f in sys.argv[1:]:
    for l in open(f, encoding='utf-8').read().splitlines():
        m = re.match(r'(.{66,}?) +\| eats between calls ([\d.]+).*?feeds ([\d.?]+), does nothing ([\d.?]+), HURTS ([\d.?]+) \| just turned: feeds ([\d.?]+).*?visit by visit ([\d.? ]+) \| what a call brought her \(1 = fed\) ([\d. -]+) \| full ([\d.]+)(?: \| trust ([\d. -]+))?', l)
        print('   ' + m[1].strip()[:52].ljust(52), 'eats', m[2], '| knows feeds/nothing/hurts', m[3], m[4], m[5], '| turned', m[6], '| named', m[7], '| BROUGHT', m[8], '| full', m[9], '| trust', m[10] or '') if m else print(l[:200])
