import re,sys,collections
"""Does the night keep it?  The first 20 seconds of each day's play: the string where it was yesterday, the string moved, a newborn.   python sum_night.py FILE [FROM_DAY]"""
D=collections.defaultdict(list); a=int(sys.argv[2]) if len(sys.argv)>2 else 0
for l in open(sys.argv[1]):
    m=re.search(r"day (\d+) evening .*day (\d) of this limb\) \| first \S+ s? ?of the first turn (\S+) most (\d), yesterday.s limb (\S+)",l)
    if m:
        d,k,s,top,o=int(m[1]),int(m[2]),float(m[3]),int(m[4]),float(m[5])
        if d==0 or d>=a: D['newborn' if d==0 else 'where it was yesterday' if k==2 else 'moved'].append((s,top,o))
for k,v in D.items():
    n=len(v); print(f'{k:24s} mornings {n:5d} | tied limb: share {sum(x[0] for x in v)/n:.3f}, most moved {100*sum(x[1] for x in v)/n:.0f}% | yesterday\'s limb: share {sum(x[2] for x in v)/n:.3f}')
