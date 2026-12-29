"""python sum_half.py FILE [DAYS] : goes on by itself, and fills in the missing half, each against tunes never heard"""
import re,sys,collections
D=collections.defaultdict(list)
for l in open(sys.argv[1]):
    m=re.match(r'(\S+) \S+ how (\S+) open (.+?) N (\d+) seed (\d+) day (\S+) \| familiar \S+ (\S+) worst \S+ \| last \S+ \S+ \| never \S+ (\S+) \| learnt \S+ then (\S+) \|.*half: familiar (\S+) worst (\S+) brand-new (\S+) never (\S+)',l)
    if m: D[(m[1],m[2],m[3],m[4],float(m[6]))].append([float(m[i]) for i in (7,9,8,10,11,12,13)])
days=[float(x) for x in sys.argv[2].split(',')] if len(sys.argv)>2 else None
for k in sorted(D,key=lambda k:(k[0],k[4])):
    if days and k[4] not in days: continue
    v=D[k]; n=len(v); a=[sum(c)/n for c in zip(*v)]; print(f'forget {k[0]} how {k[1]} N {k[3]} day {k[4]:g} lives {n} | goes on: familiar {a[0]:.2f} brand-new {a[1]:.2f} never {a[2]:.2f} | fills in the half: familiar {a[3]:.2f} (lowest life {min(r[3] for r in v):.2f}) brand-new {a[5]:.2f} never {a[6]:.2f}')
