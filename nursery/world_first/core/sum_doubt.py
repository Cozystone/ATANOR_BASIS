"""python sum_doubt.py FILE [DAYS] : the same wires asked twice: the ear corrects its own direction only (as in life), or spread by doubt (Kalman filter)"""
import re,sys,collections
D=collections.defaultdict(list)
for l in open(sys.argv[1]):
    m=re.match(r'(\S+) \S+ how (\S+) open (.+?) N (\d+) seed (\d+) day (\S+) \| familiar \S+ (\S+) worst \S+ \| last \S+ \S+ \| never \S+ (\S+) \| learnt \S+ then (\S+) \|.*half: familiar (\S+) worst (\S+) brand-new (\S+) never (\S+) \| with doubt: familiar (\S+) worst (\S+) brand-new (\S+) never (\S+) wrong (\S+) (\S+)',l)
    if m: D[(m[1],m[2],m[3],m[4],float(m[6]))].append([float(m[i]) for i in (7,9,8,10,12,13,14,15,16,17,18,19)]+[int(m[5])])
days=[float(x) for x in sys.argv[2].split(',')] if len(sys.argv)>2 else None
if __name__=='__main__':
    for k in sorted(D,key=lambda k:(k[0],k[1],k[4])):
        if days and k[4] not in days: continue
        v=D[k]; n=len(v); a=[sum(c)/n for c in zip(*v)]; print(f'forget {k[0]} how {k[1]} N {k[3]} day {k[4]:g} lives {n} | goes on: familiar {a[0]:.2f} new {a[1]:.2f} never {a[2]:.2f} | half, as in life: familiar {a[3]:.2f} new {a[4]:.2f} never {a[5]:.2f} | half, with doubt: familiar {a[6]:.2f} (lowest life {min(r[6] for r in v):.2f}) new {a[8]:.2f} (lowest {min(r[8] for r in v):.2f}) never {a[9]:.2f} | wrong against silence {a[10]:.2f} {a[11]:.2f}')
