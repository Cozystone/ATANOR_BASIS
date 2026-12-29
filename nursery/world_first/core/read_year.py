import re,collections
D=collections.defaultdict(dict)
for l in open('out/year_strict2.txt'):
    m=re.search(r'seed (\d+) day (\S+) \| familiar \S+ (\S+) worst (\S+) \| last \S+ (\S+) \| never \S+ (\S+) \| learnt (\S+) then (\S+) \| level (\S+) (\S+)',l)
    D[int(m[1])][float(m[2])]=[float(x) for x in m.groups()[2:]]
print('births',len(D),'days',sorted(D[4001]))
ok=0
for s in sorted(D):
    e,m=D[s][364.6],D[s][365.0]; lo=min(v[6] for v in D[s].values()); hi=max(v[7] for v in D[s].values())
    a=e[5]>=.7 and m[5]>=.7; b=e[0]>=.7 and m[0]>=.7; c=lo>=.15 and hi<=.40; ok+=a and b and c
    print(s,'brand-new %.3f %.3f'%(e[5],m[5]),'familiar %.3f %.3f'%(e[0],m[0]),'never %.2f %.2f'%(e[3],m[3]),'level %.2f-%.2f'%(lo,hi),'A',a,'B',b,'C',c)
n=len(D); f=lambda d,i: sum(D[s][d][i] for s in D)/n
print('A brand-new evening %.3f morning %.3f | B familiar %.3f %.3f | never %.3f %.3f | births passing A-C alone %d of %d'%(f(364.6,5),f(365.0,5),f(364.6,0),f(365.0,0),f(364.6,3),f(365.0,3),ok,n))
for d in sorted(D[4001]): print('day %g familiar %.3f brand-new %.3f never %.3f lowest familiar %.2f'%(d,f(d,0),f(d,5),f(d,3),min(D[s][d][0] for s in D)))
