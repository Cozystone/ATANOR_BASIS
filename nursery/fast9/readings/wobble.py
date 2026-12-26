"""how much the rooms' scores swing from one reading to the next: python tmp/wobble.py TAG.."""
import sys,re
for t in sys.argv[1:]:
    D={}
    for l in open(f'trial/{t}.log',encoding='utf8',errors='replace'):
        m=re.match(r'\d\d:\d\d '+re.escape(t)+r' (\d+) (\d+) \|',l)
        if m: D.setdefault(m[1],{})[int(m[2])]={k:float(v) for k,v in re.findall(r'\| (\S) \S+ wiped \S+ alone (\S+)',l)}
    r=[]
    for s,d in D.items():
        u=sorted(d); st=[sum(abs(d[b][k]-d[a][k]) for k in d[a])/len(d[a]) for a,b in zip(u,u[1:])]; big=sum(abs(d[b][k]-d[a][k])>.15 for a,b in zip(u,u[1:]) for k in d[a]); r+=[sum(st)/max(1,len(st))]; print(t,s,u,'swing',' '.join('%.3f'%x for x in st),'| jumps over .15:',big)
    print(t,'mean swing %.3f'%(sum(r)/max(1,len(r))))
