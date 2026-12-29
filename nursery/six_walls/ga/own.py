import re,glob,statistics as st,sys
R=re.compile(r'OWN seed (\d+) day (\S+) wrong familiar (\S+) new (\S+) square familiar (\S+) new (\S+) half (\S+) (\S+)')
P=re.compile(r'seed (\d+) day (\S+) \|')
def rows(f,cut):
    d={}
    for l in open(f,encoding='utf-8'):
        m=P.search(l)
        if m and not l.startswith('OWN'):
            x=l.strip().split(' | ',1)[1]
            if cut: x=re.sub(r' \| with doubt:.*','',x)
            d[(int(m[1]),float(m[2]))]=x
    return d
pat,ref,cut=sys.argv[1],sys.argv[2],sys.argv[3]=='1'
theirs=rows(ref,cut); mine={}; own={}
for f in glob.glob(pat):
    mine.update(rows(f,cut))
    for l in open(f,encoding='utf-8'):
        m=R.search(l)
        if m: own[(int(m[1]),float(m[2]))]=[float(x) for x in m.groups()[2:]]
print('rows of my copy',len(mine),'equal to theirs to the last digit',sum(mine[k]==theirs.get(k) for k in mine))
for d in sorted({k[1] for k in own}):
    v=[own[k] for k in own if k[1]==d]
    print('day %6.1f births %2d | wrong against silence (1): familiar %.2f new %.2f | mean square of likeness %.3f %.3f | likeness %.3f %.3f | births worse than silence: familiar %d new %d'%((d,len(v))+tuple(st.mean(x[i] for x in v) for i in range(6))+(sum(x[0]>1 for x in v),sum(x[1]>1 for x in v))))
