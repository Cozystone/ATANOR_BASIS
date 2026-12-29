"""Read the whole lives against the lines of CORE-WHOLE.md.   python read_whole.py OWN TWIN CUT TAPE [FROM_DAY]
Each FILE holds lives of one kind: OWN its own mobile ; TWIN another life's mobile ; CUT no way back ; TAPE a delay line inside, everything else the same."""
import re,sys,collections
def lives(f,lo):
    D=collections.defaultdict(lambda:collections.defaultdict(list)); bad=[]
    for l in open(f):
        if 'BROKE' in l: bad.append(l.strip()); continue
        m=re.search(r"move (\d+) seed (\d+) \| day (\d+) (\S+) \| familiar (\S+) worst \S+ \| brand-new (\S+) \| limb first minute (\S+) most (\S+), last minute (\S+) most (\S+) .*first 20 s of the first turn (\S+) most (\d), yesterday.s limb (\S+) \| level (\S+) (\S+)",l)
        if not m: continue
        g=m.groups(); mv,s,d,h=int(g[0]),int(g[1]),int(g[2]),g[3]; fam,new,_,m1,_,m2,q,qm,y,l0,l1=map(float,g[4:]); L=D[s]; L['lo'].append(l0); L['hi'].append(l1)
        if h=='evening' and d>=1: L['same' if d%mv else 'moved'].append(qm)                      # the night memory is read over the whole month
        if d<lo: continue
        L['fam_'+h].append(fam); L['new_'+h].append(new)
        if h=='evening': L['first'].append(m1); L['last'].append(m2)
    return D,bad
mean=lambda v:sum(v)/len(v) if v else float('nan')
def show(name,f,lo):
    D,bad=lives(f,lo); all_=lambda k:mean([mean(L[k]) for L in D.values() if L[k]])
    r={k:all_(k) for k in ('fam_evening','fam_morning','new_evening','new_morning','first','last','same','moved')}; r['lo']=min(min(L['lo']) for L in D.values()); r['hi']=max(max(L['hi']) for L in D.values())
    print(f"{name:5s} lives {len(D):2d} | familiar {r['fam_evening']:.2f} / {r['fam_morning']:.2f} | brand-new {r['new_evening']:.2f} / {r['new_morning']:.2f} | tied limb most moved: first minute {100*r['first']:.0f}%, last {100*r['last']:.0f}% | first 20 s of the day: string where it was {100*r['same']:.0f}%, moved overnight {100*r['moved']:.0f}% | level {r['lo']:.2f}..{r['hi']:.2f} | broken {len(bad)}")
    return D,r,bad
if __name__=='__main__':
    lo=int(sys.argv[5]) if len(sys.argv)>5 else 21; own,r,bad=show('own',sys.argv[1],lo); _,t,_=show('twin',sys.argv[2],lo); show('cut',sys.argv[3],lo); show('tape',sys.argv[4],lo)
    ok=lambda f,n,f1,l1,s,m:[f>=.80,n>=.80,f1>=.85 and l1>=.90,s>=.60 and s-m>=.15]
    E=ok(min(r['fam_evening'],r['fam_morning']),min(r['new_evening'],r['new_morning']),r['first'],r['last'],r['same'],r['moved']); E[2]=E[2] and max(t['first'],t['last'])<=.45; E.append(not bad and r['lo']>=.10 and r['hi']<=.60)
    print('lines: '+', '.join(f"E{i+1} {'over' if e else 'NOT over'}" for i,e in enumerate(E)))
    n=[sum(ok(min(mean(L['fam_evening']),mean(L['fam_morning'])),min(mean(L['new_evening']),mean(L['new_morning'])),mean(L['first']),mean(L['last']),mean(L['same']),mean(L['moved']))[:3]) == 3 for L in own.values()]
    print(f'births over E1, E2 and E3 all by themselves: {sum(n)} of {len(n)}')
