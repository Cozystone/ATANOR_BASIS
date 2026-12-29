"""The lines for the ring with the cut, fixed before any unseen birth is run (they are also in CORE-RINGC.md).  python read_ringc.py [practice]
   Where the two closed sheets (CORE-RING, CORE-HOWL) had a line for the same thing, the stricter one was taken ; the two exceptions are L3 and L7, see the sheet."""
import re,sys,os,numpy as np
P=len(sys.argv)>1; pre='w_' if P else 'st_'; md=np.median
def T(f):
    R={}
    for l in open(f):
        p=l.split()
        for a,b in zip(p[1::2],p[2::2]): R.setdefault(a,[]).append(0. if 'nan' in b else float(b))
    return {k:np.array(v) for k,v in R.items()}
def Y(f):
    R={}
    for l in open(f,encoding='utf-8',errors='replace'):
        if 'BROKE' in l: R['broke']=R.get('broke',0)+1; continue
        m=re.match(r'mode (\d) seed (\d+) day (\S+) \| familiar fancy (\S+) hand (\S+) \| new fancy (\S+) hand (\S+) \| never fancy (\S+) hand (\S+) \| level (\S+) (\S+)',l)
        if m: R.setdefault(float(m[3]),{})[int(m[2])]=[float(x) for x in m.groups()[3:]]
    return R
def W(f):
    R={}
    for l in open(f,encoding='utf-8',errors='replace'):
        m=re.match(r'wall seed (\d+) day (\S+) familiar (\S+) new (\S+)',l)
        if m: R.setdefault(float(m[2]),[]).append((float(m[3]),float(m[4])))
    return {d:np.array(v) for d,v in R.items()}
ok=[]
def L(tag,cond,say,count=True):
    if count: ok.append((tag,bool(cond)))
    print(('  passes ' if cond else '  MISSES ')+tag+' : '+say)
C3=('held','toyaway','earstop')
def idle(p,w): return int(((p['stroke_'+w]<.1)&(p['travel_'+w]>.5)).sum())
def first(p,a,b,wl,count):
    n=len(p['over'])
    c=[max(a[k].max(),p[q+'_walk'].max()) for k,q in(('held','held'),('teethout','strikeout'),('toyaway','toyaway'),('earstop','earstop'))]; z=[b['hiss%s_held'%q].max() for q in('3','6','10')]
    L('L1',max(c)<=.0005 and max(z)<=.02,'cut in a quiet room (hand, strike, toy, ear): how far the inside still goes, largest %s of free ; hand held in a hiss of .03/.06/.10: largest %.3f %.3f %.3f'%((' '.join('%.4f'%x for x in c),)+tuple(z)),count)
    L('L2',p['over'].max()<=0,'the inside never beyond what the law allows: largest excess %.3e in %d looks of %d births'%(p['over'].max(),int(p['looks'].sum()),n),count)
    L('L3',p['wiresout_strokes'].max()<=.15,'the inside is taken out: strength of the hand half a minute later, as a part of what it was (the fidget is left): median %.3f, largest %.3f'%(md(p['wiresout_strokes']),p['wiresout_strokes'].max()),count)
    h=[a['hold455'],a['hold27273'],a['deaf4545']]; L('L4',min(x.min() for x in h)>=.95,'let go, it goes on from the very place, lowest of all births: after a minute %.3f, after an hour %.3f, after ten minutes with the ear stopped %.3f'%tuple(x.min() for x in h),count)
    w=[p['back_%s_%s'%(q,t)].min() for t in('1min','10min') for q in C3]; L('L5',min(w)>=.5,'given back, loudness of its own sound a minute later, lowest: after one minute held/toy/ear %.3f %.3f %.3f ; after ten %.3f %.3f %.3f'%tuple(w),count)
    q=int((p['own_1h']>=.3).sum()); i=idle(p,'10min'),idle(p,'1h'); L('L6',p['own_10min'].min()>=.5 and q>=n*7/8 and sum(i)==0,'left alone: own sound after 10 min, lowest %.3f ; after an hour .3 or louder in %d of %d, median %.3f ; births whose hand has all but stopped while the inside goes on, after 10 min %d, after an hour %d'%((p['own_10min'].min(),q,n,md(p['own_1h']))+i),count)
    r=max(a['rests'].max(),a['restsnew'].max()); g=max(a['gap'].max(),b['startsafter'].max()); L('L7',r<=.05 and g<=15,'its own sound while others sing, largest %.3f ; looks until it plays after they stop, median %.0f, longest %d'%(r,md(b['startsafter']),g),count)
    L('L8',md(a['on10'])>=.90 and md(b['intime'])>=.90,'goes on with a tune by hand, first 10 s: by its own steps median %.3f (lowest %.3f) ; by the wall clock, from the third to the eighth second, %.3f (lowest %.3f)'%(md(a['on10']),a['on10'].min(),md(b['intime']),b['intime'].min()),count)
    k=int(((a['newbells']<=900)&(a['then']>=.95)).sum()); L('L9',k>=n*23/24-1e-9,'strange bells learnt within 15 min: %d of %d, median %.0f s, longest %.0f s'%(k,n,md(a['newbells']),a['newbells'].max()),count)
    L('L10',a['minuslead'].max()<=.20,'hand turned round: likeness to the tune, largest %.3f'%a['minuslead'].max(),count)
    L('L11',md(b['uneven5_play'])>=.75,'one answer in twenty comes a look late: goes on by hand, by its own steps, median %.3f, lowest %.3f'%(md(b['uneven5_play']),b['uneven5_play'].min()),count)
    L('L12',min(a['pass'].min(),b['lostbell_pass'].min())>=.90,'teeth passed in the crib, lowest %.3f ; with one bell lost, lowest %.3f'%(a['pass'].min(),b['lostbell_pass'].min()),count)
    print('   beside: by hand 10-30 s %.3f, 30-60 s %.3f ; by the wall clock with the silent second at the start counted in: 10 s %.3f, 30 s %.3f, 60 s %.3f ; the same with one answer in twenty late %.3f ; one answer in five, in two late, own steps %.2f %.2f ; what it still knows after ten minutes of such a room %.2f %.2f %.2f ; suddenly one, two looks later %.2f %.2f ; always one, two, three looks later: its pace is %.2f %.2f %.2f of the old ; hiss from birth .03/.06/.10 %.2f %.2f %.2f'%tuple([md(a['on30']),md(a['on60'])]+[md(wl[x]) for x in('clean_10s','clean_30s','clean_60s','uneven5_10s')]+[md(b[x]) for x in('uneven20_play','uneven50_play','uneven5_knows','uneven20_knows','uneven50_knows','sudden1_like','sudden2_like','later1_pass','later2_pass','later3_pass','hissborn3_play','hissborn6_play','hissborn10_play')]))
print('THE RING WITH THE CUT,',len(T(pre+'prove.txt')['over']),'births',('(practice)' if P else '(never seen before)')); first(T(pre+'prove.txt'),T(pre+'ring2.txt'),T(pre+'ill.txt'),T(pre+'wall.txt'),True)
R,O,X=Y(pre+'y1.txt'),Y(pre+'tape.txt'),Y(pre+'old.txt'); m=lambda R,d,i:float(md([v[i] for v in R[d].values()])); lv=[v[6+j] for d in R if d!='broke' for v in R[d].values() for j in(0,1)]; br=R.get('broke',0); n=len(R[100.])
def gap(A,B,d,i): k=sorted(set(A[d])&set(B[d])); g=np.array([A[d][s][i]-B[d][s][i] for s in k]); return g.mean(),g.std(ddof=1)/len(g)**.5,int((g>0).sum()),len(g)
both=[s for s in R[99.6] if s in X[99.6]]; mine=float(md([R[99.6][s][0] for s in both])); its=float(md([X[99.6][s][0] for s in both]))
c=br==0 and min(lv)>=.02 and max(lv)<=.80 and m(R,99.6,1)>=.60 and m(R,100.,1)>=.75 and m(R,99.6,3)>=.85 and m(R,100.,3)>=.85 and mine>=its-.05
L('L13',c,'a hundred days, %d births, broken %d, level %.2f..%.2f ; by hand: familiar %.3f evening %.3f morning, new %.3f %.3f ; in fancy, familiar, evening %.3f, the old loop as it is %.3f (same %d births)'%(n,br,min(lv),max(lv),m(R,99.6,1),m(R,100.,1),m(R,99.6,3),m(R,100.,3),mine,its,len(both)))
g=gap(R,O,99.6,0); h=gap(R,O,100.,0); L('L14',g[0]-2*g[1]>0 and h[0]-2*h[1]>0,'the wired inside keeps the familiar better than a tape with the same hand and catch: day 99.6 %+.3f (error %.3f, %d of %d), day 100 %+.3f (error %.3f, %d of %d)'%(g+h))
e=[s for s in R[100.] if R[99.6][s][1]>=.60 and R[100.][s][1]>=.75 and R[99.6][s][3]>=.85 and R[100.][s][3]>=.85]; print('   beside: births that pass all four tune numbers of L13 by themselves: %d of %d'%(len(e),n))
for d in(29.6,30.,99.6,100.):
    s='   beside: day %5g familiar in fancy/by hand: ring %.3f/%.3f, tape %.3f/%.3f'%(d,m(R,d,0),m(R,d,1),m(O,d,0),m(O,d,1))
    for name,k in(('hand tied in every quiet minute','tied'),('the old loop as it is','old'),('old loop that notices others first','first'),('the howl','howl')):
        try: Z=Y(pre+k+'.txt'); s+=', %s %.3f (ring minus it %+.3f, error %.3f)'%((name,m(Z,d,0))+gap(R,Z,d,0)[:2])
        except Exception: s+=', %s: no file'%name
    print(s+' ; new in fancy/by hand %.3f/%.3f, tape %.3f/%.3f'%(m(R,d,2),m(R,d,3),m(O,d,2),m(O,d,3)))
for name,k in(('the ring','y1'),('tape','tape'),('the howl','howl')):
    try: z=W(pre+k+'.txt'); e,b=md(z[99.6],0),md(z[100.],0); print('   beside: by the wall clock, the silent second at the start counted in, %s: day 99.6 familiar %.3f new %.3f, day 100 familiar %.3f new %.3f (%d births)'%(name,e[0],e[1],b[0],b[1],len(z[100.])))
    except Exception: print('   beside: by the wall clock, %s: no lines'%name)
C=[l.split() for l in open(pre+'cuts.txt')]; g=lambda name:np.array([float(p[p.index(name)+1])/float(p[p.index('free')+1]) for p in C])
if C: print('   beside: the very beings that have lived a hundred days, cut on the spot: how far the inside goes in the next minute, of free, largest: '+', '.join('%s %.4f'%(k,g(k).max()) for k in('held','toyaway','earstop','strikeout'))+' ; %d births'%len(C))
def room(f):
    A=[]
    for l in open(f):
        p=l.split(); d={}; i=1
        while i<len(p):
            if p[i] in('third','fourth'): i+=5; continue
            d[p[i]]=p[i+1]; i+=2
        A.append(d)
    pl=np.array([float(d['plays']) for d in A]); kn=[float(d['know'+b]) for d in A for b in 'ABCD' if int(d[b])>=5]; return pl,(md(kn) if kn else float('nan'))
try:
    p,kn=room(pre+'room.txt'); ph,_=room(pre+'room_held.txt'); po,_=room(pre+'room_off.txt'); pt,kt=room(pre+'room_tape.txt')
    print('   beside: two hours in the room of musical boxes, nobody ever sings: boxes set going, median %.0f (twenty or more in %d of %d births) ; hand held, most in any birth %.0f ; learning cut %.0f ; tape %.0f ; knows a box it has played %.2f, tape %.2f'%(md(p),(p>=20).sum(),len(p),ph.max(),md(po),md(pt),kn,kt))
except OSError: print('   beside: room of musical boxes: no file')
z=T(pre+'rest.txt'); print('   beside: songs with silences in them (1.3 s on, .7 s off, three minutes): its own sound in the silences, as a part of the song, %.2f ; then by hand, likeness to the song with its silences %.2f (the old loop in fancy %.2f)'%(md(z['barge']),md(z['hand']),md(z['old'])))
z,y=T(pre+'bang.txt'),T(pre+'loud.txt'); print('   beside: one look of a noise 3, 10 times as loud as the song while it plays alone: what it knows of the song right after %.2f %.2f (no noise %.2f) ; a new song sung to it at .5, .3, .2 of the usual loudness: knows it %.2f %.2f %.2f ; bells suddenly half as loud: its pace in the next 10 s %.2f ; bells that ring on (.9 a look), hand held: the inside goes on for %.0f looks (most %.0f)'%(md(z['bang3_knows']),md(z['bang10_knows']),md(z['bang0_knows']),md(y['voice0.5_knows']),md(y['voice0.3_knows']),md(y['voice0.2_knows']),md(y['dim0.5_time']),md(y['ring0.9_held']),y['ring0.9_held'].max()))
print('ALL PASSED' if all(x for _,x in ok) else 'NOT ALL PASSED: '+' '.join(t for t,x in ok if not x))
print('\nTHE MINDLESS RIVAL (a tape inside, the same hand and catch), same births'); first(T(pre+'prove_tape.txt'),T(pre+'ring2_tape.txt'),T(pre+'ill_tape.txt'),T(pre+'wall_tape.txt'),False)
