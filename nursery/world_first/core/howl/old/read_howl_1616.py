"""The lines for the howl, fixed before any unseen birth is run (they are also in CORE-HOWL.md).  python read_howl.py [practice]"""
import re,sys,numpy as np
P=len(sys.argv)>1
F=dict(prove='hp_wires.txt',prove_tape='hp_tape.txt',ring2='h_wires.txt',ring2_tape='h_tape.txt',illness='h_ill.txt',illness_tape='h_ill_tape.txt',y1='hy100_wires.txt',tape='hy100_tape.txt',tied='hy100_tied.txt',first='../gear/ry100c.txt',cuts='hy100_cuts.txt',room='h_room6.txt',room_held='h_room6_held.txt',room_off='h_room6_nolearn.txt',room_tape='h_room6_tape.txt') if P else {k:'st_%s.txt'%k for k in('prove','prove_tape','ring2','ring2_tape','illness','illness_tape','y1','tape','tied','first','cuts','room','room_held','room_off','room_tape')}
def T(f):
    R={}
    for l in open(f):
        p=l.split()
        for a,b in zip(p[1::2],p[2::2]): R.setdefault(a,[]).append(float(b))
    return {k:np.array(v) for k,v in R.items()}
def Y(f):
    R={}
    for l in open(f,encoding='utf-8',errors='replace'):
        if 'BROKE' in l: R['broke']=R.get('broke',0)+1; continue
        m=re.match(r'mode (\d) seed (\d+) day (\S+) \| familiar fancy (\S+) hand (\S+) \| new fancy (\S+) hand (\S+) \| never fancy (\S+) hand (\S+) \| level (\S+) (\S+)',l)
        if m: R.setdefault(float(m[3]),{})[int(m[2])]=[float(x) for x in m.groups()[3:]]
    return R
md=np.median; ok=[]
def L(tag,cond,say,count=True):
    if count: ok.append((tag,bool(cond)))
    print(('  passes ' if cond else '  MISSES ')+tag+' : '+say)
def first(p,a,b,count):
    n=len(p['over'])
    L('H1',p['over'].max()<=0,'the inside never beyond what the drawing allows: largest excess %.3e in %d looks of %d births'%(p['over'].max(),int(p['looks'].sum()),n),count)
    c=[p[k].max() for k in('held_size','strikeout_size','toyaway_size','earstop_size','tenfold_held_size','thrown_held_size')]; L('H2',max(c)<=.05,'30 s after a cut in a quiet room, size of the inside as a part of what it was, largest: hand held %.3f, strike out %.3f, toy away %.3f, ear stopped %.3f ; hand held with wires ten times too strong %.3f, thrown about %.3f'%tuple(c),count)
    L('H3',p['again_1min'].min()>=.5,'let go after a minute: loudness of its own sound a minute later, lowest %.3f, median %.3f'%(p['again_1min'].min(),md(p['again_1min'])),count)
    z=np.array([p['size_'+t]/p['own_'+t] for t in('10s','1min','10min','1h')]); q=int((p['own_1h']>=.3).sum()); L('H4',z.max()<=9.2 and p['own_10min'].min()>=.5 and q>=n-3,'left alone: size of the inside over the loudness of its own hand %.2f..%.2f (at 10 s, 1 min, 10 min, 1 h) ; own sound after 10 min, lowest %.3f ; after an hour .3 or louder in %d of %d, median %.3f'%(z.min(),z.max(),p['own_10min'].min(),q,n,md(p['own_1h'])),count)
    r=max(a['rests'].max(),a['restsnew'].max()); L('H5',r<=.15 and b['startsafter'].max()<=2,'its own sound while others sing, largest %.3f ; looks until it plays after they stop, longest %d'%(r,b['startsafter'].max()),count)
    L('H6',md(a['on10'])>=.90,'goes on with a tune by hand, first 10 s: median %.3f, lowest %.3f'%(md(a['on10']),a['on10'].min()),count)
    k=int((a['newbells']<=900).sum()); L('H7',k>=n-1,'strange bells learnt within 15 min: %d of %d, median %.0f s, longest %.0f s'%(k,n,md(a['newbells']),a['newbells'].max()),count)
    L('H8',a['minuslead'].max()<=.20,'hand turned round: likeness to the tune, largest %.3f'%a['minuslead'].max(),count)
    print('   beside: by hand, 10-30 s %.3f, 30-60 s %.3f ; its place a minute after a hold %.3f ; uneven answers 5/20/50 %% %.2f %.2f %.2f ; suddenly one, two looks later %.2f %.2f ; hiss from birth .03/.06/.10 %.2f %.2f %.2f ; hand held in a hiss of .03/.06/.10 the inside runs at %.2f %.2f %.2f of free'%tuple(md(x) for x in(a['on30'],a['on60'],a['hold455'],b['uneven5_play'],b['uneven20_play'],b['uneven50_play'],b['sudden1_like'],b['sudden2_like'],b['hissborn3_play'],b['hissborn6_play'],b['hissborn10_play'],b['hiss3_held'],b['hiss6_held'],b['hiss10_held'])))
print('THE HOWL,',len(T(F['prove'])['over']),'births',('(practice)' if P else '(never seen before)')); first(T(F['prove']),T(F['ring2']),T(F['illness']),True)
R,O=Y(F['y1']),Y(F['tape']); m=lambda R,d,i:float(md([v[i] for v in R[d].values()])); lv=[v[6+j] for d in R if d!='broke' for v in R[d].values() for j in(0,1)]; br=R.get('broke',0); n=len(R[100.])
c=br==0 and max(lv)<=.80 and m(R,99.6,1)>=.60 and m(R,100.,1)>=.72 and m(R,99.6,3)>=.85 and m(R,100.,3)>=.85
L('H9',c,'a hundred days, %d births, broken %d, level %.2f..%.2f ; by hand: familiar %.3f evening %.3f morning, new %.3f %.3f'%(n,br,min(lv),max(lv),m(R,99.6,1),m(R,100.,1),m(R,99.6,3),m(R,100.,3)))
def gap(A,B,d,i): k=sorted(set(A[d])&set(B[d])); g=np.array([A[d][s][i]-B[d][s][i] for s in k]); return g.mean(),g.std(ddof=1)/len(g)**.5,int((g>0).sum()),len(g)
g=gap(R,O,99.6,0); h=gap(R,O,100.,0); L('H10',g[0]-2*g[1]>0 and h[0]-2*h[1]>0,'the wired inside keeps the familiar better than the tape with the same hand: day 99.6 %+.3f (error %.3f, %d of %d), day 100 %+.3f (error %.3f, %d of %d)'%(g+h))
for d in(29.6,30.,99.6,100.):
    s='   beside: day %5g familiar in fancy/by hand: howl %.3f/%.3f, tape %.3f/%.3f'%(d,m(R,d,0),m(R,d,1),m(O,d,0),m(O,d,1))
    for name,k in(('hand tied in every quiet minute','tied'),('old loop that notices others first','first')):
        try: X=Y(F[k]); s+=', %s %.3f/%.3f (howl minus it %+.3f, error %.3f)'%((name,m(X,d,0),m(X,d,1))+gap(R,X,d,0)[:2])
        except Exception as e: s+=', %s: no file'%name
    print(s+' ; new in fancy/by hand %.3f/%.3f, tape %.3f/%.3f'%(m(R,d,2),m(R,d,3),m(O,d,2),m(O,d,3)))
e=[s for s in R[100.] if s in R[99.6] and R[99.6][s][1]>=.60 and R[100.][s][1]>=.72 and R[99.6][s][3]>=.85 and R[100.][s][3]>=.85]
print('   beside: births that pass all four tune numbers of H9 by themselves: %d of %d'%(len(e),n))
C=[l.split() for l in open(F['cuts'])]; g=lambda name:np.array([float(p[p.index(name)+1])/float(p[p.index('free')+1]) for p in C])
print('   beside: the very beings that have lived a hundred days, cut on the spot: how far the inside travels in the minute after, as a part of what it travels when left alone, median (largest): hand held %.3f (%.3f), strike out %.3f (%.3f), toy away %.3f (%.3f), ear stopped %.3f (%.3f) ; %d births'%(tuple(x for k in('held','strikeout','toyaway','earstop') for x in(md(g(k)),g(k).max()))+(len(C),)))
def room(f):
    A=[]
    for l in open(f):
        p=l.split(); d={}; i=1
        while i<len(p):
            if p[i] in('third','fourth'): i+=5; continue
            d[p[i]]=p[i+1]; i+=2
        A.append(d)
    pl=np.array([float(d['plays']) for d in A]); kn=[float(d['know'+b]) for d in A for b in 'ABCD' if int(d[b])>=5]; return pl,(md(kn) if kn else float('nan'))
p,kn=room(F['room']); ph,_=room(F['room_held']); po,_=room(F['room_off']); pt,kt=room(F['room_tape'])
print('   beside: two hours in the room of musical boxes, nobody ever sings: boxes set going, median %.0f (twenty or more in %d of %d births) ; hand held, most in any birth %.0f ; learning cut %.0f ; tape %.0f ; knows a box it has played %.2f, tape %.2f'%(md(p),(p>=20).sum(),len(p),ph.max(),md(po),md(pt),kn,kt))
print('ALL PASSED' if all(x for _,x in ok) else 'NOT ALL PASSED: '+' '.join(t for t,x in ok if not x))
print('\nTHE MINDLESS RIVAL (a tape inside, the same hand), same births'); first(T(F['prove_tape']),T(F['ring2_tape']),T(F['illness_tape']),False)
