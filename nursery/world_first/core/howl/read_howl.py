"""The lines for the howl, fixed before any unseen birth is run (they are also in CORE-HOWL.md).  python read_howl.py [practice]"""
import re,sys,os,numpy as np
P=len(sys.argv)>1; pre='w_' if P else 'st_'
F={k:pre+k+'.txt' for k in('prove','prove_tape','ring2','ring2_tape','ill','ill_tape','y1','tape','tied','first','cuts','room','room_held','room_off','room_tape','rest')}
if P: F['first']='../gear/ry100c.txt'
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
C3=('held','toyaway','earstop'); N3='hand held %.3f, toy away %.3f, ear stopped %.3f'
def idle(p,w): return int(((p['stroke_'+w]<.1)&(p['travel_'+w]>.5)).sum())
def first(p,a,b,count):
    n=len(p['over'])
    L('H1',p['over'].max()<=0,'the inside never beyond what the law allows: largest excess %.3e in %d looks of %d births'%(p['over'].max(),int(p['looks'].sum()),n),count)
    L('H2',max(p[c+'_walk'].max() for c in C3)<=.001,'something is cut in a quiet room: how far the inside still goes in the next 10 s, as a part of what it goes when free, largest: '+N3%tuple(p[c+'_walk'].max() for c in C3),count)
    L('H3',p['wiresout_strokes'].max()<=.05,'the inside is taken out: strength of the hand half a minute later, as a part of what it was: median %.3f, largest %.3f'%(md(p['wiresout_strokes']),p['wiresout_strokes'].max()),count)
    h=[a[k] for k in('hold455','hold27273')]; d=a['deaf4545']; L('H4',min(md(x) for x in h)>=.95 and min(x.min() for x in h)>=.80 and md(d)>=.90,'let go, it goes on from the very place (likeness): after a minute %.3f (lowest %.3f), after an hour %.3f (lowest %.3f) ; after ten minutes with the ear stopped %.3f (lowest %.3f)'%(md(h[0]),h[0].min(),md(h[1]),h[1].min(),md(d),d.min()),count)
    w=[p['back_%s_%s'%(c,t)].min() for t in('1min','10min') for c in C3]; L('H5',min(w)>=.5,'given back, loudness of its own sound a minute later, lowest of all births: after one minute '+N3%tuple(w[:3])+' ; after ten '+N3%tuple(w[3:]),count)
    q=int((p['own_1h']>=.3).sum()); i=idle(p,'10min'),idle(p,'1h'); L('H6',p['own_10min'].min()>=.5 and q>=n-3 and sum(i)==0,'left alone: own sound after 10 min, lowest %.3f ; after an hour .3 or louder in %d of %d, median %.3f ; births whose hand has all but stopped while the inside goes on, after 10 min %d, after an hour %d'%((p['own_10min'].min(),q,n,md(p['own_1h']))+i),count)
    r=max(a['rests'].max(),a['restsnew'].max()); L('H7',r<=.15 and b['startsafter'].max()<=2,'its own sound while others sing, largest %.3f ; looks until it plays after they stop, longest %d'%(r,b['startsafter'].max()),count)
    L('H8',md(a['on10'])>=.90,'goes on with a tune by hand, first 10 s: median %.3f, lowest %.3f'%(md(a['on10']),a['on10'].min()),count)
    k=int((a['newbells']<=900).sum()); L('H9',k>=n-1,'strange bells learnt within 15 min: %d of %d, median %.0f s, longest %.0f s'%(k,n,md(a['newbells']),a['newbells'].max()),count)
    L('H10',a['minuslead'].max()<=.20,'hand turned round: likeness to the tune, largest %.3f'%a['minuslead'].max(),count)
    L('H11',md(b['uneven5_play'])>=.75,'one answer in twenty comes a look late: goes on by hand, median %.3f, lowest %.3f'%(md(b['uneven5_play']),b['uneven5_play'].min()),count)
    print('   beside: by hand 10-30 s %.3f, 30-60 s %.3f ; by the wall clock, one look being lost at the start, %.3f ; one answer in five, in two late %.2f %.2f, and what it still knows after ten minutes of such a room (one in twenty, five, two) %.2f %.2f %.2f ; suddenly one, two looks later %.2f %.2f ; hiss from birth .03/.06/.10 %.2f %.2f %.2f ; hand held in a hiss of .03/.06/.10 the inside goes at %.2f %.2f %.2f of free ; somebody else\'s song breaks off for 1, 3, 5 looks: how far off its foretelling is afterwards %.2f %.2f %.2f'%tuple(md(x) for x in(a['on30'],a['on60'],b['intime'],b['uneven20_play'],b['uneven50_play'],b['uneven5_knows'],b['uneven20_knows'],b['uneven50_knows'],b['sudden1_like'],b['sudden2_like'],b['hissborn3_play'],b['hissborn6_play'],b['hissborn10_play'],b['hiss3_held'],b['hiss6_held'],b['hiss10_held'],b['gap1'],b['gap3'],b['gap5'])))
print('THE HOWL,',len(T(F['prove'])['over']),'births',('(practice)' if P else '(never seen before)')); first(T(F['prove']),T(F['ring2']),T(F['ill']),True)
if P:
    for n,f in(('the ring','w_prove_ring.txt'),('the howl of 15:55','w_prove_1555.txt')):
        if os.path.exists(f): z=T(f); print('   beside: %s, births whose hand has all but stopped while the inside goes on: after 10 min %d, after an hour %d of %d ; how far the inside goes after a cut %.3f %.3f %.3f'%((n,idle(z,'10min'),idle(z,'1h'),len(z['over']))+tuple(md(z[c+'_walk']) for c in C3)))
R,O=Y(F['y1']),Y(F['tape']); m=lambda R,d,i:float(md([v[i] for v in R[d].values()])); lv=[v[6+j] for d in R if d!='broke' for v in R[d].values() for j in(0,1)]; br=R.get('broke',0); n=len(R[100.])
c=br==0 and max(lv)<=.80 and m(R,99.6,1)>=.60 and m(R,100.,1)>=.72 and m(R,99.6,3)>=.85 and m(R,100.,3)>=.85
L('H12',c,'a hundred days, %d births, broken %d, level %.2f..%.2f ; by hand: familiar %.3f evening %.3f morning, new %.3f %.3f'%(n,br,min(lv),max(lv),m(R,99.6,1),m(R,100.,1),m(R,99.6,3),m(R,100.,3)))
def gap(A,B,d,i): k=sorted(set(A[d])&set(B[d])); g=np.array([A[d][s][i]-B[d][s][i] for s in k]); return g.mean(),g.std(ddof=1)/len(g)**.5,int((g>0).sum()),len(g)
g=gap(R,O,99.6,0); h=gap(R,O,100.,0); L('H13',g[0]-2*g[1]>0 and h[0]-2*h[1]>0,'the wired inside keeps the familiar better than the tape with the same hand: day 99.6 %+.3f (error %.3f, %d of %d), day 100 %+.3f (error %.3f, %d of %d)'%(g+h))
e=[s for s in R[100.] if s in R[99.6] and R[99.6][s][1]>=.60 and R[100.][s][1]>=.72 and R[99.6][s][3]>=.85 and R[100.][s][3]>=.85]; print('   beside: births that pass all four tune numbers of H12 by themselves: %d of %d'%(len(e),n))
for d in(29.6,30.,99.6,100.):
    s='   beside: day %5g familiar in fancy/by hand: howl %.3f/%.3f, tape %.3f/%.3f'%(d,m(R,d,0),m(R,d,1),m(O,d,0),m(O,d,1))
    for name,k in(('hand tied in every quiet minute','tied'),('old loop that notices others first','first')):
        try: X=Y(F[k]); s+=', %s %.3f (howl minus it %+.3f, error %.3f)'%((name,m(X,d,0))+gap(R,X,d,0)[:2])
        except Exception as e: s+=', %s: no file'%name
    print(s+' ; new in fancy/by hand %.3f/%.3f, tape %.3f/%.3f'%(m(R,d,2),m(R,d,3),m(O,d,2),m(O,d,3)))
C=[l.split() for l in open(F['cuts'])]; g=lambda name:np.array([float(p[p.index(name)+1])/float(p[p.index('free')+1]) for p in C])
print('   beside: the very beings that have lived a hundred days, cut on the spot: how far the inside goes in the next minute, as a part of what it goes when free, median (largest): '+', '.join('%s %.4f (%.4f)'%(k,md(g(k)),g(k).max()) for k in('held','toyaway','earstop','strikeout'))+' ; %d births'%len(C))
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
z=T(F['rest']); print('   beside: songs with silences in them (1.3 s on, .7 s off, three minutes): its own sound in the silences, as a part of the song, %.2f ; then by hand, likeness to the song with its silences %.2f (the old loop in fancy %.2f)'%(md(z['barge']),md(z['hand']),md(z['old'])))
print('ALL PASSED' if all(x for _,x in ok) else 'NOT ALL PASSED: '+' '.join(t for t,x in ok if not x))
print('\nTHE MINDLESS RIVAL (a tape inside, the same hand), same births'); first(T(F['prove_tape']),T(F['ring2_tape']),T(F['ill_tape']),False)
# ---- added 2026-12-29 17:0x Korea, before any unseen birth was run, because watcher ga asked for it: the same births by the wall clock, and by the lines of the two closed sheets that were loosened or left out.  Nothing here is counted.
def W(f):
    R={}
    for l in open(f,encoding='utf-8',errors='replace'):
        m=re.match(r'wall seed (\d+) day (\S+) familiar (\S+) new (\S+)',l)
        if m: R.setdefault(float(m[2]),[]).append((float(m[3]),float(m[4])))
    return {d:np.array(v) for d,v in R.items()}
say=lambda c:'would pass' if c else 'WOULD MISS'
print('\nBY THE WALL CLOCK (every look counts, also the one lost when the singer stops), with the same thresholds ; not counted')
if os.path.exists(pre+'wall.txt'):
    z=T(pre+'wall.txt'); print('  %s H8 : first 10 s %.3f (lowest %.3f), 10-30 s %.3f, 30-60 s %.3f'%(say(md(z['clean_10s'])>=.90),md(z['clean_10s']),z['clean_10s'].min(),md(z['clean_30s']),md(z['clean_60s']))); print('  %s H11: one answer in twenty a look late, first 10 s %.3f'%(say(md(z['uneven5_10s'])>=.75),md(z['uneven5_10s'])))
for name,k in(('the howl','y1'),('tape','tape'),('hand tied in every quiet minute','tied'),('old loop that notices others first, by its first hand','first')):
    try:
        z=W(F[k]); e,b=np.median(z[99.6],0),np.median(z[100.],0); print('  %s : %s day 99.6 familiar %.3f new %.3f, day 100 familiar %.3f new %.3f (%d births)'%(say(e[0]>=.60 and b[0]>=.72 and min(e[1],b[1])>=.85) if k=='y1' else '      beside','H12, '+name if k=='y1' else name,e[0],e[1],b[0],b[1],len(z[100.])))
    except Exception: print('   %s: no wall-clock lines in the file'%name)
print('BY THE LINES OF THE TWO CLOSED SHEETS that were loosened or left out ; not counted')
p,a,b=T(F['prove']),T(F['ring2']),T(F['ill'])
print('  %s R1, second half: hand held in a hiss of .1, the inside goes at .02 of free or less in every birth: largest %.3f, median %.3f'%(say(b['hiss10_held'].max()<=.02),b['hiss10_held'].max(),md(b['hiss10_held'])))
print('  %s R1 / first howl H2, the strike cut out (the trembling left): largest %.3f'%(say(p['strikeout_walk'].max()<=.001),p['strikeout_walk'].max()))
print('  %s R2, its place in every birth .95 or more: after an hour held, lowest %.3f ; after ten minutes deaf, lowest %.3f'%(say(min(a['hold27273'].min(),a['deaf4545'].min())>=.95),a['hold27273'].min(),a['deaf4545'].min()))
print('  %s R3, goes on in .90 or more of the looks in the crib and with one bell lost: lowest %.3f and %.3f ; with a bell lost it still knows the tune %.3f'%(say(min(a['pass'].min(),b['lostbell_pass'].min())>=.90),a['pass'].min(),b['lostbell_pass'].min(),md(b['lostbell_knows'])))
print('  %s R5, rests at .05 or less: largest %.3f'%(say(max(a['rests'].max(),a['restsnew'].max())<=.05),max(a['rests'].max(),a['restsnew'].max())))
print('  %s first howl H2, wires tenfold or thrown about, then the hand held: size half a minute later at most %.3f and %.3f of what it was (it stands still, it does not die down ; the old line asked for .05)'%(say(True) if max(p['tenfold_held_size'].max(),p['thrown_held_size'].max())<=.05 else say(False),p['tenfold_held_size'].max(),p['thrown_held_size'].max()))
c=[m(R,99.6,1)>=.60,m(R,100.,1)>=.75,m(R,99.6,3)>=.85,m(R,100.,3)>=.85,min(lv)>=.02]; t=''
if os.path.exists(pre+'old.txt'): X=Y(pre+'old.txt'); c.append(m(R,99.6,0)>=m(X,99.6,0)-.05); t=' ; in fancy evening %.3f, the old loop as it is %.3f (howl minus it %+.3f, error %.3f)'%((m(R,99.6,0),m(X,99.6,0))+gap(R,X,99.6,0)[:2])
print('  %s R8, morning .75, level never under .02, not more than .05 under the old loop: by hand familiar %.3f evening %.3f morning, level lowest %.3f%s'%(say(all(c)),m(R,99.6,1),m(R,100.,1),min(lv),t))
