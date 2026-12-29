"""The lines for the ring, fixed before any unseen birth is run.  python read_ring.py [practice]"""
import re,sys,numpy as np
P=len(sys.argv)>1; F=dict(ring2='i_wires.txt',ring2_tape='i_tape.txt',illness='ii_wires.txt',illness_tape='ii_tape.txt',y1='ryH100.txt',y0='ry100.txt',y3='ry100c.txt') if P else dict(ring2='st_ring2.txt',ring2_tape='st_ring2_tape.txt',illness='st_illness.txt',illness_tape='st_illness_tape.txt',y1='st_year1.txt',y0='st_year0.txt',y3='st_year3.txt')
def T(f):
    R={}
    for l in open(f):
        p=l.split()
        for a,b in zip(p[1::2],p[2::2]): R.setdefault(a,[]).append(float(b))
    return {k:np.array(v) for k,v in R.items()}
def Y(f,mode):
    R={}
    for l in open(f,encoding='utf-8',errors='replace'):
        if 'BROKE' in l: R['broke']=R.get('broke',0)+1; continue
        m=re.match(r'mode (\d) seed (\d+) day (\S+) \| familiar fancy (\S+) hand (\S+) \| new fancy (\S+) hand (\S+) \| never fancy (\S+) hand (\S+) \| level (\S+) (\S+)',l)
        if m and int(m[1])==mode: R.setdefault(float(m[3]),{})[int(m[2])]=[float(x) for x in m.groups()[3:]]
    return R
def lines(a,b,name):
    n=len(a['held']); ok=[]
    def L(tag,cond,say): ok.append(bool(cond)); print(('  passes ' if cond else '  MISSES ')+tag+' : '+say)
    print(name,n,'births')
    c=[a[k].max() for k in('held','teethout','toyaway','earstop')]; L('R1',max(c)==0 and b['hiss10_held'].max()<=.02,'four cuts in a quiet room, largest travel %s ; hand held in a hiss, largest %.3f'%(' '.join('%.4f'%x for x in c),b['hiss10_held'].max()))
    L('R2',min(a['hold27273'].min(),a['deaf4545'].min())>=.95,'its place after an hour held, lowest %.3f ; after ten minutes deaf, lowest %.3f'%(a['hold27273'].min(),a['deaf4545'].min()))
    L('R3',a['pass'].min()>=.90 and b['lostbell_pass'].min()>=.90,'teeth passed in the crib, lowest %.3f ; with one bell lost, lowest %.3f'%(a['pass'].min(),b['lostbell_pass'].min()))
    z=[np.abs(b['later%d_pass'%d]-1/(d+1)).max() for d in(1,2,3)]; L('R4',max(z)<=.02,'answers one, two, three looks later: furthest from 1/2, 1/3, 1/4 : %s'%' '.join('%.3f'%x for x in z))
    L('R5',max(a['rests'].max(),a['restsnew'].max())<=.05 and a['gap'].max()<=15,'its own sound while others sing, largest %.3f ; looks until it takes its turn, longest %d'%(max(a['rests'].max(),a['restsnew'].max()),a['gap'].max()))
    k=int(((a['newbells']<=900)&(a['then']>=.95)).sum()); L('R6',k>=n-1,'new bells cut anew within 15 minutes: %d of %d, median %.0f s, longest %.0f s'%(k,n,np.median(a['newbells']),a['newbells'].max()))
    L('R7',a['minuslead'].max()<=.20,'hand turned round: likeness to the tune, largest %.3f'%a['minuslead'].max())
    print('   beside: own playing 10 s %.3f, next 20 s %.3f, next 30 s %.3f ; a rest in a known song %.4f (largest %.3f) ; sudden lateness %.3f %.3f ; half the answers late %.3f ; hum of a third of its loudness, own turn %.3f'%tuple([np.median(a[k]) for k in('on10','on30','on60')]+[np.median(b['gap3']),b['gap3'].max(),np.median(b['sudden1_like']),np.median(b['sudden2_like']),np.median(b['uneven50_play']),np.median(b['hum35_own'])])); return ok
ok=lines(T(F['ring2']),T(F['illness']),'RING'); 
R,O,S=Y(F['y1'],1),Y(F['y0'],0),Y(F['y3'],3); md=lambda R,d,i:float(np.median([v[i] for v in R[d].values()]))
lo=min(v[6] for d in R if d!='broke' for v in R[d].values()); hi=max(v[7] for d in R if d!='broke' for v in R[d].values()); br=R.get('broke',0)
c=br==0 and lo>=.02 and hi<=.80 and md(R,99.6,1)>=.60 and md(R,100.,1)>=.75 and md(R,99.6,3)>=.85 and md(R,100.,3)>=.85 and md(R,99.6,0)>=md(O,99.6,0)-.05; ok.append(c)
print(('  passes ' if c else '  MISSES ')+'R8 : a hundred days, %d births, broken %d, level %.2f..%.2f ; by hand familiar %.3f evening %.3f morning, new %.3f %.3f ; in fancy familiar %.3f evening, old loop %.3f'%(len(R[100.]),br,lo,hi,md(R,99.6,1),md(R,100.,1),md(R,99.6,3),md(R,100.,3),md(R,99.6,0),md(O,99.6,0)))
for d in(29.6,30.,99.6,100.): print('   beside: day %5g familiar in fancy: ring %.3f old loop %.3f old loop that notices first %.3f ; ring by hand %.3f ; new: ring %.3f by hand %.3f old %.3f ; births in which the ring keeps the familiar better than the old loop %d of %d'%(d,md(R,d,0),md(O,d,0),md(S,d,0),md(R,d,1),md(R,d,2),md(R,d,3),md(O,d,2),sum(R[d][s][0]>O[d][s][0] for s in R[d]),len(R[d])))
print('ALL PASSED' if all(ok) else 'NOT ALL PASSED: '+' '.join('R%d'%(i+1) for i,x in enumerate(ok) if not x)); print(); lines(T(F['ring2_tape']),T(F['illness_tape']),'THE MINDLESS RIVAL (a tape with the same catch), same births')
