"""What the sheet promised to show beside: every weakness of the ring with the cut next to the howl, on the same births.  No pass line here.  python beside_howl.py [practice]"""
import sys,os,numpy as np
P=len(sys.argv)>1; pre='w_' if P else 'st_'; md=np.median
def T(f):
    R={}
    if not os.path.exists(f): return R
    for l in open(f):
        p=l.split()
        for a,b in zip(p[1::2],p[2::2]):
            try: R.setdefault(a,[]).append(float(b))
            except ValueError: pass
    return {k:np.array(v) for k,v in R.items()}
def row(say,A,B,key,f='%.2f',e=md):
    a='%s (worst birth %s)'%(f%md(A[key]),f%A[key].min()) if key in A else 'no file'; b=f%md(B[key]) if key in B else 'no file'; print('  %-74s ring with the cut %s ; howl %s'%(say,a,b))
i,hi,b,hb,r,hr,q,hq,kn,hk=[T(pre+n+'.txt') for n in('ill','howl_ill','bang','howl_bang','rest','howl_rest','ring2','howl_ring2','knocks','howl_knocks')]
row('hand held in a hiss of .06: share of the free pace',i,hi,'hiss6_held'); row('hand held in a hiss of .10',i,hi,'hiss10_held'); row('one answer suddenly a look late: goes on by hand',i,hi,'sudden1_like')
for n in(1,2,3): row('answers always %d looks late: pace, of the old'%n,i,hi,'later%d_pass'%n)
row('songs with silences: its own sound in the silences',r,hr,'barge'); row('songs with silences: goes on by hand',r,hr,'hand')
for n in(3,10): row('one noise %d times as loud, in its own turn: knows the song after it'%n,b,hb,'bang%d_knows'%n)
row('the same in the middle of a new song, minutes old: knows that song',kn,hk,'mid10x1_new'); row('... and the song before',kn,hk,'mid10x1_old'); row('no noise: knows that song',kn,hk,'mid0x0_new')
row('one minute of ticks as loud as a song, minutes old, hand held: moves',kn,hk,'tick1x4_moved'); row('... moves with no sound at all',kn,hk,'tick1x4_silent'); row('... knows its song after it',kn,hk,'tick1x4_knows')
for n in('on10','on30','on60'): row('goes on by hand, by its own steps, %s'%n,q,hq,n)
row('hiss .10 from birth: goes on by hand',i,hi,'hissborn10_play'); row('answers always 8 looks late, ten minutes alone: still knows its song',kn,hk,'late8_knows')
t=T(pre+'ticks.txt')
if t:
    print('\nTICKS, a being three days old (%d births): what it knows of its five familiar tunes, in fancy (by hand), median'%len(t['none_free_after_fancy']))
    for c in('none_free','tick1_free','tick1_held','tick3_free','tick3_held','tick10_free','tick10_held'):
        print('  %-12s right after %s ; alone in the quiet for 10, 30, 60 min %s %s %s ; an hour of its usual life %s ; lowest right after %.2f, after that hour %.2f ; moved %.3f, in silence %.3f'%((c,)+tuple('%.2f (%.2f)'%(md(t[c+'_'+k+'_fancy']),md(t[c+'_'+k+'_hand'])) for k in('after','q10','q30','q60','l60'))+(t[c+'_after_fancy'].min(),t[c+'_l60_fancy'].min(),md(t[c+'_moved']),md(t[c+'_silent']))))
