/* habit HOURS SEED LEARN [CUT] : the howl alone in a room of musical boxes, nobody ever sings.  The being is not changed by one letter.
   A box hangs on each of the four bells.  Struck harder than THR it plays its own tune for PLAY looks, always from the beginning ; then whatever it strikes hard first sets the next one going.  Nothing is forced to rest.
   Question: does what it has learnt decide what its hand does next?  For every box the tune itself says which bell would be struck hard first if the hand simply went on with that tune when the box stops : next[i].  That is reckoned from the world alone.
   At half time every box gets a new tune, so next[] changes.
     LEARN 1 always ; 0 never (after the crib) ; 2 up to half time only
   printed: follow = part of the turns in which the box really set going is next[i], in the last third of each half ; old = the same against the map of the first half ; luck = against the map of another birth */
#ifndef RING
#define RING "../howl/howl.h"
#endif
#include RING
#define K 4
#ifndef PLAY
#define PLAY 152
#endif
#ifndef PAUSE
#define PAUSE 0                                   /* after a box has stopped none can be set going for so many looks */
#endif
static Law k; static Hand w; static World W0; static Being b; static double h[M],o[M],f[M],a[L];
#ifdef RANDF_
#define CHANCE RANDF
#else
static int CHANCE=0;
#endif
static int limb[K]; static double weight[K],chord[K][M];
/* which box follows from tune q alone : the first bell whose stroke, if the hand sang on from look `at`, goes beyond thr */
static int follows(const Tune*q,int at,double thr){ for(int t=0;t<400;t++){ double u[M]; sing(q,at+t,u); int best=-1; double top=thr; for(int i=0;i<K;i++){ double z=0; for(int m=0;m<M;m++) z+=chord[i][m]*u[m]; z=fabs(z)/weight[i]; if(z>top){ top=z; best=i; } } if(best>=0) return best; } return -1; }
/* a cue of 20 looks, then 23 looks of its own hand, on a copy, nothing learnt */
static double knows(const Being*b0,const Tune*q){ static Being G; G=*b0; double X=0,Y=0,Z=0,u[M]; for(int t=0;t<20;t++){ sing(q,20+t,u); look(&G,&k,&w,&W0,u,OK,0,h,o,f,a); } int g=0; for(int i=0;i<600&&g<23;i++) if(look(&G,&k,&w,&W0,0,OK,0,h,o,f,a)){ sing(q,40+g,u); for(int m=0;m<M;m++){ X+=h[m]*u[m]; Y+=h[m]*h[m]; Z+=u[m]*u[m]; } g++; } return g<23?0:X/sqrt(Y*Z+1e-300); }
/* the same in fancy : what the inside knows, whatever its hand does */
static double inside(const Being*b0,const Tune*q){ static Being G; G=*b0; double X=0,Y=0,Z=0,u[M]; for(int t=0;t<20;t++){ sing(q,20+t,u); look(&G,&k,&w,&W0,u,HELD,0,h,o,f,a); } for(int g=0;g<23;g++){ look(&G,&k,&w,&W0,0,SHORTCUT,0,h,o,f,a); sing(q,40+g,u); for(int m=0;m<M;m++){ X+=f[m]*u[m]; Y+=f[m]*f[m]; Z+=u[m]*u[m]; } } return X/sqrt(Y*Z+1e-300); }
int main(int argc,char**v)
{
    double hours=atof(v[1]),thr=.6; uint64_t seed=strtoull(v[2],0,10); int learn=atoi(v[3]),cut=argc>4?atoi(v[4]):0; if(argc>5) thr=atof(v[5]); k=LAW; w=HAND; if(getenv("NOWANT")) CHANCE=1; ring_born(&b,seed,&k); uint64_t r[4],r2[4]; seedr(r,seed^0xABC); bells(&W0,r); Tune box[2][K],other[K]; seedr(r2,seed^0x7777);
    for(int z=0;z<2;z++) for(int i=0;i<K;i++) box[z][i]=fresh(r); for(int i=0;i<K;i++) other[i]=fresh(r2);
    int n=0; for(int l=0;l<L;l++){ double e=0; for(int m=0;m<M;m++) e+=W0.B[m][l]*W0.B[m][l]; if(e>0&&n<K){ weight[n]=sqrt(e); for(int m=0;m<M;m++) chord[n][m]=W0.B[m][l]/weight[n]; limb[n++]=l; } }
    int next[2][K],luck[K]; for(int z=0;z<2;z++) for(int i=0;i<K;i++) next[z][i]=follows(&box[z][i],PLAY+PAUSE,thr); for(int i=0;i<K;i++) luck[i]=follows(&other[i],PLAY+PAUSE,thr);
    for(int i=0;i<910;i++) look(&b,&k,&w,&W0,0,OK,1,h,o,f,a);
    long T=(long)(hours*3600/.132); int on=-1,at=0,wait=0,last=-1,turns[2]={0},hit[2]={0},old=0,lk[2]={0},cnt[2][K]={{0}},same[2]={0},all=0,to[2][K][K]; memset(to,0,sizeof to); char tail[2][41]={{0}}; int tl[2]={0};
    for(long t=0;t<T;t++){ int z=t>=T/2; double u[M]={0}; if(on>=0){ sing(&box[z][on],at,u); at++; } int le=learn==1?1:learn==2?!z:0; look(&b,&k,&w,&W0,on>=0?u:0,cut,le,h,o,f,a);
        if(on>=0&&at>=PLAY){ last=on; on=-1; wait=PAUSE; }
        else if(on<0&&wait>0) wait--; else if(on<0){ int best=-1; double top=thr; for(int i=0;i<K;i++) if(fabs(a[limb[i]])>top){ top=fabs(a[limb[i]]); best=i; } if(best>=0){ on=best; at=0; all++; long ph=z?t-T/2:t; if(last>=0&&ph>=T/3){ turns[z]++; cnt[z][best]++; hit[z]+=best==next[z][last]; lk[z]+=best==luck[last]; if(z) old+=best==next[0][last]; same[z]+=best==last; to[z][last][best]++; } if(tl[z]<40) tail[z][tl[z]++]='A'+best; else { memmove(tail[z],tail[z]+1,39); tail[z][39]='A'+best; } } }
        if(t%512==0) even(&b.l); }
    /* how settled: given the box, how sure is the next one (part of the turns taken by the commonest follower) */
    double sure[2]; for(int z=0;z<2;z++){ int s=0; for(int i=0;i<K;i++){ int m=0; for(int j=0;j<K;j++) if(to[z][i][j]>m) m=to[z][i][j]; s+=m; } sure[z]=turns[z]?s/(double)turns[z]:0; }
    #define F(x,z) (turns[z]?(x)/(double)turns[z]:0)
    double in=0; int ni=0; for(int i=0;i<K;i++){ double z=inside(&b,&box[1][i]); in+=z/K; ni+=z>.6; } double kn=0; int nk=0; for(int i=0;i<K;i++){ double z=knows(&b,&box[1][i]); kn+=z/K; nk+=z>.6; } printf("%llu plays %d inside %.3f insides %d know %.3f known %d kinds %d follow1 %.3f luck1 %.3f sure1 %.3f same1 %.3f follow2 %.3f old2 %.3f luck2 %.3f sure2 %.3f same2 %.3f | map1",(unsigned long long)seed,all,in,ni,kn,nk,(cnt[1][0]>0)+(cnt[1][1]>0)+(cnt[1][2]>0)+(cnt[1][3]>0),F(hit[0],0),F(lk[0],0),sure[0],F(same[0],0),F(hit[1],1),F(old,1),F(lk[1],1),sure[1],F(same[1],1));
    for(int i=0;i<K;i++) printf("%c",next[0][i]<0?'-':'A'+next[0][i]); printf(" %s | map2 ",tl[0]?tail[0]:"-"); for(int i=0;i<K;i++) printf("%c",next[1][i]<0?'-':'A'+next[1][i]); printf(" %s\n",tl[1]?tail[1]:"-"); return 0;
}
