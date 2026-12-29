/* prove SEED : what the drawing says must hold, looked at in one birth.
   crib (2 min), one new song (3 min), then copies of the being:
     over      the largest excess of |x'| over sqrt(RHO2 |x|2 + 3.315 |s|2) + tremble, in every look of this program (must never be above 0)
               (3.315 is the largest value of (2 t^1.5 / sqrt(KAPPA) + 1) / (1+t)2 , for KAPPA = .04 ; so the inside can never be larger than 9.16 times the loudest it goes on hearing)
     alone     an hour in a silent room: own sound, inside's size and travel after 10 s, 1 min, 10 min, 1 h
     cuts      hand held, strike left out, toy away, ear stopped, wires out: size of the inside and strength of the strokes 30 s later, as a part of what they were
     strong    wires ten times too strong, or thrown about at random, hand held: size 30 s later ; hand free: largest size in ten minutes
     again     the hand held for a whole minute (455 looks), then let go: own sound 52..60 s later, and 10 min later   (before 16:16 it was held 34 s and read 18..26 s later; the watcher of rules found it)
     rough     an hour of bad rooms and bad bodies (hiss, late, heavy, loud, strange bells, deaf, dumb, held, songs up to twice as loud) : only `over` is looked at */
#ifndef RING
#define RING "e_howl.h"
#endif
#include RING
#ifndef GAIN
#define GAIN 3.315
#endif
static Law k; static Hand w; static World W0,K; static double s[M],h[M],o[M],f[M],a[L]; static double worst=-9,big=0; static long looks=0;
static double nx(const Being*b){ double q=0; for(int j=0;j<N;j++) q+=b->l.x[j]*b->l.x[j]; return sqrt(q); }
static double nm(const double*v,int n){ double q=0; for(int m=0;m<n;m++) q+=v[m]*v[m]; return sqrt(q); }
static double step(Being*b,const double*others,int cut,int learn){ double x0[N],n0=nx(b); memcpy(x0,b->l.x,sizeof x0); look(b,&k,&w,&W0,others,cut,learn,h,o,f,a); double d=0; for(int j=0;j<N;j++) d+=(b->l.x[j]-x0[j])*(b->l.x[j]-x0[j]); const double z=nx(b),over=z-sqrt(RHO*RHO*n0*n0+GAIN*nm(h,M)*nm(h,M))-k.spark*1.7320508075688773*sqrt(N); if(over>worst) worst=over; if(z>big) big=z; looks++; return sqrt(d); }
int main(int c,char**v){ uint64_t seed=strtoull(v[1],0,10); if(getenv("RANDF")) RANDF=1; if(getenv("NOCUT")) NOCUT=1; k=LAW; w=HAND; static Being b,e; ring_born(&b,seed,&k); uint64_t r[4]; seedr(r,seed^0xABC); bells(&W0,r); for(int t=0;t<910;t++) step(&b,0,OK,1); Tune q=fresh(r); double t0=1e3*uni(r); for(int t=0;t<1400;t++){ sing(&q,t0+t,s); step(&b,s,OK,1); } for(int t=0;t<76;t++) step(&b,0,OK,1); K=W0; printf("%llu",(unsigned long long)seed);
    {   e=b; W0=K; long at[]={60,455,4545,27273}; const char*nn[]={"10s","1min","10min","1h"}; int i=0; double own=0,tr=0,sz=0; long T=0; for(long t=0;t<27273;t++){ double d=step(&e,0,OK,1); if(at[i]-t<=60){ own+=nm(o,M)*nm(o,M); tr+=d; sz+=nx(&e); T++; } if(t+1==at[i]){ printf(" own_%s %.4f size_%s %.4f travel_%s %.4f",nn[i],sqrt(own/T),nn[i],sz/T,nn[i],tr/T); i++; own=tr=sz=0; T=0; } } }
    double s0=0,a0=0; e=b; W0=K; for(int t=0;t<60;t++){ step(&e,0,OK,1); s0+=nx(&e)/60; a0+=nm(a,L)*nm(a,L)/60; } a0=sqrt(a0);
    const int cs[]={HELD,TEETH,DUMB,EAR,MEMORY}; const char*cn[]={"held","strikeout","toyaway","earstop","wiresout"}; for(int i=0;i<5;i++){ e=b; W0=K; double sz=0,aa=0; for(int t=0;t<258;t++){ step(&e,0,cs[i],1); if(t>=198){ sz+=nx(&e)/60; aa+=nm(a,L)*nm(a,L)/60; } } printf(" %s_size %.4f %s_strokes %.4f",cn[i],sz/s0,cn[i],sqrt(aa)/a0); if(i==0){ for(int t=258;t<455;t++) step(&e,0,HELD,1); double y=0; for(int t=0;t<4545;t++){ if(t==395||t==4485) y=0; step(&e,0,OK,1); y+=nm(o,M)*nm(o,M); if(t==454) printf(" again_1min %.4f",sqrt(y/60)); } printf(" again_10min %.4f",sqrt(y/60)); } }
    for(int way=0;way<2;way++){ static Being g; g=b; for(int i=0;i<N;i++) for(int j=0;j<N;j++){ g.l.W[i][j]=way?3*normal(r):10*g.l.W[i][j]; g.l.S[i][j]=g.l.W[i][j]; } e=g; W0=K; double sz=0; for(int t=0;t<258;t++){ step(&e,0,HELD,1); if(t>=198) sz+=nx(&e)/60; } printf(" %s_held_size %.4f",way?"thrown":"tenfold",sz/s0); e=g; W0=K; big=0; for(int t=0;t<4545;t++) step(&e,0,OK,1); printf(" %s_free_largest %.3f",way?"thrown":"tenfold",big/s0); }
    e=b; static World J; for(int g=0;g<60;g++){ int cut=OK; const double z=uni(r); W0=K; if(z<.2) W0.hiss=.2*uni(r); else if(z<.35) cut=HELD; else if(z<.5) W0.late=1+(int)(3*uni(r)); else if(z<.6) W0.heavy=.8; else if(z<.7){ bells(&J,r); memcpy(W0.B,J.B,sizeof J.B); } else if(z<.8){ for(int m=0;m<M;m++) for(int l=0;l<L;l++) W0.B[m][l]*=5; } else if(z<.85) cut=EAR; else if(z<.9) cut=DUMB; Tune p=fresh(r); const double amp=2*uni(r); for(int t=0;t<455;t++){ sing(&p,t,s); for(int m=0;m<M;m++) s[m]*=amp; step(&e,(t/150)%2?0:s,cut,1); } }
    printf(" over %.3e looks %ld\n",worst,looks); return 0; }
