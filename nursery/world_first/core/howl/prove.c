/* prove SEED : what the drawing says must hold, looked at in one birth.
   crib (2 min), one new song (3 min), then copies of the being, in a quiet room unless said otherwise:
     over      the largest excess of |x'| over what the law allows (LIMIT in howl.h) + the spark, in every look of this program (must never be above 0)
     alone     an hour in a silent room: own sound, the inside's size and travel (how far it goes in a look), the hand's strength, after 10 s, 1 min, 10 min, 1 h
     cuts      hand held, strike left out, toy away, ear stopped, wires out :  _walk  how far the inside goes in the first 10 s as a part of what it goes when free
                                                                                 _size  its size half a minute later, as a part of what it was ;  _strokes  the hand's strength then
     back      hand held / toy away / ear stopped for one minute and for ten minutes, then all given back: own sound 52..60 s later
     strong    wires ten times too strong, or thrown about at random, hand held: size half a minute later ; hand free: largest size in ten minutes
     rough     an hour of bad rooms and bad bodies (hiss, late, heavy, loud, strange bells, deaf, dumb, held, songs up to twice as loud) : only `over` is looked at */
#ifndef RING
#define RING "howl.h"
#endif
#include RING
#ifndef STAND
#define STAND RHO
#endif
#ifndef LIMIT
#define LIMIT(y,ss,ff) (RHO*RHO*(y)+3.315*(ss))    /* the form of 15:55 */
#endif
static Law k; static Hand w; static World W0,K; static double s[M],h[M],o[M],f[M],a[L]; static double worst=-9,big=0,went=0; static long looks=0;
static double nx(const Being*b){ double q=0; for(int j=0;j<N;j++) q+=b->l.x[j]*b->l.x[j]; return sqrt(q); }
static double nm(const double*v,int n){ double q=0; for(int m=0;m<n;m++) q+=v[m]*v[m]; return sqrt(q); }
static double step(Being*b,const double*others,int cut,int learn)
{   double x0[N],n0=nx(b); memcpy(x0,b->l.x,sizeof x0); look(b,&k,&w,&W0,others,cut,learn,h,o,f,a); double d=0,g=0; for(int j=0;j<N;j++){ const double t=b->l.x[j]-x0[j],v=b->l.x[j]-STAND*x0[j]; d+=t*t; g+=v*v; } went=sqrt(g);
    const double z=nx(b),over=z-sqrt(LIMIT(n0*n0,nm(h,M)*nm(h,M),nm(f,M)*nm(f,M)))-k.spark*1.7320508075688773*sqrt(N); if(over>worst) worst=over; if(z>big) big=z; looks++; return sqrt(d); }
static double own(Being*e,int from,int to){ double y=0; for(int t=0;t<to;t++){ step(e,0,OK,1); if(t>=from) y+=nm(o,M)*nm(o,M); } return sqrt(y/(to-from)); }
int main(int c,char**v)
{
    uint64_t seed=strtoull(v[1],0,10); k=LAW; w=HAND; static Being b,e; ring_born(&b,seed,&k); uint64_t r[4]; seedr(r,seed^0xABC); bells(&W0,r); for(int t=0;t<910;t++) step(&b,0,OK,1);
    Tune q=fresh(r); double t0=1e3*uni(r); for(int t=0;t<1400;t++){ sing(&q,t0+t,s); step(&b,s,OK,1); } for(int t=0;t<76;t++) step(&b,0,OK,1); K=W0; printf("%llu",(unsigned long long)seed);
    {   e=b; W0=K; long at[]={60,455,4545,27273}; const char*nn[]={"10s","1min","10min","1h"}; int i=0; double ow=0,tr=0,sz=0,st=0; long T=0; for(long t=0;t<27273;t++){ double d=step(&e,0,OK,1); if(at[i]-t<=60){ ow+=nm(o,M)*nm(o,M); tr+=d; sz+=nx(&e); st+=nm(a,L)*nm(a,L); T++; } if(t+1==at[i]){ printf(" own_%s %.4f size_%s %.4f travel_%s %.4f stroke_%s %.4f",nn[i],sqrt(ow/T),nn[i],sz/T,nn[i],tr/T,nn[i],sqrt(st/T)); i++; ow=tr=sz=st=0; T=0; } } }
    double s0=0,a0=0,g0=0; e=b; W0=K; for(int t=0;t<76;t++){ step(&e,0,OK,1); g0+=went; if(t<60){ s0+=nx(&e)/60; a0+=nm(a,L)*nm(a,L)/60; } } a0=sqrt(a0);
    const int cs[]={HELD,DUMB,EAR,TEETH,MEMORY}; const char*cn[]={"held","toyaway","earstop","strikeout","wiresout"};
    for(int i=0;i<5;i++){ e=b; W0=K; double sz=0,aa=0,g=0; for(int t=0;t<258;t++){ step(&e,0,cs[i],1); if(t<76) g+=went; if(t>=198){ sz+=nx(&e)/60; aa+=nm(a,L)*nm(a,L)/60; } } printf(" %s_walk %.4f %s_size %.4f %s_strokes %.4f",cn[i],g/g0,cn[i],sz/s0,cn[i],sqrt(aa)/a0); }
    const int len[]={455,4545}; const char*ln[]={"1min","10min"}; for(int j=0;j<2;j++) for(int i=0;i<3;i++){ e=b; W0=K; for(int t=0;t<len[j];t++) step(&e,0,cs[i],1); printf(" back_%s_%s %.4f",cn[i],ln[j],own(&e,395,455)); }
    for(int way=0;way<2;way++){ static Being g; g=b; for(int i=0;i<N;i++) for(int j=0;j<N;j++){ g.l.W[i][j]=way?3*normal(r):10*g.l.W[i][j]; g.l.S[i][j]=g.l.W[i][j]; } e=g; W0=K; double sz=0; for(int t=0;t<258;t++){ step(&e,0,HELD,1); if(t>=198) sz+=nx(&e)/60; } printf(" %s_held_size %.4f",way?"thrown":"tenfold",sz/s0); e=g; W0=K; big=0; for(int t=0;t<4545;t++) step(&e,0,OK,1); printf(" %s_free_largest %.3f",way?"thrown":"tenfold",big/s0); }
    e=b; static World J; for(int g=0;g<60;g++){ int cut=OK; const double z=uni(r); W0=K; if(z<.2) W0.hiss=.2*uni(r); else if(z<.35) cut=HELD; else if(z<.5) W0.late=1+(int)(3*uni(r)); else if(z<.6) W0.heavy=.8; else if(z<.7){ bells(&J,r); memcpy(W0.B,J.B,sizeof J.B); } else if(z<.8){ for(int m=0;m<M;m++) for(int l=0;l<L;l++) W0.B[m][l]*=5; } else if(z<.85) cut=EAR; else if(z<.9) cut=DUMB; Tune p=fresh(r); const double amp=2*uni(r); for(int t=0;t<455;t++){ sing(&p,t,s); for(int m=0;m<M;m++) s[m]*=amp; step(&e,(t/150)%2?0:s,cut,1); } }
    printf(" over %.3e looks %ld\n",worst,looks); return 0;
}
