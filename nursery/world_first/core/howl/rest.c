/* rest SEED : songs with silences in them.  Crib 2 min, then 3 min of a tune that is on for 10 looks and silent for 5 (1.3 s on, .7 s off), again and again ; nobody tells it.
   barge   how loud its own sound is in the last minute's silences, as a part of the song's loudness
   hand    then it goes on alone by hand for 10 s : likeness to the song with its silences, by the wall clock ; hush : how loud it is where the song is silent, as a part of how loud where it sounds
   old     the old loop (ear always open, no hand), the same three minutes : likeness in fancy over the same 10 s ; oldhush : the same for it
   nap     the inside's clock : a silence of 20 looks in the middle of a song it knows well, its hand tied : how many looks behind it is afterwards (best shift, 0..30) */
#ifndef RING
#define RING "howl.h"
#endif
#include RING
static Law k; static Hand w; static World W0; static double s[M],h[M],o[M],f[M],a[L];
static double n2(const double*v){ double e=0; for(int m=0;m<M;m++) e+=v[m]*v[m]; return e; }
static int on(int t){ return t%15<10; }
int main(int c,char**v)
{   uint64_t seed=strtoull(v[1],0,10),r[4]; k=LAW; w=HAND; static Being b,e; static Loop g; seedr(r,seed^0xABC); ring_born(&b,seed,&k); bells(&W0,r); for(int t=0;t<910;t++) look(&b,&k,&w,&W0,0,OK,1,h,o,f,a); g=b.l; e=b;
    Tune q=fresh(r); double t0=1e3*uni(r),in=0,out=0,X=0,Y=0,Z=0,A=0,B=0; int na=0,nb=0;
    for(int t=0;t<1395;t++){ sing(&q,t0+t,s); if(!on(t)) memset(s,0,sizeof s); look(&b,&k,&w,&W0,s,OK,1,h,o,f,a); double p[N],n,z=foresee(&g,&k,p,&n); take(&g,&k,p,z,n,s,1,1); if(t%512==0){ even(&b.l); even(&g); } if(t>=945){ if(on(t)){ in+=n2(s); na++; } else { out+=n2(o); nb++; } } }
    printf("%llu barge %.3f",(unsigned long long)seed,sqrt(out/nb)/sqrt(in/na)); World W1=W0;
    for(int t=1395;t<1470;t++){ look(&b,&k,&w,&W0,0,OK,1,h,o,f,a); sing(&q,t0+t,s); if(!on(t)) memset(s,0,sizeof s); for(int m=0;m<M;m++){ X+=o[m]*s[m]; Y+=o[m]*o[m]; Z+=s[m]*s[m]; } if(on(t)) A+=n2(o)/50; else B+=n2(o)/25; } printf(" hand %.3f hush %.3f",X/sqrt(Y*Z+1e-300),sqrt(B/A)); X=Y=Z=A=B=0;
    for(int t=1395;t<1470;t++){ double p[N],n,z=foresee(&g,&k,p,&n); for(int m=0;m<M;m++) f[m]=dot(g.C[m],p); take(&g,&k,p,z,n,0,0,0); sing(&q,t0+t,s); if(!on(t)) memset(s,0,sizeof s); for(int m=0;m<M;m++){ X+=f[m]*s[m]; Y+=f[m]*f[m]; Z+=s[m]*s[m]; } if(on(t)) A+=n2(f)/50; else B+=n2(f)/25; } printf(" old %.3f oldhush %.3f",X/sqrt(Y*Z+1e-300),sqrt(B/A));
    /* the clock */
    W0=W1; q=fresh(r); for(int t=0;t<1400;t++){ sing(&q,t0+t,s); look(&e,&k,&w,&W0,s,OK,1,h,o,f,a); } for(int t=1400;t<1420;t++) look(&e,&k,&w,&W0,0,HELD,0,h,o,f,a); double u[46][M]; for(int t=0;t<46;t++){ look(&e,&k,&w,&W0,0,SHORTCUT,0,h,o,f,a); memcpy(u[t],f,sizeof f); } int best=0; double top=-9; for(int d=0;d<=30;d++){ X=Y=Z=0; for(int t=0;t<46;t++){ sing(&q,t0+1420+t-d,s); for(int m=0;m<M;m++){ X+=u[t][m]*s[m]; Y+=u[t][m]*u[t][m]; Z+=s[m]*s[m]; } } double y=X/sqrt(Y*Z+1e-300); if(y>top){ top=y; best=d; } } printf(" nap_behind %d nap_like %.3f\n",best,top); return 0; }
