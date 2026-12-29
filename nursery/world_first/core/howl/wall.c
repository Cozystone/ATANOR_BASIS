/* wall SEED : the hand counted by the wall clock, every look, from the very look in which the singer has stopped (asked for by watcher ga, 2026-12-29 16:57 Korea, before any unseen birth was run).  Same births, same starts as illness.c.
   clean = first 10 s (line H8), uneven5 = the same where one answer in twenty comes a look late (line H11), 10-30 s and 30-60 s beside */
#ifndef RING
#define RING "howl.h"
#endif
#include RING
static Law k; static Hand w; static World W0; static double s[M],h[M],o[M],f[M],a[L]; static Tune q; static double t0;
static void start(Being*b,uint64_t seed,double uneven){ uint64_t r[4]; seedr(r,seed^0xABC); ring_born(b,seed,&k); bells(&W0,r); W0.uneven=uneven; for(int t=0;t<910;t++) look(b,&k,&w,&W0,0,OK,1,h,o,f,a); q=fresh(r); t0=1e3*uni(r); for(int t=0;t<1400;t++){ sing(&q,t0+t,s); look(b,&k,&w,&W0,s,OK,1,h,o,f,a); if(t%512==0) even(&b->l); } }
int main(int c,char**v)
{   uint64_t seed=strtoull(v[1],0,10); k=LAW; w=HAND; static Being b; printf("%llu",(unsigned long long)seed); double un[]={0,.05}; const char*nm[]={"clean","uneven5"}; int cut[]={76,227,455};
    for(int i=0;i<2;i++){ start(&b,seed,un[i]); double X=0,Y=0,Z=0; int j=0; for(int t=0;t<455;t++){ look(&b,&k,&w,&W0,0,OK,1,h,o,f,a); double u[M]; sing(&q,t0+1400+t,u); for(int m=0;m<M;m++){ X+=h[m]*u[m]; Y+=h[m]*h[m]; Z+=u[m]*u[m]; } if(t==cut[j]-1){ printf(" %s_%s %.3f",nm[i],j==0?"10s":j==1?"30s":"60s",X/sqrt(Y*Z+1e-300)); X=Y=Z=0; j++; } } }
    printf("\n"); return 0; }
