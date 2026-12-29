/* share SEED : in its own turn, in what part of the steps does the cut work?  after the crib and a song : first 30 s, then an hour alone */
#include "probe.h"
static Law k; static Hand w; static World W0; static double s[M],h[M],o[M],f[M],a[L];
int main(int c,char**v){ uint64_t seed=strtoull(v[1],0,10); k=LAW; w=HAND; static Being b; uint64_t r[4]; seedr(r,seed^0xABC); ring_born(&b,seed,&k); bells(&W0,r); for(int t=0;t<910;t++) look(&b,&k,&w,&W0,0,OK,1,h,o,f,a); Tune q=fresh(r); double t0=1e3*uni(r); for(int t=0;t<1400;t++){ sing(&q,t0+t,s); look(&b,&k,&w,&W0,s,OK,1,h,o,f,a); }
  OWN=CUTS=0; for(int t=0;t<227;t++) look(&b,&k,&w,&W0,0,OK,1,h,o,f,a); printf("%llu first30s %.3f",(unsigned long long)seed,CUTS/(double)OWN); OWN=CUTS=0; for(int t=0;t<27273;t++) look(&b,&k,&w,&W0,0,OK,1,h,o,f,a); printf(" hour %.3f\n",CUTS/(double)OWN); return 0; }
