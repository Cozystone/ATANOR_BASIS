/* my small tests of I1..I4 on the untouched law: births 2001..2048 */

#include RING
static Law k; static Hand w; static World W0; static double s[M],h[M],o[M],f[M],a[L];
int main(int c,char**v){ uint64_t seed=strtoull(v[1],0,10); k=LAW; w=HAND; static Being b,e; ring_born(&b,seed,&k); uint64_t r[4]; seedr(r,seed^0xABC); bells(&W0,r); for(int t=0;t<910;t++) look(&b,&k,&w,&W0,0,OK,1,h,o,f,a); Tune q=fresh(r); double t0=1e3*uni(r); for(int t=0;t<1400;t++){ sing(&q,t0+t,s); look(&b,&k,&w,&W0,s,OK,1,h,o,f,a); } for(int t=0;t<150;t++) look(&b,&k,&w,&W0,0,OK,1,h,o,f,a); World K=W0; printf("%llu",(unsigned long long)seed);
  { double x[]={.1,.11,.12,.13,.14,.15,.175,.2}; for(int i=0;i<8;i++){ e=b; W0=K; W0.hiss=x[i]; for(int t=0;t<150;t++) look(&e,&k,&w,&W0,0,HELD,1,h,o,f,a); int n=0; double p=0; for(int t=0;t<4545;t++){ n+=look(&e,&k,&w,&W0,0,HELD,1,h,o,f,a); } (void)p; printf(" h%g %.3f",x[i],n/4545.); } }
  printf("\n"); return 0; }
