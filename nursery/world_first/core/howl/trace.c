/* trace SEED : look by look around the seam: 3 min of a tune, then alone */
#include "howl.h"
static Law k; static Hand w; static World W0; static double s[M],h[M],o[M],f[M],a[L];
static double teeth(const Being*b){ double z=0,y=0; for(int m=0;m<M;m++) for(int l=0;l<L;l++){ double u=0; for(int i=0;i<LAGS;i++) u+=b->D[m][i*L+l]; double d=u-W0.B[m][l]; z+=d*d; y+=W0.B[m][l]*W0.B[m][l]; } return sqrt(z/y); }
int main(int c,char**v){ uint64_t seed=strtoull(v[1],0,10); k=LAW; w=HAND; static Being b; ring_born(&b,seed,&k); uint64_t r[4]; seedr(r,seed^0xABC); bells(&W0,r); for(int t=0;t<910;t++) look(&b,&k,&w,&W0,0,OK,1,h,o,f,a); printf("crib teeth %.3f level %.3f\n",teeth(&b),level(&b.l)); Tune q=fresh(r); double t0=1e3*uni(r);
    double X=0,Y=0,Z=0,U=0,V=0; for(int t=0;t<1400+90;t++){ sing(&q,t0+t,s); const int on=t<1400; look(&b,&k,&w,&W0,on?s:0,OK,1,h,o,f,a); for(int m=0;m<M;m++){ X+=f[m]*s[m]; Y+=f[m]*f[m]; Z+=s[m]*s[m]; U+=o[m]*o[m]; V+=h[m]*h[m]; }
        const int e=t<1380?50:t<1420?1:10; if((t+1)%e==0){ printf("%5d %s like %.3f |f| %.3f |song| %.3f |own| %.3f |heard| %.3f teeth %.3f level %.4f lack %.2f\n",t+1,on?"song":"alone",X/sqrt(Y*Z+1e-300),sqrt(Y/e),sqrt(Z/e),sqrt(U/e),sqrt(V/e),teeth(&b),level(&b.l),1-b.qf/(b.ff+1e-6)); X=Y=Z=U=V=0; } }
    return 0; }
