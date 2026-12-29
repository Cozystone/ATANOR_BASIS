/* practice SEED MIN : a tune is sung for 3 min.  Then MIN minutes alone : playing freely / hand held / old loop left to itself.  Then six other tunes (3 min each).  What is left of the first?  cue of 8, 20, 40, 92 looks with the hand tied, then 6 s in fancy */
#ifndef RING
#define RING "ring_d.h"
#endif
#include RING
static Law k; static Hand w; static World W0; static double s[M],h[M],o[M],f[M],a[L];
static double knows(const Being*b,const Tune*q,int cue){ double X=0,Y=0,Z=0; for(int j=0;j<4;j++){ static Being e; e=*b; World V=W0; double T=5e3+j*777; for(int t=0;t<cue;t++){ sing(q,T+t,s); look(&e,&k,&w,&V,s,HELD,0,h,o,f,a); } for(int t=cue;t<cue+46;t++){ look(&e,&k,&w,&V,0,SHORTCUT,0,h,o,f,a); double u[M]; sing(q,T+t,u); for(int m=0;m<M;m++){ X+=f[m]*u[m]; Y+=f[m]*f[m]; Z+=u[m]*u[m]; } } } return X/sqrt(Y*Z+1e-300); }
int main(int c,char**v)
{   uint64_t seed=strtoull(v[1],0,10); double mins=c>2?atof(v[2]):10; k=LAW; w=HAND; static Being b,e; uint64_t r[4]; seedr(r,seed^0xABC); ring_born(&b,seed,&k); bells(&W0,r); for(int t=0;t<910;t++) look(&b,&k,&w,&W0,0,OK,1,h,o,f,a); Tune q=fresh(r),z[6]; for(int j=0;j<6;j++) z[j]=fresh(r); double t0=1e3*uni(r); for(int t=0;t<1400;t++){ sing(&q,t0+t,s); look(&b,&k,&w,&W0,s,OK,1,h,o,f,a); }
    World K=W0; int cu[]={8,20,40,92}; printf("%llu",(unsigned long long)seed); for(int i=0;i<4;i++) printf(" fresh%d %.3f",cu[i],knows(&b,&q,cu[i]));
    const char*nm[]={"free","held"}; int cut[]={OK,HELD};
    for(int y=0;y<2;y++){ e=b; W0=K; double W1[N][N]; memcpy(W1,e.l.S,sizeof W1); for(int t=0;t<mins*454.5;t++) look(&e,&k,&w,&W0,0,cut[y],1,h,o,f,a); double d=0; for(int i=0;i<N;i++) for(int j=0;j<N;j++) d+=(e.l.S[i][j]-W1[i][j])*(e.l.S[i][j]-W1[i][j]); printf(" %s_moved %.4f",nm[y],sqrt(d)); for(int i=1;i<4;i++) printf(" %s_then%d %.3f",nm[y],cu[i],knows(&e,&q,cu[i]));
        for(int j=0;j<6;j++){ for(int t=0;t<1400;t++){ sing(&z[j],t,s); look(&e,&k,&w,&W0,s,OK,1,h,o,f,a); } if(j==1||j==5) for(int i=1;i<4;i++) printf(" %s_after%d_%d %.3f",nm[y],j+1,cu[i],knows(&e,&q,cu[i])); } printf(" %s_last %.3f",nm[y],knows(&e,&z[5],40)); }
    printf("\n"); return 0; }
