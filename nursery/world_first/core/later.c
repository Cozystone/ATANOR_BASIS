/* Can an old loop still make a new friend?  It lives DAYS with five familiar tunes; then one of them is never heard again and a new tune takes its place among the familiar.
   Asked on mornings and evenings afterwards: the new regular, the four that stayed, and the one that went.   later DAYS AFTER SEED FORGET TREMBLE HOW PARAMS */
#include <stdio.h>
#include <stdlib.h>
#include "loop3.h"
#define TAU 6.283185307179586
typedef struct { double f[3],c[3][M],s[3][M]; } Tune;
static Tune fresh(uint64_t*r){ Tune q; double p=0; for(int j=0;j<3;j++){ q.f[j]=TAU*exp(log(1/24.)+uni(r)*(log(1/5.)-log(1/24.))); for(int m=0;m<M;m++){ q.c[j][m]=normal(r); q.s[j][m]=normal(r); p+=q.c[j][m]*q.c[j][m]+q.s[j][m]*q.s[j][m]; } }
    p=.5/sqrt(p/2/M); for(int j=0;j<3;j++) for(int m=0;m<M;m++){ q.c[j][m]*=p; q.s[j][m]*=p; } return q; }
static void sing(const Tune*q,double t,double*s){ for(int m=0;m<M;m++) s[m]=0; for(int j=0;j<3;j++){ double a=cos(q->f[j]*t),b=sin(q->f[j]*t); for(int m=0;m<M;m++) s[m]+=q->c[j][m]*a+q->s[j][m]*b; } }
static Loop E;
static double goes(const Loop*L,const Law*k,const Tune*q,uint64_t*r)
{ E=*L; double s[M],h[M],A=0,B=0,D=0,t0=1e4*uni(r); for(int t=0;t<92;t++){ sing(q,t0+t,s); look(&E,k,s,0,0); }
  for(int t=92;t<138;t++){ look(&E,k,0,0,h); sing(q,t0+t,s); for(int m=0;m<M;m++){ A+=h[m]*s[m]; B+=h[m]*h[m]; D+=s[m]*s[m]; } } return A/sqrt(B*D+1e-300); }
int main(int c,char**v)
{   double days=atof(v[1]),after=atof(v[2]); uint64_t seed=strtoull(v[3],0,10); Law k=LAW; k.lam=1-atof(v[4]); k.spark=atof(v[5]); k.how=atoi(v[6]); if(c>7){ sscanf(v[7],"%lf,%lf,%lf,%lf,%lf",&k.lamf,&k.half,&k.quick,&k.sleep,&k.trust); k.lamf=1-k.lamf; }
    static Loop L; born(&L,seed,&k); uint64_t r[4],z[4]; seedr(r,seed^0xABCDEF); seedr(z,seed^0x123456); const double DT=.132; int64_t day=(int64_t)(86400/DT),end=(int64_t)((days+after)*day),turn=(int64_t)(days*day),t=0; int n=0,done=0,times=0,mk=0; Tune known[5],gone,last; for(int i=0;i<5;i++) known[i]=fresh(r); gone=known[4];
    double marks[]={-.4,0,.1,.3,.6,1,2.6,3,6.6,7,13.6,14,29.6,30,59.6,60},s[M];
    while(t<end){
        if(!done&&t>=turn){ gone=known[4]; known[4]=fresh(r); done=1; times=0; }
        if(t%day<day*2/3){ int j=n<5?n:(int)(uni(r)*10); n++; if(j>=5) last=fresh(r); if(j==4) times++; const Tune*q=j<5?&known[j]:&last; double t0=1e4*uni(r); for(int i=0;i<1400;i++){ sing(q,t0+i,s); look(&L,&k,s,1,0); } even(&L); for(int i=0;i<400;i++) look(&L,&k,0,1,0); }
        else for(int i=0;i<1800;i++) look(&L,&k,0,1,0);
        for(int i=0;i<200;i++) look(&L,&k,0,1,0); t+=2000;
        double l=level(&L); if(!(l<1e6)){ printf("BROKE %s %s seed %llu\n",v[6],c>7?v[7]:"-",(unsigned long long)seed); return 0; }
        while(mk<16&&t>=turn+marks[mk]*day){ double a=0,b=0,g=0; int R=4; for(int e=0;e<R;e++){ for(int i=0;i<4;i++) a+=goes(&L,&k,&known[i],z)/4/R; b+=goes(&L,&k,&known[4],z)/R; g+=goes(&L,&k,&gone,z)/R; }
            printf("LATER %s how %s %s N %d born %g seed %llu | day %+.1f | stayed %.3f | new regular %.3f (heard %d times) | gone %.3f\n",v[4],v[6],c>7?v[7]:"-",N,days,(unsigned long long)seed,marks[mk],a,b,times,g); fflush(stdout); mk++; }
    }
    return 0;
}
