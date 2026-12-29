/* Watcher NA, 2026-12-29.  The half-tune question of CORE-HALF.md, answered with no loop at all: a straight line from the last D looks of the two voices that are heard to the two that are not.
   It lives the same life as year6.c (same births, same tunes in the same order), learns only while a tune is heard, by the ordinary line fit with forgetting (recursive least squares); while the question is asked it does not learn.
   One line for (voices 0,1 -> 2,3) and one for (2,3 -> 0,1).  Numbers it keeps: 2 x (2D x 2D table + 2D x 2 weights).
   It has no inside that runs, cannot go on by itself, and has nothing for the time when the ear is shut.
   d_fir2 : the same with how=7 : the loop's own law of two speeds (loop3.h, how 7) put on the line : W = S + F, one table of sureness, the slow part learns from its own mistakes weighed by 1/(1+mistake/trust), F fades by half every `half` looks, day and night.
   d_fir D= forget= spark= days= seed= lives= threads= */
#include <stdio.h>
#include <stdlib.h>
#include "loop3.h"
#include <omp.h>
#define TAU 6.283185307179586
#define KM 128
typedef struct { double f[3],c[3][M],s[3][M]; } Tune;
static Tune fresh(uint64_t*r){ Tune q; double p=0; for(int j=0;j<3;j++){ q.f[j]=TAU*exp(log(1/24.)+uni(r)*(log(1/5.)-log(1/24.))); for(int m=0;m<M;m++){ q.c[j][m]=normal(r); q.s[j][m]=normal(r); p+=q.c[j][m]*q.c[j][m]+q.s[j][m]*q.s[j][m]; } }
    p=.5/sqrt(p/2/M); for(int j=0;j<3;j++) for(int m=0;m<M;m++){ q.c[j][m]*=p; q.s[j][m]*=p; } return q; }
static void sing(const Tune*q,double t,double*s){ for(int m=0;m<M;m++) s[m]=0; for(int j=0;j<3;j++){ double a=cos(q->f[j]*t),b=sin(q->f[j]*t); for(int m=0;m<M;m++) s[m]+=q->c[j][m]*a+q->s[j][m]*b; } }
static int D=24,HOW=0; static double LAM=1-6e-5,SPARK=1e-3,NOISE=0,HALF=1e4,QUICK=.05,TRUST=1e-4,P0=100;
typedef struct { double P[2][KM][KM],w[2][KM][2],S[2][KM][2]; uint64_t r[4]; } Fir;
static void fade(Fir*F,double looks){ if(!HOW) return; double z=1-pow(.5,looks/HALF); for(int h=0;h<2;h++) for(int i=0;i<2*D;i++) for(int c=0;c<2;c++) F->w[h][i][c]-=z*(F->w[h][i][c]-F->S[h][i][c]); }
static void line_in(double*x,const double (*h)[M],int t,int half,uint64_t*r,double spark){ int o=half?2:0; for(int d=0;d<D;d++) for(int m=0;m<2;m++) x[2*d+m]=h[t-1-d][o+m]+(spark>0?spark*3.4641016*(uni(r)-.5):0); }
static void learn(Fir*F,const Tune*q,double t0)
{   static _Thread_local double h[1400][M]; int K=2*D; for(int t=0;t<1400;t++){ sing(q,t0+t,h[t]); if(NOISE>0) for(int m=0;m<M;m++) h[t][m]+=NOISE*normal(F->r); } double il=1/LAM;
    for(int t=D;t<1400;t++) for(int half=0;half<2;half++){ double x[KM],g[KM],r=0; line_in(x,h,t,half,F->r,SPARK); double (*P)[KM]=F->P[half]; for(int i=0;i<K;i++){ double z=0; const double*p=P[i]; for(int j=0;j<K;j++) z+=p[j]*x[j]; g[i]=z; r+=z*x[i]; }
        int o=half?0:2; double gone=il;
        if(!HOW){ double d=1/(LAM+r); for(int c=0;c<2;c++){ double e=h[t][o+c]; for(int i=0;i<K;i++) e-=F->w[half][i][c]*x[i]; e*=d; for(int i=0;i<K;i++) F->w[half][i][c]+=e*g[i]; }
            for(int i=0;i<K;i++){ double z=g[i]*d; double*p=P[i]; for(int j=0;j<K;j++) p[j]=(p[j]-z*g[j])*gone; } }
        else { double e[2],y[2],es=0; for(int c=0;c<2;c++){ e[c]=y[c]=h[t][o+c]; for(int i=0;i<K;i++){ e[c]-=F->w[half][i][c]*x[i]; y[c]-=F->S[half][i][c]*x[i]; } es+=y[c]*y[c]; } double hh=1/(1+es/2/.25/TRUST),slow=hh/(LAM+hh*r),all=r/(1+r); if(all<QUICK) all=QUICK; all/=r+1e-300;
            for(int c=0;c<2;c++) for(int i=0;i<K;i++){ F->w[half][i][c]+=e[c]*all*g[i]; F->S[half][i][c]+=y[c]*slow*g[i]; }
            for(int i=0;i<K;i++){ double z=g[i]*slow; double*p=P[i]; for(int j=0;j<K;j++) p[j]=(p[j]-z*g[j])*gone; } }
        if(half&&t%64==0) fade(F,64); }
    for(int half=0;half<2;half++) for(int i=0;i<K;i++) for(int j=0;j<i;j++){ double z=.5*(F->P[half][i][j]+F->P[half][j][i]); F->P[half][i][j]=F->P[half][j][i]=z; } }
static double fills(Fir*F,const Tune*q,uint64_t*r,double*err)
{   double tot=0,h[138][M]; int K=2*D; for(int half=0;half<2;half++){ double t0=1e4*uni(r),A=0,B=0,S=0; double c[138][M]; for(int t=0;t<138;t++){ sing(q,t0+t,c[t]); for(int m=0;m<M;m++) h[t][m]=c[t][m]+(NOISE>0?NOISE*normal(F->r):0); } int o=half?0:2;
        for(int t=92;t<138;t++){ double x[KM]; line_in(x,h,t,half,F->r,0); for(int m=0;m<2;m++){ double z=0; for(int i=0;i<K;i++) z+=F->w[half][i][m]*x[i]; A+=z*c[t][o+m]; B+=z*z; S+=c[t][o+m]*c[t][o+m]; } } tot+=A/sqrt(B*S+1e-300)/2; if(err) *err+=(B-2*A+S)/S/2; } return tot; }
#define MK 12
static const double marks[MK]={.6,1,2.6,3,9.6,10,29.6,30,99.6,100,364.6,365};
int main(int c,char**v)
{   int lives=8,threads=4; uint64_t s0=2001; double days=10.1,f=6e-5;
    for(int i=1;i<c;i++){ char*e=strchr(v[i],'='); if(!e) continue; *e=0; const char*n=v[i]; double x=atof(e+1);
        #define SET(name,var) if(!strcmp(n,name)) var=x;
        SET("lives",lives) if(!strcmp(n,"seed")) s0=strtoull(e+1,0,10); SET("days",days) SET("threads",threads) SET("D",D) SET("forget",f) SET("spark",SPARK) SET("noise",NOISE) SET("how",HOW) SET("half",HALF) SET("quick",QUICK) SET("trust",TRUST) SET("p0",P0) *e='='; }
    LAM=1-f; omp_set_num_threads(threads); static double R[256][MK][8];
    #pragma omp parallel for schedule(dynamic)
    for(int b=0;b<lives;b++){ uint64_t seed=s0+b; Fir*F=calloc(1,sizeof(Fir)),*Q=malloc(sizeof(Fir)); seedr(F->r,seed^0x51DE51DEull); for(int h=0;h<2;h++) for(int i=0;i<2*D;i++) F->P[h][i][i]=P0; uint64_t r[4],z[4]; seedr(r,seed^0xABCDEF); seedr(z,seed^0x777777);
        int64_t day=(int64_t)(86400/.132),end=(int64_t)(days*day),t=0; int mk=0,n=0; Tune known[5],last; for(int i=0;i<5;i++) known[i]=fresh(r); last=known[0];
        while(t<end){ if(t%day<day*2/3){ int j=n<5?n:(int)(uni(r)*10); n++; if(j>=5) last=fresh(r); const Tune*q=j<5?&known[j]:&last; double t0=1e4*uni(r); learn(F,q,t0); fade(F,600); } else fade(F,2000); t+=2000;
            if(mk<MK&&t>=marks[mk]*day){ double*o=R[b][mk]; o[4]=9; for(int i=0;i<5;i++){ double a=0; for(int e=0;e<2;e++) a+=fills(F,&known[i],z,&o[3])/2; o[0]+=a/5; if(a<o[4]) o[4]=a; } o[3]/=10; for(int i=0;i<8;i++){ Tune q=fresh(z); o[2]+=fills(F,&q,z,0)/8; *Q=*F; learn(Q,&q,1e4*uni(z)); o[1]+=fills(Q,&q,z,0)/8; } o[5]+=fills(F,&last,z,0); o[7]=1; mk++; } }
        free(F); free(Q); }
    for(int m=0;m<MK;m++){ double a[8]={0},n=0,w=9; for(int b=0;b<lives;b++) if(R[b][m][7]>0){ n++; for(int i=0;i<8;i++) a[i]+=R[b][m][i]; if(R[b][m][0]<w) w=R[b][m][0]; } if(!n) continue; for(int i=0;i<8;i++) a[i]/=n; for(int i=1;i<c;i++) printf("%s ",v[i]);
        printf("| numbers kept %d | day %g lives %.0f | the unheard half: staples %.3f (lowest life %.2f, worst tune %.2f; wrong against saying nothing %.2f) brand-new after 3 min %.3f never %.3f last new one %.2f\n",2*(4*D*D+4*D*(HOW?2:1)),marks[m],n,a[0],w,a[4],a[3],a[1],a[2],a[5]); }
    return 0; }
