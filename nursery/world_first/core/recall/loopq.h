/* The living loop with two speeds in every wire.
   W = S + F      S: the slow part (surer and surer, hardly forgets) ;  F: the quick part (always ready to change, fades by itself)
   how 0          one speed only, as loop.h  (S unused)
   how 4          each part has its own table of sureness (Ps never forgets, Pf forgets by lamf); the error is shared out by who is less sure
   how 5          one table of sureness for both; the quick part writes with at least `quick` of the error, along the directions the slow part knows least
   how 6, 7       as 4 and 5, but the slow part learns from ITS OWN mistakes (what it would have said without the quick part), not from the shared ones
   trust>0        (6, 7) sureness grows only where the slow part was right: an experience counts 1/(1 + its own mistake / trust)
   F fades by itself: half of it is gone after `half` looks.  sleep>0: with the ear shut S learns from the loop's own running what F adds (W itself stays) */
#include <stdint.h>
#include <math.h>
#include <string.h>
#ifndef N
#define N 64
#endif
#ifndef M
#define M 4
#endif
typedef struct { double W[N][N], S[N][N], P[N][N], Pf[N][N], C[M][N], x[N]; uint64_t r[4], n; double T, hb; double U[N][N], fresh, z[N], R; } Loop;      /* U: how unsure it is of its own state, right now (no memory: it is wiped by every look);  fresh: how wrong it was a moment ago */
typedef struct { double lam, eps, e, soft, spark; int how; double lamf, half, quick, sleep, trust; } Law;
static const Law LAW = { 1-1e-6, 1e-3, .25, 1., 1e-3, 0, 1-3e-4, 1e5, .1, 0., 0. };
static inline uint64_t rol(uint64_t v,int k){ return (v<<k)|(v>>(64-k)); }
static inline uint64_t draw(uint64_t*s){ uint64_t a=s[0]+s[3],t=s[1]<<17; s[2]^=s[0]; s[3]^=s[1]; s[1]^=s[2]; s[0]^=s[3]; s[2]^=t; s[3]=rol(s[3],45); return a; }
static inline double uni(uint64_t*s){ return (draw(s)>>11)*0x1p-53; }
static double normal(uint64_t*s){ double u=uni(s)+1e-300,v=uni(s); return sqrt(-2*log(u))*cos(6.283185307179586*v); }
static void seedr(uint64_t*s,uint64_t k){ for(int i=0;i<4;i++){ k+=0x9E3779B97F4A7C15ull; uint64_t z=k; z=(z^(z>>30))*0xBF58476D1CE4E5B9ull; z=(z^(z>>27))*0x94D049BB133111EBull; s[i]=z^(z>>31); } }
static inline double mul(double A[N][N],const double*x,double*q){ double r=0; for(int i=0;i<N;i++){ double t=0; const double*p=A[i]; for(int j=0;j<N;j++) t+=p[j]*x[j]; q[i]=t; r+=t*x[i]; } return r; }
static inline void add(double A[N][N],const double*u,double g,const double*w){ for(int i=0;i<N;i++){ double t=g*u[i]; double*a=A[i]; for(int j=0;j<N;j++) a[j]+=t*w[j]; } }
static unsigned EARS=0xF;                      /* which ears are open */
static double RATE=.01;
static int SPREAD=1;                           /* 0: what an ear corrects stays in that ear's own direction (the old way) */
static double HISSR=0, UNREST=.1, FLOOR=1e-3;  /* variance of an ear's hiss; how much of the last mistakes is taken for its own state being wrong; the least unrest */
static double A2[N][N];
static void drift(Loop*restrict L,double g,double q)      /* U <- (gW) U (gW)' + q */
{ for(int i=0;i<N;i++){ double*restrict o=A2[i]; memset(o,0,sizeof(double)*N); for(int l=0;l<N;l++){ double w=L->W[i][l]*g; const double*restrict u=L->U[l]; for(int j=0;j<N;j++) o[j]+=w*u[j]; } }
  for(int i=0;i<N;i++){ const double*restrict p=A2[i]; for(int j=0;j<=i;j++){ double t=0; const double*restrict w=L->W[j]; for(int l=0;l<N;l++) t+=p[l]*w[l]; L->U[i][j]=L->U[j][i]=t*g; } L->U[i][i]+=q; } }
static double look(Loop*restrict L,const Law*k,const double*restrict s,int learn,double*restrict said)
{
    double a[N],n=0,wrong=0;
    for(int i=0;i<N;i++){ double t=0; const double*w=L->W[i]; for(int j=0;j<N;j++) t+=w[j]*L->x[j]; a[i]=t; n+=t*t; }
    double g=sqrt((1+k->e/k->soft)/(1+n/N/k->soft)); n*=g*g; for(int i=0;i<N;i++) a[i]*=g;
    if(said) for(int m=0;m<M;m++){ double t=0; for(int j=0;j<N;j++) t+=L->C[m][j]*a[j]; said[m]=t; }
    if(s){
        double v[N]={0};
        double b[N]; memcpy(b,a,sizeof b); int open=0;
        for(int m=0;m<M;m++) if(EARS>>m&1){ double t=s[m]; const double*c=L->C[m]; for(int j=0;j<N;j++) t-=c[j]*a[j]; wrong+=t*t; open++; for(int j=0;j<N;j++) v[j]+=c[j]*t; }
        if(SPREAD==2){
            double f[N]; mul(L->W,L->z,f); double yy=0,ff=0,yf=0; for(int m=0;m<M;m++) if(EARS>>m&1){ const double*c=L->C[m]; double t=s[m],h=0; for(int j=0;j<N;j++){ t-=c[j]*a[j]; h+=c[j]*f[j]; } h*=g; yy+=t*t; ff+=h*h; yf+=t*h; }
            if(RATE>0&&ff>1e-24&&yy>1e-24){ L->R*=exp(-RATE*yf/sqrt(yy*ff)); if(L->R<1e-6) L->R=1e-6; if(L->R>1e4) L->R=1e4; }
            drift(L,g,1);
            for(int m=0;m<M;m++) if(EARS>>m&1){ const double*c=L->C[m]; double z[N],d=L->R,y=s[m]; for(int i=0;i<N;i++){ double t=0; const double*u=L->U[i]; for(int j=0;j<N;j++) t+=u[j]*c[j]; z[i]=t; d+=c[i]*t; y-=c[i]*b[i]; }
                for(int i=0;i<N;i++){ b[i]+=z[i]/d*y; double w=z[i]/d; double*u=L->U[i]; for(int j=0;j<N;j++) u[j]-=w*z[j]; } }
            for(int i=0;i<N;i++) L->z[i]=b[i]-a[i];
        }
        else if(SPREAD){ double now=wrong/open-HISSR; if(now<0) now=0; L->fresh+=(now-L->fresh)*.2; drift(L,g,UNREST*L->fresh+FLOOR*k->e);
            for(int m=0;m<M;m++) if(EARS>>m&1){ const double*c=L->C[m]; double z[N],d=HISSR+1e-9,y=s[m]; for(int i=0;i<N;i++){ double t=0; const double*u=L->U[i]; for(int j=0;j<N;j++) t+=u[j]*c[j]; z[i]=t; d+=c[i]*t; y-=c[i]*b[i]; }
                for(int i=0;i<N;i++){ b[i]+=z[i]/d*y; double w=z[i]/d; double*u=L->U[i]; for(int j=0;j<N;j++) u[j]-=w*z[j]; } } }
        if(learn){
            double q[N],r=mul(L->P,L->x,q);
            if(k->how==0){ double d=k->lam+r,il=1/k->lam; add(L->W,v,1/d,q); for(int i=0;i<N;i++){ double z=q[i]/d,*p=L->P[i]; for(int j=0;j<N;j++) p[j]=(p[j]-z*q[j])*il; } }
            else if(k->how==4){
                double f[N],rf=mul(L->Pf,L->x,f),d=1+r+rf,il=1/k->lamf; add(L->S,v,1/d,q); add(L->P,q,-1/d,q);
                for(int i=0;i<N;i++){ double z=f[i]/d,t=v[i]/d,*p=L->Pf[i],*w=L->W[i]; for(int j=0;j<N;j++){ p[j]=(p[j]-z*f[j])*il; w[j]+=t*(q[j]+f[j]); } }
            } else if(k->how>=6){
                double y[N]={0},f[N],rf=0,slow=1/(k->lam+r),es=0; for(int m=0;m<M;m++) if(EARS>>m&1){ double t=0; const double*c=L->C[m]; for(int i=0;i<N;i++){ if(c[i]==0) continue; double b=0; const double*u=L->S[i]; for(int j=0;j<N;j++) b+=u[j]*L->x[j]; t+=c[i]*b; } t=s[m]-g*t; es+=t*t; for(int j=0;j<N;j++) y[j]+=c[j]*t; }
                if(k->trust!=0){ double T=k->trust>0?k->trust:(L->T>0?L->T:(L->T=1e-2)),h=1/(1+es/M/k->e/T); slow=h/(k->lam+h*r); L->hb+=(h-L->hb)*1e-4;
                    if(k->trust<0){ L->T=T*exp((-k->trust-h)/k->half*4); if(L->T<1e-8) L->T=1e-8; if(L->T>10) L->T=10; } }      /* trust<0: the threshold keeps itself where an experience counts -trust on the average */
                if(k->how==6){ rf=mul(L->Pf,L->x,f); double d=k->lamf+rf,il=1/k->lamf; for(int i=0;i<N;i++){ double z=f[i]/d,*p=L->Pf[i]; for(int j=0;j<N;j++) p[j]=(p[j]-z*f[j])*il; } add(L->W,v,1/d,f); }
                else { double all=r/(1+r); if(all<k->quick) all=k->quick; add(L->W,v,all/(r+1e-300),q); }
                add(L->S,y,slow,q); { double il=1/k->lam; for(int i=0;i<N;i++){ double z=slow*q[i],*p=L->P[i]; for(int j=0;j<N;j++) p[j]=(p[j]-z*q[j])*il; } }
            } else {
                double slow=1/(1+r),all=r*slow; if(all<k->quick) all=k->quick; add(L->S,v,slow,q); add(L->W,v,all/(r+1e-300),q); add(L->P,q,-slow,q);
            }
        }
        if(SPREAD) memcpy(a,b,sizeof b); else for(int i=0;i<N;i++) a[i]+=v[i];
    } else { if(SPREAD==2){ for(int i=0;i<N;i++) if(L->U[i][i]<1e3) L->U[i][i]+=1; memset(L->z,0,sizeof L->z); }
    else if(SPREAD&&L->fresh!=k->e){ memset(L->U,0,sizeof L->U); for(int i=0;i<N;i++) L->U[i][i]=k->e; L->fresh=k->e; }      /* all ears shut: it runs by itself; when one opens it knows nothing of where the world is */
    if(learn){ double t=1-n/(N*k->e); t=1+k->eps*(t<-1?-1:t); double*w=L->W[0],*u=L->S[0]; for(int i=0;i<N*N;i++) w[i]*=t; if(k->how) for(int i=0;i<N*N;i++) u[i]*=t;
        if(k->how&&k->sleep>0){ double q[N],f[N],r=mul(L->P,L->x,q); for(int i=0;i<N;i++){ double t2=0; const double*w2=L->W[i],*u2=L->S[i]; for(int j=0;j<N;j++) t2+=(w2[j]-u2[j])*L->x[j]; f[i]=t2; } add(L->S,f,k->sleep/(r+1e-300),q); }
    } }
    if(learn&&k->how&&++L->n%64==0){ double z=1-pow(.5,64/k->half); double*w=L->W[0],*u=L->S[0]; for(int i=0;i<N*N;i++) w[i]-=z*(w[i]-u[i]); }
    for(int i=0;i<N;i++) L->x[i]=a[i]+k->spark*3.4641016*(uni(L->r)-.5);
    return wrong/M/k->e;
}
static void even(Loop*L){ for(int i=0;i<N;i++) for(int j=0;j<i;j++){ double t=.5*(L->P[i][j]+L->P[j][i]); L->P[i][j]=L->P[j][i]=t; t=.5*(L->Pf[i][j]+L->Pf[j][i]); L->Pf[i][j]=L->Pf[j][i]=t; t=.5*(L->U[i][j]+L->U[j][i]); L->U[i][j]=L->U[j][i]=t; } }
static void born(Loop*L,uint64_t seed,const Law*k)
{
    memset(L,0,sizeof*L); seedr(L->r,seed); double e=k->e,eps=.3/N,w0=N<=32?.2:1/sqrt(N);
    for(int i=0;i<N;i++){ L->x[i]=1e-3*normal(L->r); for(int j=0;j<N;j++) L->W[i][j]=(i==j)+w0*normal(L->r); }
    int T=160*N<6000?6000:160*N;
    for(int t=0;t<T;t++){
        double y[N],q[N]={0};
        for(int i=0;i<N;i++){ double a=0; for(int j=0;j<N;j++) a+=L->W[i][j]*L->x[j]; y[i]=tanh(a)+1e-6*(uni(L->r)-.5); }
        for(int i=0;i<N;i++) for(int j=0;j<N;j++) q[j]+=y[i]*L->W[i][j];
        for(int i=0;i<N;i++) for(int j=0;j<N;j++) L->W[i][j]+=eps*(e*L->W[i][j]-y[i]*q[j]);
        memcpy(L->x,y,sizeof y);
    }
    double f=0; for(int i=0;i<N*N;i++) f+=L->W[0][i]*L->W[0][i]; f=sqrt(N/f); for(int i=0;i<N*N;i++) L->W[0][i]*=f;
    for(int m=0;m<M;m++){ double*c=L->C[m]; for(int j=0;j<N;j++) c[j]=normal(L->r); for(int o=0;o<m;o++){ double t=0; for(int j=0;j<N;j++) t+=c[j]*L->C[o][j]; for(int j=0;j<N;j++) c[j]-=t*L->C[o][j]; }
        double t=0; for(int j=0;j<N;j++) t+=c[j]*c[j]; t=1/sqrt(t); for(int j=0;j<N;j++) c[j]*=t; }
#ifdef TAPE
    memset(L->W,0,sizeof L->W); memset(L->C,0,sizeof L->C); for(int i=0;i<N;i++) L->W[(i+1)%N][i]=1; for(int m=0;m<M;m++) L->C[m][m*(N/M)]=1;
#endif
    L->R=1e-2; for(int i=0;i<N;i++) L->U[i][i]=1;
    memcpy(L->S,L->W,sizeof L->S); for(int i=0;i<N;i++) L->P[i][i]=L->Pf[i][i]=1/(1e-2*N*e);
}
static double level(const Loop*L){ double t=0; for(int i=0;i<N;i++) t+=L->x[i]*L->x[i]; return t/N; }
