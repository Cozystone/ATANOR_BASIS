/* The living loop with one principle and nothing else: correct in proportion to doubt.
   W  what it knows          (wires)
   P  how unsure it is of W  (recursive least squares with forgetting; one speed)
   U  how unsure it is of x, of where it is right now  (Kalman filter; it is made new at every look, nothing of the past stays in it)
   R  how much its ears hiss, against its own unrest (1).  It keeps itself: if the last correction turns out to have been too small, R falls; too large, R rises
   Taken away against loop3.h: the slow and the quick part, the share of the quick part, its fading time, the threshold of trust.
   Family: dual Kalman filter (Nelson & Stear 1976; Wan & Nelson 1997); innovations must be white (Mehra 1970). */
#include <stdint.h>
#include <math.h>
#include <string.h>
#ifndef N
#define N 64
#endif
#ifndef M
#define M 4
#endif
typedef struct { double W[N][N], P[N][N], U[N][N], C[M][N], x[N], z[N], R; uint64_t r[4], n; } Loop;
typedef struct { double lam, eps, e, spark, rate; int whole; double drift; } Law;      /* drift>0: doubt about the wires grows by a little at every heard look (a Kalman filter for wires that may wander), instead of being multiplied */
static const Law LAW = { 1-6e-5, 1e-3, .25, 1e-3, .01, 0, 0 };
static inline uint64_t rol(uint64_t v,int k){ return (v<<k)|(v>>(64-k)); }
static inline uint64_t draw(uint64_t*s){ uint64_t a=s[0]+s[3],t=s[1]<<17; s[2]^=s[0]; s[3]^=s[1]; s[1]^=s[2]; s[0]^=s[3]; s[2]^=t; s[3]=rol(s[3],45); return a; }
static inline double uni(uint64_t*s){ return (draw(s)>>11)*0x1p-53; }
static double normal(uint64_t*s){ double u=uni(s)+1e-300,v=uni(s); return sqrt(-2*log(u))*cos(6.283185307179586*v); }
static void seedr(uint64_t*s,uint64_t k){ for(int i=0;i<4;i++){ k+=0x9E3779B97F4A7C15ull; uint64_t z=k; z=(z^(z>>30))*0xBF58476D1CE4E5B9ull; z=(z^(z>>27))*0x94D049BB133111EBull; s[i]=z^(z>>31); } }
static inline double mul(double A[N][N],const double*restrict x,double*restrict q){ double r=0; for(int i=0;i<N;i++){ double t=0; const double*p=A[i]; for(int j=0;j<N;j++) t+=p[j]*x[j]; q[i]=t; r+=t*x[i]; } return r; }
#define ALL ((1u<<M)-1)
/* s: what the ears hear ; open: which ears are open ; learn ; said: what it expected to hear */
static double look(Loop*restrict L,const Law*k,const double*restrict s,unsigned open,int learn,double*restrict said)
{
    double a[N],n=0,wrong=0; mul(L->W,L->x,a); for(int i=0;i<N;i++) n+=a[i]*a[i];
    double g=sqrt((1+k->e)/(1+n/N)); n*=g*g; for(int i=0;i<N;i++) a[i]*=g;
    if(said) for(int m=0;m<M;m++){ double t=0; for(int j=0;j<N;j++) t+=L->C[m][j]*a[j]; said[m]=t; }
    if(open){
        static _Thread_local double A[N][N]; double b[N],v[N]={0};
        for(int i=0;i<N;i++){ double*restrict o=A[i]; memset(o,0,sizeof(double)*N); for(int l=0;l<N;l++){ double w=L->W[i][l]*g; const double*restrict u=L->U[l]; for(int j=0;j<N;j++) o[j]+=w*u[j]; } }
        for(int i=0;i<N;i++){ const double*restrict p=A[i]; for(int j=0;j<=i;j++){ double t=0; const double*restrict w=L->W[j]; for(int l=0;l<N;l++) t+=p[l]*w[l]; L->U[i][j]=L->U[j][i]=t*g; } L->U[i][i]+=1; }
        double f[N]; mul(L->W,L->z,f); double yy=0,ff=0,yf=0;                                  /* f: what the last correction has done to what it expects now */
        memcpy(b,a,sizeof b);
        for(int m=0;m<M;m++) if(open>>m&1){ const double*c=L->C[m]; double t=s[m],h=0; for(int j=0;j<N;j++){ t-=c[j]*a[j]; h+=c[j]*f[j]; } h*=g; wrong+=t*t; yy+=t*t; ff+=h*h; yf+=t*h; for(int j=0;j<N;j++) v[j]+=c[j]*t; }
        if(k->rate>0&&ff>1e-24&&yy>1e-24){ L->R*=exp(-k->rate*yf/sqrt(yy*ff)); if(L->R<1e-6) L->R=1e-6; if(L->R>1e4) L->R=1e4; }
        for(int m=0;m<M;m++) if(open>>m&1){ const double*c=L->C[m]; double z[N],d=L->R,y=s[m]; for(int i=0;i<N;i++){ double t=0; const double*u=L->U[i]; for(int j=0;j<N;j++) t+=u[j]*c[j]; z[i]=t; d+=c[i]*t; y-=c[i]*b[i]; }
            for(int i=0;i<N;i++){ double w=z[i]/d; b[i]+=w*y; double*u=L->U[i]; for(int j=0;j<N;j++) u[j]-=w*z[j]; } }
        for(int i=0;i<N;i++) L->z[i]=b[i]-a[i];
        if(learn){ double q[N],r=mul(L->P,L->x,q),d=k->lam+r,il=1/k->lam; const double*e=k->whole?L->z:v;
            for(int i=0;i<N;i++){ double t=e[i]/d,z=q[i]/d,*w=L->W[i],*p=L->P[i]; for(int j=0;j<N;j++){ w[j]+=t*q[j]; p[j]=(p[j]-z*q[j])*il; } p[i]+=k->drift; } }
        memcpy(a,b,sizeof b);
    } else { for(int i=0;i<N;i++) if(L->U[i][i]<1e3) L->U[i][i]+=1; memset(L->z,0,sizeof L->z);          /* nothing heard: less and less sure of where the world is */
        if(learn){ double t=1-n/(N*k->e); t=1+k->eps*(t<-1?-1:t); double*w=L->W[0]; for(int i=0;i<N*N;i++) w[i]*=t; } }
    for(int i=0;i<N;i++) L->x[i]=a[i]+k->spark*3.4641016*(uni(L->r)-.5);
    return wrong/M/k->e;
}
static void even(Loop*L){ for(int i=0;i<N;i++) for(int j=0;j<i;j++){ double t=.5*(L->P[i][j]+L->P[j][i]); L->P[i][j]=L->P[j][i]=t; t=.5*(L->U[i][j]+L->U[j][i]); L->U[i][j]=L->U[j][i]=t; } }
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
    for(int i=0;i<N;i++){ L->P[i][i]=1/(1e-2*N*e); L->U[i][i]=1; } L->R=1e-2;
}
static double level(const Loop*L){ double t=0; for(int i=0;i<N;i++) t+=L->x[i]*L->x[i]; return t/N; }
