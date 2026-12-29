/* The living loop, whole.  N cells, M senses, two tables of wires (what follows what; how sure of it), nothing else.
   p = T(W x)                              what it is about to do or hear, by itself        T: soft, on the size of the whole
   ear open :  x = p + C'(s - C p)         what is really heard sets it right
               k = P x_old / (lam + x_old' P x_old) ;  W += (x - p) k' ;  P = (P - k (P x_old)') / lam       corrected much where strange, little where sure
   ear shut :  x = p ;  W *= 1 + eps (1 - |p|^2/(N e))                                                      runs on at its own level
   and always a slight tremble on x.
   Before birth the wires are grown by the bare core:  x = tanh(W x) ;  W += (.3/N) (e I - x x') W            (after Magnasco, Piro & Cecchi 2009) */
#include <stdint.h>
#include <math.h>
#include <string.h>
#ifndef N
#define N 64
#endif
#ifndef M
#define M 4
#endif
typedef struct { double W[N][N], P[N][N], C[M][N], x[N]; uint64_t r[4]; } Loop;
typedef struct { double lam, eps, e, soft, spark, open; int how; } Law;                                      /* open: how much a surprise loosens the wires, and (how) where: 0 nowhere, 1 only along the direction it happened in, 2 everywhere, 3 along the bare state */
static const Law LAW = { 1-1e-6, 1e-3, .25, 1., 1e-3, 0., 0 };
static inline uint64_t rol(uint64_t v,int k){ return (v<<k)|(v>>(64-k)); }
static inline uint64_t draw(uint64_t*s){ uint64_t a=s[0]+s[3],t=s[1]<<17; s[2]^=s[0]; s[3]^=s[1]; s[1]^=s[2]; s[0]^=s[3]; s[2]^=t; s[3]=rol(s[3],45); return a; }   /* xoshiro256+ (Blackman & Vigna) */
static inline double uni(uint64_t*s){ return (draw(s)>>11)*0x1p-53; }
static double normal(uint64_t*s){ double u=uni(s)+1e-300,v=uni(s); return sqrt(-2*log(u))*cos(6.283185307179586*v); }
static void seedr(uint64_t*s,uint64_t k){ for(int i=0;i<4;i++){ k+=0x9E3779B97F4A7C15ull; uint64_t z=k; z=(z^(z>>30))*0xBF58476D1CE4E5B9ull; z=(z^(z>>27))*0x94D049BB133111EBull; s[i]=z^(z>>31); } }
static double look(Loop*restrict L,const Law*k,const double*restrict s,int learn,double*restrict said)
{
    double a[N],n=0,wrong=0;
    for(int i=0;i<N;i++){ double t=0; const double*w=L->W[i]; for(int j=0;j<N;j++) t+=w[j]*L->x[j]; a[i]=t; n+=t*t; }
    double g=sqrt((1+k->e/k->soft)/(1+n/N/k->soft)); n*=g*g; for(int i=0;i<N;i++) a[i]*=g;
    if(said) for(int m=0;m<M;m++){ double t=0; for(int j=0;j<N;j++) t+=L->C[m][j]*a[j]; said[m]=t; }
    if(s){
        double v[N]={0};
        for(int m=0;m<M;m++){ double t=s[m]; const double*c=L->C[m]; for(int j=0;j<N;j++) t-=c[j]*a[j]; wrong+=t*t; for(int j=0;j<N;j++) v[j]+=c[j]*t; }
        if(learn){
            double q[N],r=0,u=k->open*wrong/M/k->e; for(int i=0;i<N;i++){ double t=0; const double*p=L->P[i]; for(int j=0;j<N;j++) t+=p[j]*L->x[j]; q[i]=t; r+=t*L->x[i]; }
            if(k->how==1){                                                                                  /* loosen along q = P x by (1+u), then learn: both in one stroke */
                double r1=r*(1+u),g=(1+u)/(1+r1),c=u/(r+1e-300)-(1+u)*g;
                for(int i=0;i<N;i++){ double t=v[i]*g,z=c*q[i]; double*w=L->W[i],*p=L->P[i]; for(int j=0;j<N;j++) w[j]+=t*q[j]; for(int j=0;j<N;j++) p[j]+=z*q[j]; }
            } else {
                if(k->how==3){ double n2=0; for(int j=0;j<N;j++) n2+=L->x[j]*L->x[j]; double z=u/(n2*n2); for(int i=0;i<N;i++){ double*p=L->P[i],t=z*L->x[i]; for(int j=0;j<N;j++) p[j]+=t*L->x[j]; q[i]+=t*n2; } r+=z*n2*n2; }
                double lam=k->how==2?1/(1+u):k->lam,d=lam+r,il=1/lam;
                for(int i=0;i<N;i++){ double t=v[i]/d,z=q[i]/d; double*w=L->W[i],*p=L->P[i]; for(int j=0;j<N;j++) w[j]+=t*q[j]; for(int j=0;j<N;j++) p[j]=(p[j]-z*q[j])*il; }
            }
        }
        for(int i=0;i<N;i++) a[i]+=v[i];
    } else if(learn){ double t=1-n/(N*k->e); t=1+k->eps*(t<-1?-1:t); double*w=L->W[0]; for(int i=0;i<N*N;i++) w[i]*=t; }
    for(int i=0;i<N;i++) L->x[i]=a[i]+k->spark*3.4641016*(uni(L->r)-.5);
    return wrong/M/k->e;
}
static void even(Loop*L){ for(int i=0;i<N;i++) for(int j=0;j<i;j++){ double t=.5*(L->P[i][j]+L->P[j][i]); L->P[i][j]=L->P[j][i]=t; } }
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
#ifdef TAPE                                                                                                /* the mindless rival: what was heard is only shifted along */
    memset(L->W,0,sizeof L->W); memset(L->C,0,sizeof L->C); for(int i=0;i<N;i++) L->W[(i+1)%N][i]=1; for(int m=0;m<M;m++) L->C[m][m*(N/M)]=1;
#endif
    for(int i=0;i<N;i++) L->P[i][i]=1/(1e-2*N*e);
}
static double level(const Loop*L){ double t=0; for(int i=0;i<N;i++) t+=L->x[i]*L->x[i]; return t/N; }
