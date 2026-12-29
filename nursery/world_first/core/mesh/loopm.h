/* The living loop, one law, for a life in which some senses are open and others shut.
   Same law as loop4.h (two speeds in every wire, sureness only where the slow part was right).  New here: every sense has its own lid.
       foresee : p = T(W x)
       take    : x = p + sum over OPEN senses c (s - c p) + tremble ; only open senses teach
       all shut: x = p + tremble ; the whole of W one step toward the set level
   The way back for a body: wire(L, from, to) = c_to' W c_from  : how much sense `from`, felt now, foretells sense `to` at the next look. */
#include <stdint.h>
#include <math.h>
#include <string.h>
#ifndef N
#define N 64
#endif
#ifndef M
#define M 7
#endif
typedef struct { double W[N][N], S[N][N], P[N][N], C[M][N], x[N], f[N]; uint64_t r[4], n; } Loop;      /* f: how much each cell has worked lately (tiredness) */
typedef struct { double lam, eps, e, soft, spark, half, quick, trust; } Law;
static const Law LAW = { 1-1e-5, 1e-3, .25, 1., 1e-3, 1e4, .05, 1e-4 };
static inline uint64_t rol(uint64_t v,int k){ return (v<<k)|(v>>(64-k)); }
static inline uint64_t draw(uint64_t*s){ uint64_t a=s[0]+s[3],t=s[1]<<17; s[2]^=s[0]; s[3]^=s[1]; s[1]^=s[2]; s[0]^=s[3]; s[2]^=t; s[3]=rol(s[3],45); return a; }
static inline double uni(uint64_t*s){ return (draw(s)>>11)*0x1p-53; }
static double normal(uint64_t*s){ double u=uni(s)+1e-300,v=uni(s); return sqrt(-2*log(u))*cos(6.283185307179586*v); }
static void seedr(uint64_t*s,uint64_t k){ for(int i=0;i<4;i++){ k+=0x9E3779B97F4A7C15ull; uint64_t z=k; z=(z^(z>>30))*0xBF58476D1CE4E5B9ull; z=(z^(z>>27))*0x94D049BB133111EBull; s[i]=z^(z>>31); } }
static inline double mul(double A[N][N],const double*x,double*q){ double r=0; for(int i=0;i<N;i++){ double t=0; const double*p=A[i]; for(int j=0;j<N;j++) t+=p[j]*x[j]; q[i]=t; r+=t*x[i]; } return r; }
static inline void add(double A[N][N],const double*u,double g,const double*w){ for(int i=0;i<N;i++){ double t=g*u[i]; double*a=A[i]; for(int j=0;j<N;j++) a[j]+=t*w[j]; } }
static inline double dot(const double*a,const double*b){ double t=0; for(int j=0;j<N;j++) t+=a[j]*b[j]; return t; }
static double TIRE=0, REST_T=60;      /* a tired cell speaks more softly: its voice is divided by 1 + TIRE * (its own power of the last REST_T looks / the set level) */
static int BEND=0; static double SLOPE=1,REST0=.5; static double RESTB[N];      /* 0: straight cells (the living loop); 1: every cell squashes round its own resting point */
static double foresee(const Loop*restrict L,const Law*k,double*restrict a,double*n1)
{   double n=0; for(int i=0;i<N;i++){ double t=0; const double*w=L->W[i]; for(int j=0;j<N;j++) t+=w[j]*L->x[j]; a[i]=t; n+=t*t; }
    double g=sqrt((1+k->e/k->soft)/(1+n/N/k->soft)); *n1=n*g*g; for(int i=0;i<N;i++) a[i]*=g; if(BEND){ for(int i=0;i<N;i++) a[i]=(tanh(SLOPE*a[i]+RESTB[i])-tanh(RESTB[i]))/SLOPE; } return g; }
/* open: bit m set = sense m is open */
static double take(Loop*restrict L,const Law*k,double*restrict a,double g,double n,const double*restrict s,unsigned open,int learn)
{
    double wrong=0; int c0=0;
    if(open){
        double v[N]={0}; for(int m=0;m<M;m++) if(open>>m&1){ const double*c=L->C[m]; double t=s[m]-dot(c,a); wrong+=t*t; c0++; for(int j=0;j<N;j++) v[j]+=c[j]*t; }
        if(learn){
            double q[N],r=mul(L->P,L->x,q),y[N]={0},Sx[N],es=0; mul(L->S,L->x,Sx);
            for(int m=0;m<M;m++) if(open>>m&1){ const double*c=L->C[m]; double t=s[m]-g*dot(c,Sx); es+=t*t; for(int j=0;j<N;j++) y[j]+=c[j]*t; }
            double h=k->trust>0?1/(1+es/c0/k->e/k->trust):1,slow=h/(k->lam+h*r),all=r/(1+r),il=1/k->lam; if(all<k->quick) all=k->quick;
            add(L->W,v,all/(r+1e-300),q); add(L->S,y,slow,q); for(int i=0;i<N;i++){ double z=slow*q[i],*p=L->P[i]; for(int j=0;j<N;j++) p[j]=(p[j]-z*q[j])*il; }
        }
        for(int i=0;i<N;i++) a[i]+=v[i];
    } else if(learn){ double t=1-n/(N*k->e); t=1+k->eps*(t<-1?-1:t); double*w=L->W[0],*u=L->S[0]; for(int i=0;i<N*N;i++) w[i]*=t; for(int i=0;i<N*N;i++) u[i]*=t; }
    if(learn&&++L->n%64==0){ double z=1-pow(.5,64/k->half); double*w=L->W[0],*u=L->S[0]; for(int i=0;i<N*N;i++) w[i]-=z*(w[i]-u[i]); }
    for(int i=0;i<N;i++) L->x[i]=a[i]+k->spark*3.4641016*(uni(L->r)-.5);
    if(TIRE>0) for(int i=0;i<N;i++){ L->f[i]+=(L->x[i]*L->x[i]-L->f[i])/REST_T; L->x[i]*=(1+TIRE)/(1+TIRE*L->f[i]/k->e); }
    return c0?wrong/c0/k->e:0;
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
    for(int m=0;m<M;m++){ double*c=L->C[m]; for(int j=0;j<N;j++) c[j]=normal(L->r); for(int o=0;o<m;o++){ double t=dot(c,L->C[o]); for(int j=0;j<N;j++) c[j]-=t*L->C[o][j]; } double t=1/sqrt(dot(c,c)); for(int j=0;j<N;j++) c[j]*=t; }
#ifdef TAPE                                                                                      /* the mindless rival: a plain delay line inside, everything else the same */
    memset(L->W,0,sizeof L->W); memset(L->C,0,sizeof L->C); for(int i=0;i<N;i++) L->W[(i+1)%N][i]=1; for(int m=0;m<M;m++) L->C[m][m*(N/M)]=1;
#endif
    memcpy(L->S,L->W,sizeof L->S); for(int i=0;i<N;i++) L->P[i][i]=1/(1e-2*N*e);
}
static double level(const Loop*L){ return dot(L->x,L->x)/N; }
