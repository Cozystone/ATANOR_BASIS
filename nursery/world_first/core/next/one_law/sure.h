/* THE ONE SHAFT.  All there is : x (64 cells), W (its wires), C (where its ten senses touch the cells).
   Ten senses : four ears (what sounds) and six limbs (what they just did, felt a tenth as loud as a note).

     foretell   p = W x                                            Ce p = the sound it expects,  Cl p = the movement it expects of its own limbs
     act        a = Cl p / .1  (never more than 1.5 strong)  + .35 tremble                              the limbs do what is foretold of them
     world      s = world(a)
     live       y = (s, .1 a),  v = C'(y - C p) :   W <- W + .1 v x' / |x|^2   and   x <- p + v         learning and stepping are one movement, made of what was heard AND done
     the only line of the kind "when - then" :  where nothing sounds (|s| < .5) nothing has happened : no live.

   At birth W is a random turning, and the part of it that speaks of the limbs is taken out : a newborn expects nothing of its limbs, it only trembles.
   Taken away against ringc.h : the hand table D with its Q, A, X, the slow copy S, the sureness P, the governor T, the turns, the catch, the waiting, the cut .98, the inner spark, the birth run. */
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <math.h>
#ifndef N
#define N 64
#endif
#define EARS 4
#define L 6
#define M (EARS+L)
typedef struct { double W[N][N], C[M][N], x[N], P[N][N]; uint64_t r[4]; } Being;
static double lam=1,floor_=0;                                                                      /* lam : how fast the sureness is lost ; floor_ : the least part of the way it still goes */
#define LAWKEYS lam=key(argc,v,"lam",1); floor_=key(argc,v,"floor",0);
typedef struct { double gain,feel,strong,tremble,whisper; } Body;
static Body B={ .1,.1,1.5,.35,.5 };
/* chance */
static inline uint64_t rol(uint64_t v,int k){ return (v<<k)|(v>>(64-k)); }
static inline uint64_t draw(uint64_t*s){ uint64_t a=s[0]+s[3],t=s[1]<<17; s[2]^=s[0]; s[3]^=s[1]; s[1]^=s[2]; s[0]^=s[3]; s[2]^=t; s[3]=rol(s[3],45); return a; }
static inline double uni(uint64_t*s){ return (draw(s)>>11)*0x1p-53; }
static double normal(uint64_t*s){ double u=uni(s)+1e-300,v=uni(s); return sqrt(-2*log(u))*cos(6.283185307179586*v); }
static void seedr(uint64_t*s,uint64_t k){ for(int i=0;i<4;i++){ k+=0x9E3779B97F4A7C15ull; uint64_t z=k; z=(z^(z>>30))*0xBF58476D1CE4E5B9ull; z=(z^(z>>27))*0x94D049BB133111EBull; s[i]=z^(z>>31); } }
static inline double dot(const double*a,const double*b){ double t=0; for(int j=0;j<N;j++) t+=a[j]*b[j]; return t; }
static void turning(double*A,int rows,uint64_t*r){ for(int i=0;i<rows;i++){ double*w=A+i*N; for(int j=0;j<N;j++) w[j]=normal(r); for(int o=0;o<i;o++){ double t=dot(w,A+o*N); for(int j=0;j<N;j++) w[j]-=t*A[o*N+j]; } double t=1/sqrt(dot(w,w)); for(int j=0;j<N;j++) w[j]*=t; } }

static void born(Being*b,uint64_t seed)
{
    memset(b,0,sizeof*b); seedr(b->r,seed^0xBE11); uint64_t r[4]; seedr(r,seed^0xB187); turning(b->W[0],N,r); turning(b->C[0],M,r);
#ifdef TAPE                                                                                        /* the mindless rival : a tape inside (the last six looks, heard and done), everything else the same */
    memset(b->W,0,sizeof b->W); memset(b->C,0,sizeof b->C); for(int i=0;i<N;i++) b->W[(i+1)%N][i]=1; for(int m=0;m<M;m++) b->C[m][m*(N/M)]=1;
#endif
    for(int i=0;i<N;i++) b->P[i][i]=10;
    for(int m=EARS;m<M;m++){ const double*c=b->C[m]; double q[N]={0}; for(int i=0;i<N;i++) for(int j=0;j<N;j++) q[j]+=c[i]*b->W[i][j]; for(int i=0;i<N;i++) for(int j=0;j<N;j++) b->W[i][j]-=c[i]*q[j]; }
}
static void foretell(const Being*b,double*p,double*f,double*d){ for(int i=0;i<N;i++) p[i]=dot(b->W[i],b->x); for(int m=0;m<EARS;m++) f[m]=dot(b->C[m],p); for(int l=0;l<L;l++) d[l]=dot(b->C[EARS+l],p)/B.feel; }
static void act(Being*b,const double*d,double*a){ double q=0; for(int l=0;l<L;l++) q+=d[l]*d[l]; q=q>B.strong*B.strong?B.strong/sqrt(q):1; for(int l=0;l<L;l++) a[l]=q*d[l]+B.tremble*normal(b->r); }
static int live(Being*b,const double*p,const double*s,const double*a,int learn)
{
    double q=0,v[N]={0}; for(int m=0;m<EARS;m++) q+=s[m]*s[m];
    if(q<B.whisper*B.whisper) return 0;                                                            /* no sound, no look */
    for(int m=0;m<M;m++){ const double*c=b->C[m]; const double t=(m<EARS?s[m]:B.feel*a[m-EARS])-dot(c,p); for(int j=0;j<N;j++) v[j]+=c[j]*t; }
    if(learn){ double u[N],z=0; for(int i=0;i<N;i++){ u[i]=dot(b->P[i],b->x); z+=u[i]*b->x[i]; } double all=z/(lam+z); if(all<floor_) all=floor_; const double g=all/(z+1e-300); for(int i=0;i<N;i++) for(int j=0;j<N;j++) b->W[i][j]+=g*v[i]*u[j]; const double y=1/(lam+z); for(int i=0;i<N;i++) for(int j=0;j<N;j++) b->P[i][j]=(b->P[i][j]-y*u[i]*u[j])/lam; if(lam<1) for(int i=0;i<N;i++) for(int j=0;j<i;j++) b->P[i][j]=b->P[j][i]=.5*(b->P[i][j]+b->P[j][i]); }
    for(int j=0;j<N;j++) b->x[j]=p[j]+v[j]; return 1;
}
