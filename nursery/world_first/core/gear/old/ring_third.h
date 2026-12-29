/* The ring.  The loop that lived a year (loop5.h, its law untouched), with its short cut taken out.
   Before : what it foretold went straight back in, so it could go round by itself without the world (idling).
   Now    : while awake the only way from one thought to the next leads through hand, world and ear.
       1  f = what the inside foretells to be heard next                               (as before)
       2  the hand strikes f : a = D+ f + a small fidget, never beyond its strength    (D = the learnt teeth: which movement makes which sound, and how much later)
       3  the world answers in its own time                                            (the being is never told how)
       4  q = s - D a = what is not its own.  While that is more than a whisper it is somebody else's turn: the hand rests, the inside listens and learns.
          In its own turn the same leftover q cuts the teeth.
       5  the escapement : a tooth passes only if something came back (h = what was heard less its own twitch : more than a whisper, or as quiet as it was foretold to be); otherwise the inside stands still where it is.
          A slow or heavy world is waited for: the next strike only when the last has come back, the same tooth until the sound no longer gets nearer.
       6  if it passes, the inside takes what was HEARD, never what it foretold
   No part has a motor or a clock of its own.  The only power is the old level keeper, and it works only when a tooth passes.
   Asleep (lids shut) the short cut is joined again: the old loop, unchanged. */
#include <stdio.h>
#include <stdlib.h>
#ifndef M
#define M 4
#endif
#include "../loop5.h"
#ifndef L
#define L 6
#endif
#define TAU 6.283185307179586
#ifndef LAGS
#define LAGS 8                                                                                    /* how long after a movement its sound may still come: 8 looks, one second */
#endif
#define LT (L*LAGS)
typedef struct { Loop l; double D[M][LT],Q[LT][LT],A[LT],X[LT],nz,O,near; int mine,due,lag,weak; uint64_t r[4]; } Being;   /* A, X = its last movements and fidgets, newest first */
typedef struct { double tremble,theta,ridge,wear,strong; int sign; } Hand;
static const Hand HAND={ .03,.1,1e-3,1e-4,2.,1 };
/* the world the hand is in: bells B ; late = looks until a movement sounds ; heavy = share of its old swing an arm keeps ; hiss = noise.  The being is told none of it */
typedef struct { double B[M][L],v[LAGS+1][L],heavy,hiss; int late; uint64_t r[4]; } World;
enum { OK=0, HELD=1, MEMORY=2, TEETH=4, DUMB=8, EAR=16, SHORTCUT=32 };                         /* the cuts: DUMB = the toy taken away ; SHORTCUT = the old loop */
static void solveM(double A[M][M+1]){ for(int i=0;i<M;i++){ int p=i; for(int j=i+1;j<M;j++) if(fabs(A[j][i])>fabs(A[p][i])) p=j; for(int k=0;k<=M;k++){ double t=A[i][k]; A[i][k]=A[p][k]; A[p][k]=t; } double d=1/A[i][i]; for(int k=i;k<=M;k++) A[i][k]*=d; for(int j=0;j<M;j++) if(j!=i){ double z=A[j][i]; for(int k=i;k<=M;k++) A[j][k]-=z*A[i][k]; } } }
static void ring_born(Being*b,uint64_t seed,const Law*k){ memset(b,0,sizeof*b); born(&b->l,seed,k); seedr(b->r,seed^0xBE11); for(int i=0;i<LT;i++) b->Q[i][i]=1e2; b->nz=1e-3; b->mine=1; b->near=1e9; }
static void act(World*W,const double*a,int cut,double*own){ double v[L]; for(int l=0;l<L;l++) v[l]=(cut&HELD)?0:W->heavy*W->v[0][l]+(1-W->heavy)*a[l]; memmove(W->v[1],W->v[0],LAGS*sizeof W->v[0]); memcpy(W->v[0],v,sizeof v); for(int m=0;m<M;m++){ double t=0; if(!(cut&DUMB)) for(int l=0;l<L;l++) t+=W->B[m][l]*W->v[W->late][l]; own[m]=t; } }
/* one look. others = what others sing now or 0. heard, own, fore, move : for the onlooker only. returns 1 if the tooth passed */
static int look(Being*b,const Law*k,const Hand*w,World*W,const double*others,int cut,int learn,double*heard,double*own,double*fore,double*move)
{
    if(cut&MEMORY) memset(b->l.W,0,sizeof b->l.W);
    double p[N],n,g=foresee(&b->l,k,p,&n),f[M],ff=0,Me=M*k->e; for(int m=0;m<M;m++){ f[m]=dot(b->l.C[m],p); ff+=f[m]*f[m]; if(fore) fore[m]=f[m]; }
    if(cut&SHORTCUT){ take(&b->l,k,p,g,n,0,0,0); return 1; }
    /* the hand: in its turn, and if nothing is on its way, it strikes what is still lacking of f, for the moment when a strike is heard */
    memmove(b->A+L,b->A,(LT-L)*sizeof(double)); memmove(b->X+L,b->X,(LT-L)*sizeof(double)); double*a=b->A,*xi=b->X; for(int l=0;l<L;l++) a[l]=xi[l]=0;
    if(b->mine&&b->due<0){
        double e[LAGS],top=0; for(int t=0;t<LAGS;t++){ e[t]=0; for(int m=0;m<M;m++) for(int l=0;l<L;l++) e[t]+=b->D[m][t*L+l]*b->D[m][t*L+l]; if(e[t]>top) top=e[t]; } int d=0; while(e[d]<.25*top) d++; b->lag=b->due=d;
        double A[M][M+1],aa=0; for(int i=0;i<M;i++){ const double*Di=b->D[i]+d*L; for(int j=0;j<M;j++){ const double*Dj=b->D[j]+d*L; double t=0; for(int l=0;l<L;l++) t+=Di[l]*Dj[l]; A[i][j]=t+(i==j)*w->ridge; } double tail=0; for(int t=d+1;t<LAGS;t++) for(int l=0;l<L;l++) tail+=b->D[i][t*L+l]*b->A[(t-d)*L+l]; A[i][M]=f[i]-tail; } solveM(A);
        for(int l=0;l<L;l++){ double t=0; for(int i=0;i<M;i++) t+=b->D[i][d*L+l]*A[i][M]; a[l]=(cut&TEETH)?0:t*w->sign; aa+=a[l]*a[l]; } b->weak=aa>w->strong*w->strong; if(b->weak) for(int l=0;l<L;l++) a[l]*=w->strong/sqrt(aa);
    }
    for(int l=0;l<L;l++){ xi[l]=w->tremble*normal(b->r); a[l]+=xi[l]; if(cut&HELD) a[l]=xi[l]=0; if(move) move[l]=a[l]; }
    /* the world */
    double s[M],o[M]; act(W,a,cut,o); for(int m=0;m<M;m++){ if(own) own[m]=o[m]; s[m]=o[m]+(others?others[m]:0)+(W->hiss>0?W->hiss*normal(W->r):0); if(cut&EAR) s[m]=0; if(heard) heard[m]=s[m]; }
    /* mine or not mine */
    double q[M],h[M],oo=0,hh=0,ss=0,ne=0; for(int m=0;m<M;m++){ double t=0,v=0; const double*Dm=b->D[m]; for(int l=0;l<LT;l++){ t+=Dm[l]*b->A[l]; v+=Dm[l]*b->X[l]; } q[m]=s[m]-t; h[m]=s[m]-v; oo+=q[m]*q[m]; hh+=h[m]*h[m]; ss+=s[m]*s[m]; ne+=(h[m]-f[m])*(h[m]-f[m]); }
    int mine=b->mine; if(mine&&learn){ double z[LT],d=0; for(int i=0;i<LT;i++){ double t=0; for(int j=0;j<LT;j++) t+=b->Q[i][j]*b->A[j]; z[i]=t; d+=t*b->A[i]; } double y=1/(b->nz+oo/M+d); for(int m=0;m<M;m++) for(int l=0;l<LT;l++) b->D[m][l]+=q[m]*z[l]*y;
        for(int i=0;i<LT;i++) for(int j=0;j<LT;j++) b->Q[i][j]-=z[i]*z[j]*y; for(int i=0;i<LT;i++) if(b->Q[i][i]<1e2) b->Q[i][i]+=w->wear; b->nz+=.02*(oo/M+1e-6-b->nz); }
    b->O+=.3*(oo-b->O); b->mine=b->O<w->theta*Me;
    /* the escapement */
    int back=(ss<hh?ss:hh)>=w->theta*(ff<Me?ff:Me);
    if(mine){ if(b->due>0){ b->due--; if(!b->mine) b->due=-1; return 0; } b->due=-1;                    /* its strike is still on the way */
        if(!back) return 0;                                                                         /* nothing came: stand still, strike again */
        if(b->weak&&ne>w->theta*w->theta*ff&&ne<.8*b->near){ b->near=ne; return 0; }                             /* its strength was not enough, but it is nearer than before: go on with the same tooth */
        b->near=1e9; }
    else { b->due=-1; b->near=1e9; if(!back) return 0; }
    take(&b->l,k,p,g,n,h,(1u<<M)-1,learn&&!mine); return 1;
}
/* tunes of three tones, as in the year */
typedef struct { double f[3],c[3][M],s[3][M]; } Tune;
static Tune fresh(uint64_t*r){ Tune q; double p=0; for(int j=0;j<3;j++){ q.f[j]=TAU*exp(log(1/24.)+uni(r)*(log(1/5.)-log(1/24.))); for(int m=0;m<M;m++){ q.c[j][m]=normal(r); q.s[j][m]=normal(r); p+=q.c[j][m]*q.c[j][m]+q.s[j][m]*q.s[j][m]; } }
    p=.5/sqrt(p/(2*M)); for(int j=0;j<3;j++) for(int m=0;m<M;m++){ q.c[j][m]*=p; q.s[j][m]*=p; } return q; }
static void sing(const Tune*q,double t,double*s){ for(int m=0;m<M;m++) s[m]=0; for(int j=0;j<3;j++){ double a=cos(q->f[j]*t),b=sin(q->f[j]*t); for(int m=0;m<M;m++) s[m]+=q->c[j][m]*a+q->s[j][m]*b; } }
/* the toys: four limbs hang on bells, each with its own chord, some light and some heavy; the other limbs hang on nothing */
static void bells(World*W,uint64_t*r){ memset(W,0,sizeof*W); double(*B)[L]=W->B; seedr(W->r,draw(r)); double q[M][M]; for(int i=0;i<M;i++){ for(int j=0;j<M;j++) q[i][j]=normal(r); for(int o=0;o<i;o++){ double t=0; for(int j=0;j<M;j++) t+=q[i][j]*q[o][j]; for(int j=0;j<M;j++) q[i][j]-=t*q[o][j]; } double t=0; for(int j=0;j<M;j++) t+=q[i][j]*q[i][j]; t=1/sqrt(t); for(int j=0;j<M;j++) q[i][j]*=t; }
    int to[L]; for(int l=0;l<L;l++) to[l]=l; for(int l=L-1;l>0;l--){ int o=(int)(uni(r)*(l+1)); int t=to[l]; to[l]=to[o]; to[o]=t; } for(int m=0;m<M;m++) for(int l=0;l<L;l++) B[m][l]=0; for(int i=0;i<M;i++){ double w=.6+uni(r); for(int m=0;m<M;m++) B[m][to[i]]=w*q[i][m]; } }
