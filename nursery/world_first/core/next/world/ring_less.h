/* ringc.h with its when-then lines behind switches, to see which of them this room makes needless.  No switch: ringc.h unchanged. */
/* The ring with one line more (12-29, 17:07 Korea).  This is ring.h (the form of 14:42) and nothing else but line 5b, which comes from the howl (howl.h, its line c).
   Why : left alone for an hour in a quiet room, the ring of 14:42 idled in 18 births of 48 : the hand had all but stopped, the inside went on.  The howl was drawn to close that hole and opened others (it goes on in a hiss with the hand held).
         A doubter (watcher na, 17:01) put the howl's cutting line into the old ring and found the hole closed.  So the detour was not needed.
   The loop that lived a year (loop5.h, its law untouched), with its short cut taken out.
   Before : what it foretold went straight back in, so awake and alone it went round by itself, without hand, world or ear (idling).
   Now    : in its own turn the only way from one thought to the next leads through hand, world and ear.
     1 foretell : f = what the inside expects to hear next                                                                                        (as before)
     2 strike   : the hand strikes f, a = D+ f, with a small fidget, never beyond its strength.  D = the learnt teeth: which movement makes which sound, and how much later.
     3 answer   : the world answers when and how it likes.  The being is told nothing about it.
     4 catch    : a tooth passes only if what is heard is, for the greater part, the sound of this very stroke : |r|2 > 2 |r - e|2
                  r = what is heard, less the ringing of older strokes and the fidgets ; e = the loudest this stroke can sound by the teeth, whenever that is.
                  hand held, or the strike left out : e = 0, and |r|2 > 2 |r|2 is never true.   Ear stopped, or the toy away in a silent room : nothing heard : never.
                  These are identities : no loudness, no hiss, no state of the wires or of the teeth can make such a tooth pass.
                  No answer : everything inside stands still where it is.  After 8 looks the hand strikes again.
     5 take in  : when a tooth passes, the inside takes what was HEARD, never what it foretold.
     5b cut     : in its own turn, whatever part of the step no sound has renewed may be at most .98 as large as the inside was.  Hence, whatever the wires, in its own turn
                  |x'|2 <= .98^2 |x|2 + |heard|2 (and x' = x when no tooth passes) : when the hand dies down so does the inside.  In somebody else's turn the old law's own end holds : |x'|2 <= 1.25*64 + |heard|2.
     6 others   : what is heard and is not its own (s - D a), as a running mean.  More than a whisper : somebody else's turn : the hand rests, the inside goes with the singer, also through a short rest in the song.
     7 learn    : in somebody else's turn, once the hand has been still for 8 looks so that no sound can be its own, the inside learns.
                  In its own turn the hand learns (the teeth) ; the inside learns nothing new, only its quick part settles toward its slow part, tooth by tooth.
   The only power is the old gain, and it works only when a tooth passes.  Asleep (lids shut) the short cut is joined again : the old loop, unchanged. */
#define SECOND
#include <stdio.h>
#include <stdlib.h>
#ifndef M
#define M 4
#endif
#include "../../loop5.h"
#ifndef L
#define L 6
#endif
#define TAU 6.283185307179586
#ifndef LAGS
#define LAGS 8                                                                                    /* how long after a movement its sound may still come: 8 looks, one second */
#endif
#define LT (L*LAGS)
#ifndef RHO
#define RHO .98
#endif
static double EARS[M]={1,1,1,1};   /* a body may be deaf on some of its ears (1 = hears) */ static int WISHON=0; static double WISH[M];                                                       /* RIVALS ONLY (this copy): who tells the hand what to strike */
static double took=-1; static int myturn=1;                                                       /* for the onlooker : how loud (squared) what was just taken in was ; -1 = no step ; whose turn it was */
#define LIMIT(y,ss,ff) (took<0?(y):(myturn?RHO*RHO*(y):N*(k.soft+k.e))+took)
#define STAND 1.
typedef struct { Loop l; double D[M][LT],Q[LT][LT],A[LT],X[LT],nz,O; int mine,wait,still; uint64_t r[4]; } Being;   /* A, X = its last movements and fidgets, newest first ; wait = looks since the strike whose answer is awaited, -1 = none ; still = looks since its last strike */
typedef struct { double tremble,theta,ridge,wear,strong; int sign; } Hand;
static const Hand HAND={ .03,.1,1e-3,1e-5,2.,1 };                                       /* fidget, whisper, ridge, wear of the teeth, strength, sign */
/* the world the hand is in: bells B ; late = looks until a movement sounds ; heavy = share of its old swing an arm keeps ; hiss = noise ; uneven = share of looks whose sound comes one look later, by lot.  The being is told none of it */
typedef struct { double B[M][L],v[LAGS+1][L],heavy,hiss,uneven,pend[M]; int late; uint64_t r[4]; } World;
enum { OK=0, HELD=1, MEMORY=2, TEETH=4, DUMB=8, EAR=16, SHORTCUT=32 };                         /* the cuts: DUMB = the toy taken away ; SHORTCUT = the old loop */
static void solveM(double A[M][M+1]){ for(int i=0;i<M;i++){ int p=i; for(int j=i+1;j<M;j++) if(fabs(A[j][i])>fabs(A[p][i])) p=j; for(int k=0;k<=M;k++){ double t=A[i][k]; A[i][k]=A[p][k]; A[p][k]=t; } double d=1/A[i][i]; for(int k=i;k<=M;k++) A[i][k]*=d; for(int j=0;j<M;j++) if(j!=i){ double z=A[j][i]; for(int k=i;k<=M;k++) A[j][k]-=z*A[i][k]; } } }
static void ring_born(Being*b,uint64_t seed,const Law*k){ memset(b,0,sizeof*b); born(&b->l,seed,k); seedr(b->r,seed^0xBE11); for(int i=0;i<LT;i++) b->Q[i][i]=1e2; b->nz=1e-3; b->mine=1; b->wait=-1; }
static void act(World*W,const double*a,int cut,double*own){ double v[L]; for(int l=0;l<L;l++) v[l]=(cut&HELD)?0:W->heavy*W->v[0][l]+(1-W->heavy)*a[l]; memmove(W->v[1],W->v[0],LAGS*sizeof W->v[0]); memcpy(W->v[0],v,sizeof v); for(int m=0;m<M;m++){ double t=0; if(!(cut&DUMB)) for(int l=0;l<L;l++) t+=W->B[m][l]*W->v[W->late][l]; own[m]=t; }
    if(W->uneven>0){ int later=uni(W->r)<W->uneven; for(int m=0;m<M;m++){ double t=W->pend[m]; if(later) W->pend[m]=own[m]; else { t+=own[m]; W->pend[m]=0; } own[m]=t; } } }
/* one look. others = what others sing now or 0. heard, own, fore, move : for the onlooker only. returns 1 if the tooth passed */
static int look(Being*b,const Law*k,const Hand*w,World*W,const double*others,int cut,int learn,double*heard,double*own,double*fore,double*move)
{
    if(cut&MEMORY) memset(b->l.W,0,sizeof b->l.W);
    double p[N],n,g=foresee(&b->l,k,p,&n),f[M],ff=0,Me=M*k->e; for(int m=0;m<M;m++){ f[m]=dot(b->l.C[m],p); ff+=f[m]*f[m]; if(fore) fore[m]=f[m]; }
    if(cut&SHORTCUT){ take(&b->l,k,p,g,n,0,0,0); took=0; myturn=0; return 1; }
    /* the hand: in its turn, and if no answer is awaited, it strikes what is still lacking of f, for the moment when a strike is heard */
    memmove(b->A+L,b->A,(LT-L)*sizeof(double)); memmove(b->X+L,b->X,(LT-L)*sizeof(double)); double*a=b->A,*xi=b->X; for(int l=0;l<L;l++) a[l]=xi[l]=0;
    if(b->still<LAGS) b->still++;
#ifndef NOAGAIN
    if(b->wait>=0&&++b->wait>=LAGS) b->wait=-1;
#else
    if(b->wait>=0&&b->wait<LAGS-1) ++b->wait;
#endif

#ifdef NOREST
    if(b->wait<0){ b->wait=b->still=0;
#else
    if(b->mine&&b->wait<0){ b->wait=b->still=0;
#endif

        double e[LAGS],top=0; for(int t=0;t<LAGS;t++){ e[t]=0; for(int m=0;m<M;m++) for(int l=0;l<L;l++) e[t]+=b->D[m][t*L+l]*b->D[m][t*L+l]; if(e[t]>top) top=e[t]; } int d=0; while(e[d]<.25*top) d++;
        double A[M][M+1],aa=0; for(int i=0;i<M;i++){ const double*Di=b->D[i]+d*L; for(int j=0;j<M;j++){ const double*Dj=b->D[j]+d*L; double t=0; for(int l=0;l<L;l++) t+=Di[l]*Dj[l]; A[i][j]=t+(i==j)*w->ridge; } double tail=0; for(int t=d+1;t<LAGS;t++) for(int l=0;l<L;l++) tail+=b->D[i][t*L+l]*b->A[(t-d)*L+l]; A[i][M]=(WISHON==2?WISH[i]:f[i])-tail; } solveM(A);
        for(int l=0;l<L;l++){ double t=0; for(int i=0;i<M;i++) t+=b->D[i][d*L+l]*A[i][M]; a[l]=(cut&TEETH)?0:t*w->sign; aa+=a[l]*a[l]; } if(aa>w->strong*w->strong) for(int l=0;l<L;l++) a[l]*=w->strong/sqrt(aa);
    }
    if(WISHON==1&&b->mine&&b->wait==0){ for(int l=0;l<L;l++) a[l]=.35*sqrt(M/(double)L)*normal(b->r); }
    const int mine=b->mine; for(int l=0;l<L;l++){ xi[l]=mine?w->tremble*normal(b->r):0; a[l]+=xi[l]; if(cut&HELD) a[l]=xi[l]=0; if(move) move[l]=a[l]; }
    /* the world */
    double s[M],o[M]; act(W,a,cut,o); for(int m=0;m<M;m++){ if(own) own[m]=o[m]; s[m]=o[m]+(others?others[m]:0)+(W->hiss>0?W->hiss*normal(W->r):0); if(cut&EAR) s[m]=0; s[m]*=EARS[m]; if(heard) heard[m]=s[m]; }
    /* what is not its own, and what is left without the fidgets */
    double q[M],h[M],oo=0,ss=0; for(int m=0;m<M;m++){ double t=0,v=0; const double*Dm=b->D[m]; for(int l=0;l<LT;l++){ t+=Dm[l]*b->A[l]; v+=Dm[l]*b->X[l]; } q[m]=s[m]-t; h[m]=s[m]-v; oo+=q[m]*q[m]; ss+=s[m]*s[m]; }
    /* the catch: is this the sound of its last stroke? */
    int back=0; if(mine){ double c[L],e[M]={0},top=0,rr=0,miss=0; const double*A=b->A+b->wait*L,*X=b->X+b->wait*L; for(int l=0;l<L;l++) c[l]=A[l]-X[l];
        for(int t=0;t<LAGS;t++){ double z[M],y=0; for(int m=0;m<M;m++){ z[m]=0; for(int l=0;l<L;l++) z[m]+=b->D[m][t*L+l]*c[l]; y+=z[m]*z[m]; } if(y>top){ top=y; memcpy(e,z,sizeof e); } }
        for(int m=0;m<M;m++){ double v=q[m]; for(int l=0;l<L;l++) v+=b->D[m][b->wait*L+l]*c[l]; rr+=v*v; miss+=(v-e[m])*(v-e[m]); } back=ss>0&&rr>2*miss; }
    else back=ss>=w->theta*(ff<Me?ff:Me);
    /* whose turn is it?  Somebody else can only be something heard */
    b->O+=.3*((oo<ss?oo:ss)-b->O); b->mine=b->O<w->theta*Me;
    /* who learns? */
    
#ifdef NOSTILL
    const int world=!mine;
#else
    const int world=b->still>=LAGS;
#endif

    if(mine&&learn&&ss>0){ double z[LT],d=0; for(int i=0;i<LT;i++){ double t=0; for(int j=0;j<LT;j++) t+=b->Q[i][j]*b->A[j]; z[i]=t; d+=t*b->A[i]; } double y=1/(b->nz+oo/M+d);
        for(int m=0;m<M;m++) for(int l=0;l<LT;l++) b->D[m][l]+=q[m]*z[l]*y; for(int i=0;i<LT;i++) for(int j=0;j<LT;j++) b->Q[i][j]-=z[i]*z[j]*y; for(int i=0;i<LT;i++) if(b->Q[i][i]<1e2) b->Q[i][i]+=w->wear;
        if(b->mine) b->nz+=.02*(oo/M+1e-6-b->nz); }                                                   /* the hiss of the room: what is left over while nobody sings */
    if(!back&&!world){ took=-1; return 0; }                                                        /* no answer: everything inside stands still */
    /* a tooth passes.  Somebody else sings: the inside learns.  Its own turn, or a short rest in the song: it learns nothing new, its quick part settles toward its slow part, as it did in the old loop's quiet.
       (The old quiet also drew the size of all wires toward the set level.  In its own turn that ran away: a hand at the end of its strength brings back less than was foretold, the keeper turns the wires up, and so on.) */
    double walk[N],y0=0,z0=0; memcpy(walk,p,sizeof walk); if(back) for(int m=0;m<M;m++) for(int j=0;j<N;j++) walk[j]-=b->l.C[m][j]*f[m]; for(int j=0;j<N;j++){ y0+=b->l.x[j]*b->l.x[j]; z0+=walk[j]*walk[j]; }
    
#ifdef NOCUT
    const double c=1;
#else
    const double c=mine&&z0>RHO*RHO*y0?RHO*sqrt(y0/z0):1;
#endif
                                          /* 5b */
    const int other=back&&world; take(&b->l,k,p,g,n,back?h:0,back?(1u<<M)-1:0,learn&&other); if(back) b->wait=-1;
    if(c<1) for(int j=0;j<N;j++) b->l.x[j]+=(c-1)*walk[j]; took=0; myturn=mine; if(back) for(int m=0;m<M;m++) took+=h[m]*h[m];
#ifndef NOSETTLE
    if(learn&&!other&&++b->l.n%64==0){ double z=1-pow(.5,64/k->half),*W0=b->l.W[0],*S0=b->l.S[0]; for(int i=0;i<N*N;i++) W0[i]-=z*(W0[i]-S0[i]); }
#endif

    if(learn&&b->l.n%512==0) even(&b->l); return 1;
}
/* tunes of three tones, as in the year */
typedef struct { double f[3],c[3][M],s[3][M]; } Tune;
static Tune fresh(uint64_t*r){ Tune q; double p=0; for(int j=0;j<3;j++){ q.f[j]=TAU*exp(log(1/24.)+uni(r)*(log(1/5.)-log(1/24.))); for(int m=0;m<M;m++){ q.c[j][m]=normal(r); q.s[j][m]=normal(r); p+=q.c[j][m]*q.c[j][m]+q.s[j][m]*q.s[j][m]; } }
    p=.5/sqrt(p/(2*M)); for(int j=0;j<3;j++) for(int m=0;m<M;m++){ q.c[j][m]*=p; q.s[j][m]*=p; } return q; }
static void sing(const Tune*q,double t,double*s){ for(int m=0;m<M;m++) s[m]=0; for(int j=0;j<3;j++){ double a=cos(q->f[j]*t),b=sin(q->f[j]*t); for(int m=0;m<M;m++) s[m]+=q->c[j][m]*a+q->s[j][m]*b; } }
/* the toys: four limbs hang on bells, each with its own chord, some light and some heavy; the other limbs hang on nothing */
static void bells(World*W,uint64_t*r){ memset(W,0,sizeof*W); double(*B)[L]=W->B; seedr(W->r,draw(r)); double q[M][M]; for(int i=0;i<M;i++){ for(int j=0;j<M;j++) q[i][j]=normal(r); for(int o=0;o<i;o++){ double t=0; for(int j=0;j<M;j++) t+=q[i][j]*q[o][j]; for(int j=0;j<M;j++) q[i][j]-=t*q[o][j]; } double t=0; for(int j=0;j<M;j++) t+=q[i][j]*q[i][j]; t=1/sqrt(t); for(int j=0;j<M;j++) q[i][j]*=t; }
    int to[L]; for(int l=0;l<L;l++) to[l]=l; for(int l=L-1;l>0;l--){ int o=(int)(uni(r)*(l+1)); int t=to[l]; to[l]=to[o]; to[o]=t; } for(int m=0;m<M;m++) for(int l=0;l<L;l++) B[m][l]=0; for(int i=0;i<M;i++){ double w=.6+uni(r); for(int m=0;m<M;m++) B[m][to[i]]=w*q[i][m]; } }
