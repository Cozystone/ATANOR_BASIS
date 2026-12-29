/* The howl (12-29; first drawing 15:09 Korea ; 15:55 frozen and read by both watchers ; this form 16:33).
   Time goes on inside only as far as something is heard.  In a quiet room the only sound is that of its own hand:
   hold the hand (or take the toy, or stop the ear) and the inside stands where it is ; let go and it goes on from there.

     p    = T(W x)                        the old law, unchanged ;  f = C p : what it foretells it will hear ;  s : what is heard
     G    = |s|4/(|s|4+(KAPPA|f|2)2)      lived time, 0..1 : a half when what is heard is a fifth as loud as the foretold.  Neither whose sound it is nor whether it is right
     walk = c (p - C'f) + C's             the foretold is taken out of the ear's place, the heard put in ;  c <= 1 as large as it can be with |c (p - C'f)| <= RHO |x|
     x'   = x + G (walk - x)

     so, whatever the wires are,          |x'|2 <= (1-G) |x|2 + G (RHO2 |x|2 + |s|2)       (*)      (the two parts of the walk are at right angles ; a square is convex)
     hence                                |x| never above the larger of where it began and 5.03 times the loudest it has heard (the spark apart)
     and where nothing is heard           x' = x : nothing moves, nothing is learnt, nothing is forgotten.

     whose sound is it :  q = s - D a's (what its own strokes do not explain) ,  u = |q|2/(|q|2+|D a's|2+w2) : how much of it is not mine
     the inside learns                    by G u2       (the old two-speed law ; the quick part sinks into the slow by lived time too)
     the hand makes true what is foretold by (1-u)2     (D : its own table of what its strokes bring, all told)
     the table learns                     by G (1-u)    and its certainty wears only while it strikes and something else comes back

   No turns, no catch, no waiting to be counted.  Asleep: the old loop, unchanged (it runs by itself then).
   Earlier forms, old/ : howl_1555.h (faded with its hand but kept walking while it faded), howl_walks_1621.h, howl_fades_1627.h. */
#include <stdio.h>
#include <stdlib.h>
#ifndef M
#define M 4
#endif
#include "../../loop5.h"
static int RANDF=0,NOCUT=0,GONE=0; static double cutc=1,want=0;   /* RANDF = the hand plays chance sounds, the inside is not asked ; NOCUT = the line that cuts the inside down (c) is left out ; cutc = the last c ; want = how many times its own size the inside would have had without the cut */
#ifndef L
#define L 6
#endif
#define TAU 6.283185307179586
#ifndef LAGS
#define LAGS 8
#endif
#define LT (L*LAGS)
#ifndef RHO
#define RHO .98                                   /* fading a look */
#endif
#ifndef WEAR
#define WEAR 1e-4
#endif
#ifndef FID
#define FID .01
#endif
#define LIMIT(y,ss,ff) ((1-heardas(ss,ff))*(y)+heardas(ss,ff)*(RHO*RHO*(y)+(ss)))      /* (*) : prove.c looks at it */
#define STAND 1.
#ifndef KAPPA
#define KAPPA .04
#endif
typedef struct { Loop l; double D[M][LT],Q[LT][LT],A[LT],mineness; int mine,wait,still; double O; uint64_t r[4]; } Being;      /* O : time lived since the quick part last sank ; mine, wait, still : unused here, kept so that the ring's exams compile */
typedef struct { double tremble,theta,ridge,wear,strong; int sign; } Hand;
#ifndef WHISPER
#define WHISPER .2                                /* below this a sound says little */
#endif
static const Hand HAND={ FID,WHISPER,1e-3,WEAR,2.,1 };
typedef struct { double B[M][L],v[LAGS+1][L],heavy,hiss,uneven,pend[M]; int late; uint64_t r[4]; } World;
enum { OK=0, HELD=1, MEMORY=2, TEETH=4, DUMB=8, EAR=16, SHORTCUT=32 };
#define SECOND
static void solveM(double A[M][M+1]){ for(int i=0;i<M;i++){ int p=i; for(int j=i+1;j<M;j++) if(fabs(A[j][i])>fabs(A[p][i])) p=j; for(int k=0;k<=M;k++){ double t=A[i][k]; A[i][k]=A[p][k]; A[p][k]=t; } double d=1/A[i][i]; for(int k=i;k<=M;k++) A[i][k]*=d; for(int j=0;j<M;j++) if(j!=i){ double z=A[j][i]; for(int k=i;k<=M;k++) A[j][k]-=z*A[i][k]; } } }
static void ring_born(Being*b,uint64_t seed,const Law*k){ memset(b,0,sizeof*b); born(&b->l,seed,k); seedr(b->r,seed^0xBE11); for(int i=0;i<LT;i++) b->Q[i][i]=1e2; b->mineness=1; b->mine=1; b->wait=-1; b->still=LAGS; }
static void act(World*W,const double*a,int cut,double*own){ double v[L]; for(int l=0;l<L;l++) v[l]=(cut&HELD)?0:W->heavy*W->v[0][l]+(1-W->heavy)*a[l]; memmove(W->v[1],W->v[0],LAGS*sizeof W->v[0]); memcpy(W->v[0],v,sizeof v); for(int m=0;m<M;m++){ double t=0; if(!(cut&DUMB)) for(int l=0;l<L;l++) t+=W->B[m][l]*W->v[W->late][l]; own[m]=t; }
    if(W->uneven>0){ int later=uni(W->r)<W->uneven; for(int m=0;m<M;m++){ double t=W->pend[m]; if(later) W->pend[m]=own[m]; else { t+=own[m]; W->pend[m]=0; } own[m]=t; } } }
/* p = T(W x) , f = C p ; returns T ; *y = |x|2 */
static double ahead(const Loop*b,const Law*k,const double*x,double*p,double*f,double*y)
{   double n=0; *y=0; for(int i=0;i<N;i++){ p[i]=dot(b->W[i],x); n+=p[i]*p[i]; *y+=x[i]*x[i]; } const double g=sqrt((1+k->e/k->soft)/(1+n/N/k->soft)); for(int i=0;i<N;i++) p[i]*=g; for(int m=0;m<M;m++) f[m]=dot(b->C[m],p); return g; }
/* G : lived time */
static inline double heardas(double ss,double ff){ const double b=KAPPA*ff; return ss*ss/(ss*ss+b*b+1e-300); }
#define SURE heardas(1.,1.)
/* p -> x + G ( c (p - C'f) + C's - x ) */
static void hear(const Loop*b,const double*x,double*p,const double*f,double y,const double*s,double G)
{   double z=0,c=1; for(int m=0;m<M;m++) for(int j=0;j<N;j++) p[j]-=b->C[m][j]*f[m]; for(int i=0;i<N;i++) z+=p[i]*p[i]; want=sqrt(z/(y+1e-300)); if(!NOCUT&&z>RHO*RHO*y) c=RHO*sqrt(y/z); cutc=c; for(int i=0;i<N;i++) p[i]=(1-G)*x[i]+G*c*p[i]; for(int m=0;m<M;m++) for(int j=0;j<N;j++) p[j]+=b->C[m][j]*G*s[m]; }
/* the old two-speed learning, weighted by u = how much of what is heard now is not its own */
static void learnt(Loop*b,const Law*k,double g,const double*f,const double*s,double u)
{   double q[N],r=mul(b->P,b->x,q),Sx[N],v[N]={0},y[N]={0},es=0; mul(b->S,b->x,Sx); for(int m=0;m<M;m++){ const double*c=b->C[m]; double e=s[m]-f[m],t=s[m]-g*dot(c,Sx); es+=t*t; for(int j=0;j<N;j++){ v[j]+=c[j]*e; y[j]+=c[j]*t; } }
    double h=u*(k->trust>0?1/(1+es/M/k->e/k->trust):1),slow=h/(k->lam+h*r),all=r/(1+r),il=1+u*(1/k->lam-1); if(all<k->quick) all=k->quick; all*=u;
    add(b->W,v,all/(r+1e-300),q); add(b->S,y,slow,q); for(int i=0;i<N;i++){ double z=slow*q[i],*p=b->P[i]; for(int j=0;j<N;j++) p[j]=(p[j]-z*q[j])*il; } }
static int look(Being*b,const Law*k,const Hand*w,World*W,const double*others,int cut,int learn,double*heard,double*own,double*fore,double*move)
{
    if(cut&MEMORY) memset(b->l.W,0,sizeof b->l.W);
    double in[N],f[M],y0; const double w2=w->theta*w->theta,g=ahead(&b->l,k,b->l.x,in,f,&y0); if(fore) memcpy(fore,f,sizeof f);
    if(cut&SHORTCUT){ hear(&b->l,b->l.x,in,f,y0,f,SURE); memcpy(b->l.x,in,sizeof in); return 1; }                      /* in fancy: what it foretells is put straight into its ear.  An exam only, never lived */
    /* the hand: such strokes that the foretold is heard, as far as the sound out there is its own.  Its sound may come d looks late: it foretells d looks further.  */
    memmove(b->A+L,b->A,(LT-L)*sizeof(double)); double*a=b->A;
    {   double e[LAGS],top=0; for(int t=0;t<LAGS;t++){ e[t]=0; for(int m=0;m<M;m++) for(int l=0;l<L;l++) e[t]+=b->D[m][t*L+l]*b->D[m][t*L+l]; if(e[t]>top) top=e[t]; } int d=0; while(e[d]<.25*top) d++;
        double x[N],x0[N],i2[N],h[M],y1=y0; memcpy(x0,b->l.x,sizeof x0); memcpy(h,f,sizeof h); memcpy(i2,in,sizeof i2); for(int t=0;t<d;t++){ memcpy(x,i2,sizeof x); hear(&b->l,x0,x,h,y1,h,SURE); memcpy(x0,x,sizeof x0); ahead(&b->l,k,x,i2,h,&y1); }
        const double part=b->mineness*b->mineness; if(RANDF) for(int m=0;m<M;m++) h[m]=.35*normal(b->r);
        double A[M][M+1],E[M][L],aa=0; for(int i=0;i<M;i++) for(int l=0;l<L;l++){ double t=0; for(int j=0;j<LAGS;j++) t+=b->D[i][j*L+l]; E[i][l]=t; }          /* what one stroke brings, all told */
        for(int i=0;i<M;i++){ for(int j=0;j<M;j++){ double t=0; for(int l=0;l<L;l++) t+=E[i][l]*E[j][l]; A[i][j]=t+(i==j)*w->ridge; } A[i][M]=part*h[i]; } solveM(A);
        for(int l=0;l<L;l++){ double t=0; for(int i=0;i<M;i++) t+=E[i][l]*A[i][M]; a[l]=(cut&TEETH)?0:t*w->sign; aa+=a[l]*a[l]; }
        if(aa>w->strong*w->strong) for(int l=0;l<L;l++) a[l]*=w->strong/sqrt(aa); }
    for(int l=0;l<L;l++){ a[l]+=w->tremble*normal(b->r); if(cut&HELD) a[l]=0; if(move) move[l]=a[l]; }
    /* the world, and the ear */
    double s[M],o[M]; act(W,a,cut,o); for(int m=0;m<M;m++){ if(own) own[m]=o[m]; s[m]=o[m]+(others?others[m]:0)+(W->hiss>0?W->hiss*normal(W->r):0); if(cut&EAR) s[m]=0; if(heard) heard[m]=s[m]; }
    /* whose sound is it? */
    double q[M],oo=0,yy=0,ss=0,use=0,z[LT],d=0; for(int m=0;m<M;m++){ double t=0; for(int l=0;l<LT;l++) t+=b->D[m][l]*b->A[l]; q[m]=s[m]-t; oo+=q[m]*q[m]; yy+=t*t; ss+=s[m]*s[m]; }
    for(int i=0;i<LT;i++){ double t=0; for(int j=0;j<LT;j++) t+=b->Q[i][j]*b->A[j]; z[i]=t; d+=t*b->A[i]; use+=b->A[i]*b->A[i]; }
    const double u=oo/(oo+yy+w2); b->mineness=1-u;
    double ff=0; for(int m=0;m<M;m++) ff+=f[m]*f[m]; const double G=heardas(ss,ff);
    if(learn){
        const double rest=(1e-6+2*oo/M/(1-u))/(G+1e-12)+d; for(int m=0;m<M;m++) for(int l=0;l<LT;l++) b->D[m][l]+=q[m]*z[l]/rest; for(int i=0;i<LT;i++) for(int j=0;j<LT;j++) b->Q[i][j]-=z[i]*z[j]/rest; for(int i=0;i<LT;i++) if(b->Q[i][i]<1e2) b->Q[i][i]+=G*w->wear*use*u;
        learnt(&b->l,k,g,f,s,G*u*u);
        b->O+=G; if(++b->l.n%64==0){ double z1=1-pow(.5,b->O/k->half); b->O=0; double *W0=b->l.W[0],*S0=b->l.S[0]; for(int i=0;i<N*N;i++) W0[i]-=z1*(W0[i]-S0[i]); } if(b->l.n%512==0) even(&b->l);
    }
    hear(&b->l,b->l.x,in,f,y0,s,G); for(int i=0;i<N;i++) b->l.x[i]=in[i]+G*k->spark*3.4641016*(uni(b->l.r)-.5);
    return G>=.5;                              /* for the exams only: did it go on (their clock runs by its own steps, as it did for the ring) */
}
typedef struct { double f[3],c[3][M],s[3][M]; } Tune;
static Tune fresh(uint64_t*r){ Tune q; double p=0; for(int j=0;j<3;j++){ q.f[j]=TAU*exp(log(1/24.)+uni(r)*(log(1/5.)-log(1/24.))); for(int m=0;m<M;m++){ q.c[j][m]=normal(r); q.s[j][m]=normal(r); p+=q.c[j][m]*q.c[j][m]+q.s[j][m]*q.s[j][m]; } }
    p=.5/sqrt(p/(2*M)); for(int j=0;j<3;j++) for(int m=0;m<M;m++){ q.c[j][m]*=p; q.s[j][m]*=p; } return q; }
static void sing(const Tune*q,double t,double*s){ for(int m=0;m<M;m++) s[m]=0; for(int j=0;j<3;j++){ double a=cos(q->f[j]*t),b=sin(q->f[j]*t); for(int m=0;m<M;m++) s[m]+=q->c[j][m]*a+q->s[j][m]*b; } }
static void bells(World*W,uint64_t*r){ memset(W,0,sizeof*W); double(*B)[L]=W->B; seedr(W->r,draw(r)); double q[M][M]; for(int i=0;i<M;i++){ for(int j=0;j<M;j++) q[i][j]=normal(r); for(int o=0;o<i;o++){ double t=0; for(int j=0;j<M;j++) t+=q[i][j]*q[o][j]; for(int j=0;j<M;j++) q[i][j]-=t*q[o][j]; } double t=0; for(int j=0;j<M;j++) t+=q[i][j]*q[i][j]; t=1/sqrt(t); for(int j=0;j<M;j++) q[i][j]*=t; }
    int to[L]; for(int l=0;l<L;l++) to[l]=l; for(int l=L-1;l>0;l--){ int o=(int)(uni(r)*(l+1)); int t=to[l]; to[l]=to[o]; to[o]=t; } for(int m=0;m<M;m++) for(int l=0;l<L;l++) B[m][l]=0; for(int i=0;i<M;i++){ double w=.6+uni(r); for(int m=0;m<M;m++) B[m][to[i]]=w*q[i][m]; } }
