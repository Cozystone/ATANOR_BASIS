/* The howl, third drawing (12-29, 15:35 Korea), after the doubter found that the ring's inside can go round while its hand hardly moves.
   A microphone and a loudspeaker howl only through the room: the power is in the loudspeaker alone.  The same here.
     p = T(W x)   the old law ; f = C p , what it foretells it will hear
     fading       : what is inside may only fade: p' = p made no larger than RHO of what the inside held.
     hand         : makes true what is foretold and still lacking (what others already sing is not lacking).
     x' = p' + G C'(heard - C p') , G = |heard|2/(|heard|2+whisper2) : silence tells nothing, sound overrules.
   So |x'|2 <= RHO2 |x|2 + |heard|2, whatever the wires are.
   Whatever goes on inside is paid for by sound: its own, by way of hand, world and ear, or somebody else's.
   No catch, no turns, no waiting, no counting.  Asleep: the old loop, unchanged. */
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
#define LAGS 8
#endif
#define LT (L*LAGS)
#ifndef RHO
#define RHO .98
#endif
#ifndef VOICE
#define VOICE .08                                 /* the level at which its power neither grows nor falls */
#endif
#ifndef STEEP
#define STEEP .32                                 /* how firmly its voice is brought back to that level */
#endif
#ifndef MEAN
#define MEAN 1.
#endif
typedef struct { Loop l; double D[M][LT],Q[LT][LT],A[LT],X[LT],nz,qf,ff,theirs,mineown; int mine,wait,still; double O; uint64_t r[4]; } Being;     /* qf, ff: running means of (others' sound . foretold) and |foretold|2 : their ratio is how much of the foretold others already sing */
typedef struct { double tremble,theta,ridge,wear,strong; int sign; } Hand;
#ifndef WEAR
#define WEAR 1e-5
#endif
static const Hand HAND={ .03,.1,1e-3,WEAR,2.,1 };
typedef struct { double B[M][L],v[LAGS+1][L],heavy,hiss,uneven,pend[M]; int late; uint64_t r[4]; } World;
enum { OK=0, HELD=1, MEMORY=2, TEETH=4, DUMB=8, EAR=16, SHORTCUT=32 };
#define SECOND
static void solveM(double A[M][M+1]){ for(int i=0;i<M;i++){ int p=i; for(int j=i+1;j<M;j++) if(fabs(A[j][i])>fabs(A[p][i])) p=j; for(int k=0;k<=M;k++){ double t=A[i][k]; A[i][k]=A[p][k]; A[p][k]=t; } double d=1/A[i][i]; for(int k=i;k<=M;k++) A[i][k]*=d; for(int j=0;j<M;j++) if(j!=i){ double z=A[j][i]; for(int k=i;k<=M;k++) A[j][k]-=z*A[i][k]; } } }
static void ring_born(Being*b,uint64_t seed,const Law*k){ memset(b,0,sizeof*b); born(&b->l,seed,k); seedr(b->r,seed^0xBE11); for(int i=0;i<LT;i++) b->Q[i][i]=1e2; b->nz=1e-3; b->mine=1; b->wait=-1; b->still=LAGS; }
static void act(World*W,const double*a,int cut,double*own){ double v[L]; for(int l=0;l<L;l++) v[l]=(cut&HELD)?0:W->heavy*W->v[0][l]+(1-W->heavy)*a[l]; memmove(W->v[1],W->v[0],LAGS*sizeof W->v[0]); memcpy(W->v[0],v,sizeof v); for(int m=0;m<M;m++){ double t=0; if(!(cut&DUMB)) for(int l=0;l<L;l++) t+=W->B[m][l]*W->v[W->late][l]; own[m]=t; }
    if(W->uneven>0){ int later=uni(W->r)<W->uneven; for(int m=0;m<M;m++){ double t=W->pend[m]; if(later) W->pend[m]=own[m]; else { t+=own[m]; W->pend[m]=0; } own[m]=t; } } }
/* p = T(W x), faded ; f = what it foretells it will hear (before the fading) ; returns T */
static double ahead(const Loop*b,const Law*k,const double*x,double*p,double*f)
{   double n=0,y=0; for(int i=0;i<N;i++){ p[i]=dot(b->W[i],x); n+=p[i]*p[i]; y+=x[i]*x[i]; } const double g=sqrt((1+VOICE/STEEP)/(1+n/N/STEEP)); for(int m=0;m<M;m++) f[m]=g*dot(b->C[m],p);
    double c=g; if(g*g*n>RHO*RHO*y) c=RHO*sqrt(y/n); for(int i=0;i<N;i++) p[i]*=c; return g; }
static void hear(const Loop*b,double*p,const double*s,double G){ for(int m=0;m<M;m++){ const double t=G*(s[m]-dot(b->C[m],p)); for(int j=0;j<N;j++) p[j]+=b->C[m][j]*t; } }
/* the old two-speed learning, weighted by u = how much of what is heard now is not its own */
static void learnt(Loop*b,const Law*k,double g,const double*f,const double*s,double u)
{   double q[N],r=mul(b->P,b->x,q),Sx[N],v[N]={0},y[N]={0},es=0; mul(b->S,b->x,Sx); for(int m=0;m<M;m++){ const double*c=b->C[m]; double e=s[m]-f[m],t=s[m]-g*dot(c,Sx); es+=t*t; for(int j=0;j<N;j++){ v[j]+=c[j]*e; y[j]+=c[j]*t; } }
    double h=u*(k->trust>0?1/(1+es/M/k->e/k->trust):1),slow=h/(k->lam+h*r),all=r/(1+r),il=1+u*(1/k->lam-1); if(all<k->quick) all=k->quick; all*=u;
    add(b->W,v,all/(r+1e-300),q); add(b->S,y,slow,q); for(int i=0;i<N;i++){ double z=slow*q[i],*p=b->P[i]; for(int j=0;j<N;j++) p[j]=(p[j]-z*q[j])*il; } }
static int look(Being*b,const Law*k,const Hand*w,World*W,const double*others,int cut,int learn,double*heard,double*own,double*fore,double*move)
{
    if(cut&MEMORY) memset(b->l.W,0,sizeof b->l.W);
    double in[N],f[M]; const double g=ahead(&b->l,k,b->l.x,in,f); if(fore) memcpy(fore,f,sizeof f);
    if(cut&SHORTCUT){ hear(&b->l,in,f,1); memcpy(b->l.x,in,sizeof in); return 1; }
    memmove(b->A+L,b->A,(LT-L)*sizeof(double)); memmove(b->X+L,b->X,(LT-L)*sizeof(double)); double*a=b->A,*xi=b->X;
    {   double e[LAGS],top=0; for(int t=0;t<LAGS;t++){ e[t]=0; for(int m=0;m<M;m++) for(int l=0;l<L;l++) e[t]+=b->D[m][t*L+l]*b->D[m][t*L+l]; if(e[t]>top) top=e[t]; } int d=0; while(e[d]<.25*top) d++;
        double x[N],i2[N],h[M]; memcpy(h,f,sizeof h); if(d){ memcpy(i2,in,sizeof i2); for(int t=0;t<d;t++){ memcpy(x,i2,sizeof x); hear(&b->l,x,h,1); ahead(&b->l,k,x,i2,h); } }
        double lack=1-b->qf/(b->ff+1e-6); lack=lack<0?0:lack>1?1:lack; lack*=lack;                                        /* the share of the foretold that nobody else sings */
        double A[M][M+1],aa=0; for(int i=0;i<M;i++){ const double*Di=b->D[i]+d*L; for(int j=0;j<M;j++){ const double*Dj=b->D[j]+d*L; double t=0; for(int l=0;l<L;l++) t+=Di[l]*Dj[l]; A[i][j]=t+(i==j)*w->ridge; } double tail=0; for(int t=d+1;t<LAGS;t++) for(int l=0;l<L;l++) tail+=b->D[i][t*L+l]*b->A[(t-d)*L+l]; A[i][M]=lack*h[i]-tail; } solveM(A);
        for(int l=0;l<L;l++){ double t=0; for(int i=0;i<M;i++) t+=b->D[i][d*L+l]*A[i][M]; a[l]=(cut&TEETH)?0:t*w->sign; aa+=a[l]*a[l]; } if(aa>w->strong*w->strong) for(int l=0;l<L;l++) a[l]*=w->strong/sqrt(aa); }
    for(int l=0;l<L;l++){ xi[l]=w->tremble*normal(b->r); a[l]+=xi[l]; if(cut&HELD) a[l]=xi[l]=0; if(move) move[l]=a[l]; }
    double s[M],o[M]; act(W,a,cut,o); for(int m=0;m<M;m++){ if(own) own[m]=o[m]; s[m]=o[m]+(others?others[m]:0)+(W->hiss>0?W->hiss*normal(W->r):0); if(cut&EAR) s[m]=0; if(heard) heard[m]=s[m]; }
    /* who made it?  heard = what my movements bring (teeth) + share x foretold (somebody sings what I foretell) + the rest.
       The share may change at any moment (variance 1), the teeth hardly ever (Q) : the blame is divided by how likely each is to have changed. */
    double q[M],oo=0,yy=0,qf=0,ff=0,ss=0,zz=0,z[LT],d=0; for(int m=0;m<M;m++){ double t=0; for(int l=0;l<LT;l++) t+=b->D[m][l]*b->A[l]; q[m]=s[m]-t; oo+=q[m]*q[m]; yy+=t*t; ss+=s[m]*s[m]; qf+=q[m]*f[m]; ff+=f[m]*f[m]; }
    const double along=qf/(ff+1e-300); for(int m=0;m<M;m++){ const double t=q[m]-along*f[m]; zz+=t*t; } b->O+=.2*(zz-b->O);
    for(int i=0;i<LT;i++){ double t=0; for(int j=0;j<LT;j++) t+=b->Q[i][j]*b->A[j]; z[i]=t; d+=t*b->A[i]; }
    double use=0; for(int l=0;l<L;l++) use+=b->A[l]*b->A[l];
    const double rest=(1e-6+(zz+b->O)/M)*(1+oo/(use+1e-9))+d,        /* the louder the unexplained against its own movement, the less this look says about its hand */
        was=b->qf,share=was+(along-was)*ff/(rest+ff); b->qf=ss>0?share:0; b->ff=1;
    if(learn){
        if(ss>0){ const double y1=1/rest,y2=1/(rest+ff),ya=(y1*(M-1)+y2)/M; for(int m=0;m<M;m++){ const double t=(q[m]-along*f[m])*y1+(along-was)*f[m]*y2; for(int l=0;l<LT;l++) b->D[m][l]+=t*z[l]; }
            for(int i=0;i<LT;i++) for(int j=0;j<LT;j++) b->Q[i][j]-=z[i]*z[j]*ya; for(int i=0;i<LT;i++) if(b->Q[i][i]<1e2) b->Q[i][i]+=w->wear*use; }            /* teeth wear with use */
        /* what is inside is the echo of what was heard (it fades by RHO a look): how much of that echo is somebody else's?  only so far does it learn */
        const double w2=w->theta*w->theta; b->theirs=RHO*RHO*b->theirs+oo; b->mineown=RHO*RHO*b->mineown+yy;
        learnt(&b->l,k,g,f,s,oo/(oo+yy+w2)*b->theirs/(b->theirs+b->mineown+w2));
        if(++b->l.n%64==0){ double z=1-pow(.5,64/k->half),*W0=b->l.W[0],*S0=b->l.S[0]; for(int i=0;i<N*N;i++) W0[i]-=z*(W0[i]-S0[i]); } if(b->l.n%512==0) even(&b->l);
    }
    hear(&b->l,in,s,ss/(ss+w->theta*w->theta+1e-300)); for(int i=0;i<N;i++) b->l.x[i]=in[i]+k->spark*3.4641016*(uni(b->l.r)-.5);
    return 1;
}
typedef struct { double f[3],c[3][M],s[3][M]; } Tune;
static Tune fresh(uint64_t*r){ Tune q; double p=0; for(int j=0;j<3;j++){ q.f[j]=TAU*exp(log(1/24.)+uni(r)*(log(1/5.)-log(1/24.))); for(int m=0;m<M;m++){ q.c[j][m]=normal(r); q.s[j][m]=normal(r); p+=q.c[j][m]*q.c[j][m]+q.s[j][m]*q.s[j][m]; } }
    p=.5/sqrt(p/(2*M)); for(int j=0;j<3;j++) for(int m=0;m<M;m++){ q.c[j][m]*=p; q.s[j][m]*=p; } return q; }
static void sing(const Tune*q,double t,double*s){ for(int m=0;m<M;m++) s[m]=0; for(int j=0;j<3;j++){ double a=cos(q->f[j]*t),b=sin(q->f[j]*t); for(int m=0;m<M;m++) s[m]+=q->c[j][m]*a+q->s[j][m]*b; } }
static void bells(World*W,uint64_t*r){ memset(W,0,sizeof*W); double(*B)[L]=W->B; seedr(W->r,draw(r)); double q[M][M]; for(int i=0;i<M;i++){ for(int j=0;j<M;j++) q[i][j]=normal(r); for(int o=0;o<i;o++){ double t=0; for(int j=0;j<M;j++) t+=q[i][j]*q[o][j]; for(int j=0;j<M;j++) q[i][j]-=t*q[o][j]; } double t=0; for(int j=0;j<M;j++) t+=q[i][j]*q[i][j]; t=1/sqrt(t); for(int j=0;j<M;j++) q[i][j]*=t; }
    int to[L]; for(int l=0;l<L;l++) to[l]=l; for(int l=L-1;l>0;l--){ int o=(int)(uni(r)*(l+1)); int t=to[l]; to[l]=to[o]; to[o]=t; } for(int m=0;m<M;m++) for(int l=0;l<L;l++) B[m][l]=0; for(int i=0;i<M;i++){ double w=.6+uni(r); for(int m=0;m<M;m++) B[m][to[i]]=w*q[i][m]; } }
