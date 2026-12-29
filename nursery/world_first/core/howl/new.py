s=open('howl.h',encoding='utf-8').read()
i=s.index("static void solveM("); j=s.index("static void ring_born("); solve=s[i:j]
i=s.index("static void act("); j=s.index("/* p = T(W x) ; f"); actt=s[i:j]
i=s.index("/* the old two-speed learning, weighted"); j=s.index("static int look("); learnt=s[i:j]
i=s.index("typedef struct { double f[3],c[3][M]"); rest=s[i:]
head='''/* The howl (12-29; first drawing 15:09 Korea, this one 15:44), after the doubter found that the ring's inside can go round while its hand hardly moves.
   A microphone and a loudspeaker howl only through the room: the power is in the loudspeaker alone.  The same here: the inside has no power of its own.

     p  = T(W x)                          the old law, unchanged ;  f = C p : what it foretells it will hear
     x' = c (p - G C'f) + G C's           s : what is heard ;  G = |s|2/(|s|2+w2) : silence tells nothing, sound overrules
                                          c <= 1 is as large as it can be with |c (p - G C'f)| <= RHO |x| : what no sound renews may only fade
     so, whatever the wires are,          |x'| <= RHO |x| + |s|        (*)
     and the only power there is comes by way of hand, world and ear, or from somebody else.

     one number says whose sound it is :  q = s - D a's (what its own strokes do not explain) ,  u = |q|2/(|q|2+|D a's|2+w2) = how much of it is not mine
     the inside learns                    by u          (the old two-speed law)
     the hand makes true what is foretold by (1-u)2     (D : its own table of what its strokes bring)
     the table learns                     by 1-u        and its certainty wears only while it strikes and something else comes back

   No turns, no catch, no waiting, no counting of looks.  Asleep: the old loop, unchanged. */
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
#define RHO .98                                   /* fading a look: a half in 4.5 s, a hundredth in half a minute */
#endif
#ifndef WEAR
#define WEAR 1e-4
#endif
#ifndef FID
#define FID .01
#endif
typedef struct { Loop l; double D[M][LT],Q[LT][LT],A[LT],mineness; int mine,wait,still; double O; uint64_t r[4]; } Being;      /* mine, wait, still, O : unused here, kept so that the ring's exams compile */
typedef struct { double tremble,theta,ridge,wear,strong; int sign; } Hand;
static const Hand HAND={ FID,.1,1e-3,WEAR,2.,1 };
typedef struct { double B[M][L],v[LAGS+1][L],heavy,hiss,uneven,pend[M]; int late; uint64_t r[4]; } World;
enum { OK=0, HELD=1, MEMORY=2, TEETH=4, DUMB=8, EAR=16, SHORTCUT=32 };
#define SECOND
'''
born='''static void ring_born(Being*b,uint64_t seed,const Law*k){ memset(b,0,sizeof*b); born(&b->l,seed,k); seedr(b->r,seed^0xBE11); for(int i=0;i<LT;i++) b->Q[i][i]=1e2; b->mineness=1; b->mine=1; b->wait=-1; b->still=LAGS; }
'''
mid='''/* p = T(W x) , f = C p ; returns T ; *y = |x|2 */
static double ahead(const Loop*b,const Law*k,const double*x,double*p,double*f,double*y)
{   double n=0; *y=0; for(int i=0;i<N;i++){ p[i]=dot(b->W[i],x); n+=p[i]*p[i]; *y+=x[i]*x[i]; } const double g=sqrt((1+k->e/k->soft)/(1+n/N/k->soft)); for(int i=0;i<N;i++) p[i]*=g; for(int m=0;m<M;m++) f[m]=dot(b->C[m],p); return g; }
/* p -> c (p - G C'f) + G C's */
static void hear(const Loop*b,double*p,const double*f,double y,const double*s,double G)
{   double z=0,c=1; for(int m=0;m<M;m++) for(int j=0;j<N;j++) p[j]-=b->C[m][j]*G*f[m]; for(int i=0;i<N;i++) z+=p[i]*p[i]; if(z>RHO*RHO*y) c=RHO*sqrt(y/z); for(int i=0;i<N;i++) p[i]*=c; for(int m=0;m<M;m++) for(int j=0;j<N;j++) p[j]+=b->C[m][j]*G*s[m]; }
'''
look='''static int look(Being*b,const Law*k,const Hand*w,World*W,const double*others,int cut,int learn,double*heard,double*own,double*fore,double*move)
{
    if(cut&MEMORY) memset(b->l.W,0,sizeof b->l.W);
    double in[N],f[M],y0; const double w2=w->theta*w->theta,g=ahead(&b->l,k,b->l.x,in,f,&y0); if(fore) memcpy(fore,f,sizeof f);
    if(cut&SHORTCUT){ hear(&b->l,in,f,y0,f,1); memcpy(b->l.x,in,sizeof in); return 1; }                      /* in fancy: what it foretells is put straight into its ear.  An exam only, never lived */
    /* the hand: such strokes that the foretold is heard, as far as the sound out there is its own.  Its sound may come d looks late: it foretells d looks further.  What older strokes still bring is taken off. */
    memmove(b->A+L,b->A,(LT-L)*sizeof(double)); double*a=b->A;
    {   double e[LAGS],top=0; for(int t=0;t<LAGS;t++){ e[t]=0; for(int m=0;m<M;m++) for(int l=0;l<L;l++) e[t]+=b->D[m][t*L+l]*b->D[m][t*L+l]; if(e[t]>top) top=e[t]; } int d=0; while(e[d]<.25*top) d++;
        double x[N],i2[N],h[M],y1=y0; memcpy(h,f,sizeof h); memcpy(i2,in,sizeof i2); for(int t=0;t<d;t++){ memcpy(x,i2,sizeof x); hear(&b->l,x,h,y1,h,1); ahead(&b->l,k,x,i2,h,&y1); }
        const double part=b->mineness*b->mineness;
        double A[M][M+1],aa=0; for(int i=0;i<M;i++){ const double*Di=b->D[i]+d*L; for(int j=0;j<M;j++){ const double*Dj=b->D[j]+d*L; double t=0; for(int l=0;l<L;l++) t+=Di[l]*Dj[l]; A[i][j]=t+(i==j)*w->ridge; } double tail=0; for(int t=d+1;t<LAGS;t++) for(int l=0;l<L;l++) tail+=b->D[i][t*L+l]*b->A[(t-d)*L+l]; A[i][M]=part*h[i]-tail; } solveM(A);
        for(int l=0;l<L;l++){ double t=0; for(int i=0;i<M;i++) t+=b->D[i][d*L+l]*A[i][M]; a[l]=(cut&TEETH)?0:t*w->sign; aa+=a[l]*a[l]; } if(aa>w->strong*w->strong) for(int l=0;l<L;l++) a[l]*=w->strong/sqrt(aa); }
    for(int l=0;l<L;l++){ a[l]+=w->tremble*normal(b->r); if(cut&HELD) a[l]=0; if(move) move[l]=a[l]; }
    /* the world, and the ear */
    double s[M],o[M]; act(W,a,cut,o); for(int m=0;m<M;m++){ if(own) own[m]=o[m]; s[m]=o[m]+(others?others[m]:0)+(W->hiss>0?W->hiss*normal(W->r):0); if(cut&EAR) s[m]=0; if(heard) heard[m]=s[m]; }
    /* whose sound is it? */
    double q[M],oo=0,yy=0,ss=0,use=0,z[LT],d=0; for(int m=0;m<M;m++){ double t=0; for(int l=0;l<LT;l++) t+=b->D[m][l]*b->A[l]; q[m]=s[m]-t; oo+=q[m]*q[m]; yy+=t*t; ss+=s[m]*s[m]; }
    for(int i=0;i<LT;i++){ double t=0; for(int j=0;j<LT;j++) t+=b->Q[i][j]*b->A[j]; z[i]=t; d+=t*b->A[i]; use+=b->A[i]*b->A[i]; }
    const double u=oo/(oo+yy+w2); b->mineness=1-u;
    if(learn){
        const double rest=1e-6+2*oo/M/(1-u)+d; for(int m=0;m<M;m++) for(int l=0;l<LT;l++) b->D[m][l]+=q[m]*z[l]/rest; for(int i=0;i<LT;i++) for(int j=0;j<LT;j++) b->Q[i][j]-=z[i]*z[j]/rest; for(int i=0;i<LT;i++) if(b->Q[i][i]<1e2) b->Q[i][i]+=w->wear*use*u;
        learnt(&b->l,k,g,f,s,u);
        if(++b->l.n%64==0){ double z1=1-pow(.5,64/k->half),*W0=b->l.W[0],*S0=b->l.S[0]; for(int i=0;i<N*N;i++) W0[i]-=z1*(W0[i]-S0[i]); } if(b->l.n%512==0) even(&b->l);
    }
    hear(&b->l,in,f,y0,s,ss/(ss+w2)); for(int i=0;i<N;i++) b->l.x[i]=in[i]+k->spark*3.4641016*(uni(b->l.r)-.5);
    return 1;
}
'''
open('howl.h','w',encoding='utf-8',newline='\n').write(head+solve+born+actt+mid+learnt+look+rest)
