/* ONE LAW.  The law of the loop that lived a year (loop5.h, untouched), and nothing else.
   Its senses are the four ears and the six limbs : it hears, and it feels what its limbs did.  No table for the hand, no turns, no catch, no waiting, no cut, no "who learns".

       foretell   p = T(W x)                       what comes next : a sound f = Cear p and a movement d = Climb p, foretold in one breath
       act        a = d + tremble                  the limbs do what is foretold of them (never beyond their strength)
       live       the world answers s.
                  W' = the wires moved toward having foretold y = (s, a) from x      } one and the same movement :
                  x' = p + C'(y - C p)                                               } with gain 1 it is literally  x' = W' x
       and the one line that is left :  A LOOK IS A SOUND.  Where nothing sounds nothing has happened : x and W stay, the limbs try again.

   At birth the wires foretell nothing of the limbs (those rows are 0) : a newborn only trembles. */
#include <stdio.h>
#include <stdlib.h>
#define EARS 4
#define LIMBS 6
#define M (EARS+LIMBS)
#include "../../loop5.h"
#define L LIMBS                                                         /* only now : loop5.h uses the letter for itself */
typedef struct { Loop l; uint64_t r[4]; long looks; } One;
typedef struct { double tremble,strong,whisper,feel,skin; int clock,kick; } Body; /* feel = how loud a stroke of 1 is felt beside a note of loudness 1 ; skin = it feels a blow, not a quiver : what is weaker than this is not felt ; clock = 1 : the control, every tick of the clock is lived (the closed try of 11:10, core/self) */
enum { OK=0, HELD=1 };
static const Body BODY={ .35,1.5,.5,.1,0.,0,0 };                      /* kick = 1 : the fidget has long tails (mostly a quiver, seldom a kick ; tried, worse), 0 : an even tremble */
static int plain_birth=0;                                  /* 1 : the wires at birth are just a random turning, not the product of loop5s birth run */
static double pure=.1,rest=.9; static int governor=0;       /* governor = 1 : the old T (presses the total size down, and also pumps it up) ; 0 : none, p = W x.  rest = how much of the old state is left after a look, for the free part (1 = a turning, nothing lost) */
static void one_born(One*b,uint64_t seed,const Law*k)
{
    memset(b,0,sizeof*b); born(&b->l,seed,k); seedr(b->r,seed^0xBE11);
    if(plain_birth){ uint64_t r[4]; seedr(r,seed^0xB187); for(int i=0;i<N;i++){ double*w=b->l.W[i]; for(int j=0;j<N;j++) w[j]=normal(r); for(int o=0;o<i;o++){ double t=dot(w,b->l.W[o]); for(int j=0;j<N;j++) w[j]-=t*b->l.W[o][j]; } double t=1/sqrt(dot(w,w)); for(int j=0;j<N;j++) w[j]*=t; } }
    for(int m=EARS;m<M;m++){ const double*c=b->l.C[m]; double q[N]={0}; for(int i=0;i<N;i++) for(int j=0;j<N;j++) q[j]+=c[i]*b->l.W[i][j]; for(int i=0;i<N;i++) for(int j=0;j<N;j++) b->l.W[i][j]-=c[i]*q[j]; }
    if(rest!=1){ for(int i=0;i<N*N;i++) b->l.W[0][i]*=rest; }
    memcpy(b->l.S,b->l.W,sizeof b->l.S);
}
/* what it foretells now : f[EARS] and d[L] ; p, g, n are needed to live the look */
static void tell(const One*b,const Law*k,const Body*w,double*p,double*g,double*n,double*f,double*d){ if(governor) *g=foresee(&b->l,k,p,n); else { *g=1; *n=0; for(int i=0;i<N;i++) p[i]=dot(b->l.W[i],b->l.x); } for(int m=0;m<EARS;m++) f[m]=dot(b->l.C[m],p); for(int l=0;l<L;l++) d[l]=dot(b->l.C[EARS+l],p)/w->feel; }
/* the limbs do what is foretold of them, as far as their strength goes, and tremble on top of it.  So a wrong habit, however old, never stands more than `strong` above the tremble : the longest it can sit still before it can be read off :
   mean looks <= 1 / (2 Phi(-strong / (tremble sqrt 2))) */
static int late_limit=0;                                                                          /* 1 = the earlier form : the limit falls on habit and tremble together (lives got stuck) */
static void act(One*b,const Body*w,const double*d,int cut,double*a){ double q=0,z=1; for(int l=0;l<L;l++) q+=d[l]*d[l]; if(!late_limit&&q>w->strong*w->strong) z=w->strong/sqrt(q); for(int l=0;l<L;l++) a[l]=z*d[l]+w->tremble*(w->kick?tan(3.141592653589793*(uni(b->r)-.5)):normal(b->r));
    if(late_limit){ q=0; for(int l=0;l<L;l++) q+=a[l]*a[l]; if(q>w->strong*w->strong) for(int l=0;l<L;l++) a[l]*=w->strong/sqrt(q); } if(cut&HELD) for(int l=0;l<L;l++) a[l]=0; }
/* the purest form : no table of sureness, no slow copy.  W' = the nearest wires to W (plain distance) that would have foretold y from x ; pure = how much of the way it goes ; x' = p + C'(y - C p) */
static void nearest(Loop*b,const Law*k,double*p,double g,const double*y,int learn)
{
    double v[N]={0},xx=1e-300; for(int m=0;m<M;m++){ const double*c=b->C[m]; const double t=y[m]-dot(c,p); for(int j=0;j<N;j++) v[j]+=c[j]*t; } for(int j=0;j<N;j++) xx+=b->x[j]*b->x[j];
    if(learn) add(b->W,v,pure/g/xx,b->x); for(int j=0;j<N;j++) b->x[j]=p[j]+v[j]+k->spark*3.4641016*(uni(b->r)-.5);
}
/* the shaft : returns 1 if there was a look */
static int live(One*b,const Law*k,const Body*w,double*p,double g,double n,const double*s,const double*a,int learn)
{
    double y[M],q=0; for(int m=0;m<EARS;m++){ y[m]=s[m]; q+=s[m]*s[m]; } for(int l=0;l<L;l++) y[EARS+l]=fabs(a[l])>w->skin?w->feel*a[l]:0;
    if(q<=w->whisper*w->whisper&&!w->clock) return 0;                                    /* no sound, no look */
    if(pure>0){ nearest(&b->l,k,p,g,y,learn); return 1; }
    take(&b->l,k,p,g,n,y,(1u<<M)-1,learn); if(learn&&++b->looks%512==0) even(&b->l); return 1;
}
