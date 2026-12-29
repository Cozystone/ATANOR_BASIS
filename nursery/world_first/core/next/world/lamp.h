/* The room with the lamp in its own hand.  The being in it is the ring with the cut (ringc.h), not changed by one letter.
   K things go their own ways all the time.  A thing's way is a tune of J tones in the four-dimensional place in which the hand's bells sound ; it is heard only while it is up.
   It is light for DAY looks, dark for NIGHT looks, and so on.  In the dark nothing sounds but its own hand.
   ONE LAW:  a thing is up in the light exactly if in the dark before the hand went along with it, for the greater part:   sum(hand . place) > THETA sum(place . place)
             The hand still:  0 > THETA |place|2 is never true.  So nothing is ever up, nothing is ever heard, and the ring learns nothing: an identity.
   Some things change their way every night (they can never be known).  Nobody sings, nothing sounds of itself, nothing is paid, the being is told nothing. */
#ifndef RING
#define RING "../../gear/ringc.h"
#endif
#include RING
#define JM 8
#define KM 64
#ifndef DAY
#define DAY 152
#endif
#ifndef NIGHT
#define NIGHT 60
#endif
#ifndef THETA
#define THETA .5
#endif
#ifndef LOUD
#define LOUD .5                                   /* power of one thing, all four ears together ; a tune of the year has 1 */
#endif
typedef struct { int J; double f[JM],c[JM][M],s[JM][M]; } Way;
static Way way(uint64_t*r,int J){ Way q; memset(&q,0,sizeof q); q.J=J; double p=0; for(int j=0;j<J;j++){ q.f[j]=TAU*exp(log(1/24.)+uni(r)*(log(1/5.)-log(1/24.))); for(int m=0;m<M;m++){ q.c[j][m]=normal(r); q.s[j][m]=normal(r); p+=q.c[j][m]*q.c[j][m]+q.s[j][m]*q.s[j][m]; } }
    p=sqrt(2*LOUD/p); for(int j=0;j<J;j++) for(int m=0;m<M;m++){ q.c[j][m]*=p; q.s[j][m]*=p; } return q; }
static void go(const Way*q,double t,double*s){ for(int m=0;m<M;m++) s[m]=0; for(int j=0;j<q->J;j++){ double a=cos(q->f[j]*t),b=sin(q->f[j]*t); for(int m=0;m<M;m++) s[m]+=q->c[j][m]*a+q->s[j][m]*b; } }
/* what the inside knows of a way, whatever its hand does: a cue of 20 looks, then 23 looks in fancy, on a copy, nothing learnt */
static double inside(const Being*b0,const Law*k,const Hand*w,World*W,const Way*q){ static Being G; G=*b0; double X=0,Y=0,Z=0,u[M],h[M],o[M],f[M],a[L]; for(int t=0;t<20;t++){ go(q,20+t,u); look(&G,k,w,W,u,HELD,0,h,o,f,a); } for(int g=0;g<23;g++){ look(&G,k,w,W,0,SHORTCUT,0,h,o,f,a); go(q,40+g,u); for(int m=0;m<M;m++){ X+=f[m]*u[m]; Y+=f[m]*f[m]; Z+=u[m]*u[m]; } } return X/sqrt(Y*Z+1e-300); }
