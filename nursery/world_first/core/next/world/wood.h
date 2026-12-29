/* The wood: a room of things that run, hide and run on.  The being in it is the ring with the cut (ringc.h), not changed by one letter.
   A thing has its own way of going : a tune of J tones in the same four-dimensional place in which the bells of the hand sound.  It goes on all the time, hidden and silent.
   MET  : the hand is, for the greater part, where the thing is :  a > 2 e , a = running mean of |place|2 , e = running mean of |place - hand|2 (rate 1/8).
          The same question the ring asks of its own strokes.  Hand still : e = a, and a > 2 a is never true.  That is an identity: a hand that does not move meets nothing.
   MET AND LOST AGAIN   : it bolts : it runs in the open (is heard) for PLAY looks, then hides and runs on, in time.
   MET FOR HOLD LOOKS   : it is had : gone for REST looks, then back again, hidden, the same as before.
   Some things change their way every time they have been out (they can never be known).
   Nobody sings, nothing sounds of itself, nothing is paid, the being is told nothing. */
#ifndef RING
#define RING "../../gear/ringc.h"
#endif
#include RING
#define JM 8
#ifndef PLAY
#define PLAY 152
#endif
typedef struct { int J; double f[JM],c[JM][M],s[JM][M]; } Way;
/* a way of going with J tones, as loud as a tune of the year (.5 at each ear) */
static Way way(uint64_t*r,int J){ Way q; memset(&q,0,sizeof q); q.J=J; double p=0; for(int j=0;j<J;j++){ q.f[j]=TAU*exp(log(1/24.)+uni(r)*(log(1/5.)-log(1/24.))); for(int m=0;m<M;m++){ q.c[j][m]=normal(r); q.s[j][m]=normal(r); p+=q.c[j][m]*q.c[j][m]+q.s[j][m]*q.s[j][m]; } }
    p=.5/sqrt(p/(2*M)); for(int j=0;j<J;j++) for(int m=0;m<M;m++){ q.c[j][m]*=p; q.s[j][m]*=p; } return q; }
static void go(const Way*q,double t,double*s){ for(int m=0;m<M;m++) s[m]=0; for(int j=0;j<q->J;j++){ double a=cos(q->f[j]*t),b=sin(q->f[j]*t); for(int m=0;m<M;m++) s[m]+=q->c[j][m]*a+q->s[j][m]*b; } }
/* what the inside knows of a way, whatever its hand does: a cue of 20 looks, then 23 looks in fancy, on a copy, nothing learnt */
static double inside(const Being*b0,const Law*k,const Hand*w,World*W,const Way*q){ static Being G; G=*b0; double X=0,Y=0,Z=0,u[M],h[M],o[M],f[M],a[L]; for(int t=0;t<20;t++){ go(q,20+t,u); look(&G,k,w,W,u,HELD,0,h,o,f,a); } for(int g=0;g<23;g++){ look(&G,k,w,W,0,SHORTCUT,0,h,o,f,a); go(q,40+g,u); for(int m=0;m<M;m++){ X+=f[m]*u[m]; Y+=f[m]*f[m]; Z+=u[m]*u[m]; } } return X/sqrt(Y*Z+1e-300); }
