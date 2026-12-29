/* The drawing "the one shaft", written again from its text alone (not from shaft.h) : cells 1-4 ears, 5-10 limbs, 11-64 inside.  Own chance numbers.
   -DFROZEN  : the author's frozen file instead (copy/shaft.h), behind the same four names
   -DBOOK    : the mindless rival : the very same line, but in place of the 64 cells a finger on a list : x = "which sound was heard last" (one line of the list per sound, a new line for a new sound).  Nothing inside, no wires laid over each other.
   -DREWARD  : the same drawing written as a plain reward rule : every tick (never skipped) the limb wires move by  .1 * R * (stroke - habit) * x / |x|^2  with the reward R = 1 if something sounds, else 0
   NEAR (only -DBOOK) : two sounds nearer than this are the same sound for the list (the first runs had .5, too coarse : it took 8 pairs of the 25 notes for one)
   SLOW (default 0 = the drawing) : share of its old tremble a limb keeps from tick to tick */
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <math.h>
#ifndef N
#define N 64
#endif
#define E 4
#define LIMBS 6
#define S (E+LIMBS)
static double GAIN=.1,FEEL=.1,STRONG=1.5,TREMBLE=.35,BAR=.5,SLOW=0,NEAR=.1; static int STEPS=0,LEARNS=0; static double LAG=0;                                       /* LAG (default 0 = the drawing) : what a limb feels is sluggish : felt = LAG * felt before + (1-LAG) * stroke, every tick */
typedef struct { uint64_t s; } Rng;
static inline uint64_t nxt(Rng*r){ uint64_t z=(r->s+=0x9E3779B97F4A7C15ull); z=(z^(z>>30))*0xBF58476D1CE4E5B9ull; z=(z^(z>>27))*0x94D049BB133111EBull; return z^(z>>31); }
static inline double u01(Rng*r){ return (nxt(r)>>11)*0x1p-53; }
static double gauss(Rng*r){ double u,v,q; do{ u=2*u01(r)-1; v=2*u01(r)-1; q=u*u+v*v; }while(q>=1||q==0); return u*sqrt(-2*log(q)/q); }
static Rng rng(uint64_t seed,uint64_t what){ Rng r={ seed*0xD1342543DE82EF95ull ^ (what*0x9E6C63D0876A9A47ull) }; nxt(&r); nxt(&r); return r; }

#if defined(FROZEN)
/* the author's file ; his names are kept out of the way */
#define draw a_draw
#define dot a_dot
#define born a_born
#define act a_act
#define live a_live
#define uni a_uni
#define normal a_normal
#define seedr a_seedr
#define turning a_turning
#define foretell a_foretell
#undef E
#undef S
#define L 6
#include "copy/shaft.h"
#undef draw
#undef dot
#undef born
#undef act
#undef live
#undef M
#define E 4
#define S 10
static void born(Being*b,uint64_t seed){ a_born(b,seed); B.gain=GAIN; B.feel=FEEL; B.strong=STRONG; B.tremble=TREMBLE; B.whisper=BAR; }
static void tell(const Being*b,double*p){ double q[N],f[4],d[6]; a_foretell(b,q,f,d); memcpy(p,q,sizeof q); for(int m=0;m<4;m++) p[N+m]=f[m]; for(int l=0;l<6;l++) p[N+4+l]=d[l]; }
#define EAR(p,m) ((p)[N+(m)])
#define DRIVE(p,l) ((p)[N+4+(l)])
#define PN (N+10)
static void act(Being*b,const double*p,double*a){ a_act(b,p+N+4,a); }
static int live(Being*b,const double*p,const double*s,const double*a,int learn){ return a_live(b,p,s,a,learn); }
static double moved(const Being*a,const Being*b){ double t=0; for(int i=0;i<N;i++) for(int j=0;j<N;j++) t+=fabs(a->W[i][j]-b->W[i][j]); return t; }

#elif defined(BOOK)
#define LINES 400
typedef struct { double key[LINES][E],W[LINES][S],tr[LIMBS]; int lines,here; Rng r; } Being;
static void born(Being*b,uint64_t seed){ memset(b,0,sizeof*b); b->r=rng(seed,11); b->lines=1; b->here=0; }
static void tell(const Being*b,double*p){ for(int i=0;i<S;i++) p[i]=b->W[b->here][i]; }
#define EAR(p,m) ((p)[m])
#define DRIVE(p,l) ((p)[E+(l)]/FEEL)
#define PN N
static void act(Being*b,const double*p,double*a){ double q=0; for(int l=0;l<LIMBS;l++){ a[l]=DRIVE(p,l); q+=a[l]*a[l]; } q=q>STRONG*STRONG?STRONG/sqrt(q):1; for(int l=0;l<LIMBS;l++){ b->tr[l]=SLOW*b->tr[l]+sqrt(1-SLOW*SLOW)*gauss(&b->r); a[l]=q*a[l]+TREMBLE*b->tr[l]; } }
static int live(Being*b,const double*p,const double*s,const double*a,int learn){ double q=0; for(int m=0;m<E;m++) q+=s[m]*s[m]; if(q<BAR*BAR) return 0; double*w=b->W[b->here]; if(learn) for(int i=0;i<S;i++) w[i]+=GAIN*((i<E?s[i]:FEEL*a[i-E])-w[i]);
    int k=-1; double best=NEAR*NEAR; for(int i=1;i<b->lines;i++){ double t=0; for(int m=0;m<E;m++) t+=(b->key[i][m]-s[m])*(b->key[i][m]-s[m]); if(t<best){ best=t; k=i; } } if(k<0&&learn&&b->lines<LINES){ k=b->lines++; memcpy(b->key[k],s,E*sizeof*s); } b->here=k<0?0:k; return 1; }
static double moved(const Being*a,const Being*b){ double t=abs(a->lines-b->lines); for(int i=0;i<LINES;i++) for(int j=0;j<S;j++) t+=fabs(a->W[i][j]-b->W[i][j]); return t; }

#else
static int KEEP=1,RESET=1;                                                                              /* KEEP (default 1 = the drawing) : a tremble lasts so many ticks before it is drawn afresh (RESET=1 : a sound also ends it ; RESET=0 : a plain slow clock, nothing ends it) */
typedef struct { double W[N][N],x[N],tr[LIMBS],felt[LIMBS]; int age; Rng r; } Being;
static inline double dot(const double*a,const double*b){ double t=0; for(int j=0;j<N;j++) t+=a[j]*b[j]; return t; }
static void born(Being*b,uint64_t seed){ memset(b,0,sizeof*b); b->r=rng(seed,11); Rng z=rng(seed,12);
    for(int i=0;i<N;i++){ double*w=b->W[i]; for(int j=0;j<N;j++) w[j]=gauss(&z); for(int k=0;k<2;k++) for(int o=0;o<i;o++){ double t=dot(w,b->W[o]); for(int j=0;j<N;j++) w[j]-=t*b->W[o][j]; } double t=1/sqrt(dot(w,w)); for(int j=0;j<N;j++) w[j]*=t; }
    for(int l=0;l<LIMBS;l++) memset(b->W[E+l],0,sizeof b->W[0]); }
static void tell(const Being*b,double*p){ for(int i=0;i<N;i++) p[i]=dot(b->W[i],b->x); }
#define EAR(p,m) ((p)[m])
#define DRIVE(p,l) ((p)[E+(l)]/FEEL)
#define PN N
static void act(Being*b,const double*p,double*a){ double q=0; for(int l=0;l<LIMBS;l++){ a[l]=DRIVE(p,l); q+=a[l]*a[l]; } q=q>STRONG*STRONG?STRONG/sqrt(q):1; const int fresh=b->age%KEEP==0; b->age++; for(int l=0;l<LIMBS;l++){ if(fresh) b->tr[l]=SLOW*b->tr[l]+sqrt(1-SLOW*SLOW)*gauss(&b->r); a[l]=q*a[l]+TREMBLE*b->tr[l]; } }
static int live(Being*b,const double*p,const double*s,const double*a0,int learn)
{
    double a[LIMBS]; for(int l=0;l<LIMBS;l++) a[l]=b->felt[l]=LAG*b->felt[l]+(1-LAG)*a0[l];
    double q=0; for(int m=0;m<E;m++) q+=s[m]*s[m];
    const double xx=dot(b->x,b->x)+1e-300;
#ifdef REWARD
    const double R=q>=BAR*BAR?1:0;                                                                  /* a number that says good */
    if(learn) for(int i=0;i<S;i++){ const double e=(i<E?s[i]:FEEL*a[i-E])-p[i],g=GAIN*R*e/xx; for(int j=0;j<N;j++) b->W[i][j]+=g*b->x[j]; }
    if(R==0) return 0;
#else
    const int still=q<BAR*BAR; if(still&&!STEPS&&!LEARNS) return 0;                                  /* no sound, no moment.  STEPS / LEARNS (default 0 = the drawing) : in silence x steps all the same / the wires learn all the same : the one line does two jobs, here they can be taken apart */
    if(learn&&(!still||LEARNS)) for(int i=0;i<S;i++){ const double e=(i<E?s[i]:FEEL*a[i-E])-p[i],g=GAIN*e/xx; for(int j=0;j<N;j++) b->W[i][j]+=g*b->x[j]; }
    if(still&&!STEPS) return 0;
#endif
    if(RESET) b->age=0; for(int i=0;i<N;i++) b->x[i]=i<E?s[i]:i<S?FEEL*a[i-E]:p[i]; return 1;
}
static double moved(const Being*a,const Being*b){ double t=0; for(int i=0;i<N;i++) for(int j=0;j<N;j++) t+=fabs(a->W[i][j]-b->W[i][j]); return t; }
#endif
