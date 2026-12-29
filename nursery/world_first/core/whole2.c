/* One loop, one life, everything at once: it hears tunes, it has a body with a mobile now and then, it sleeps.  Nothing is switched between the two but the lids of the senses.
   Senses: 0-3 the tune ; 4-9 the six limb cells (felt all day) ; 10 the swing of the mobile (seen only while it hangs there).
   Day: 16 h awake, 8 h asleep (all lids shut, body limp).  Awake, in turns of 2000 looks (4.4 min): a tune for 1400, then quiet.  Half of the tunes are five familiar ones, half brand new.
   Every sixth turn is a mobile turn instead: the string is on the same limb for MOVE days, then on another.
   Asked (on copies thrown away): evenings and mornings: the familiar tunes, a brand-new one after 3 minutes ; and in every mobile turn: the share of the tied limb in the first and the last minute.
   Twin (TWIN=1): sees the mobile of another life (same kind of day, other limbs, other rhythm).
   The very first 20 seconds of each day's mobile play are kept apart: does it go to yesterday's limb by itself (memory over the night)?
   whole DAYS SEED BACK MOVE LAMF,HALF,QUICK,TRUST TWIN [FEEL] [ALL]      (-DLAWFILE='"loop6.h"': each organ its own sureness ; loop5.h: one table) */
#include <stdio.h>
#include <stdlib.h>
#include LAWFILE
#define TAU 6.283185307179586
typedef struct { double f[3],c[3][4],s[3][4]; } Tune;
static Tune fresh(uint64_t*r){ Tune q; double p=0; for(int j=0;j<3;j++){ q.f[j]=TAU*exp(log(1/24.)+uni(r)*(log(1/5.)-log(1/24.))); for(int m=0;m<4;m++){ q.c[j][m]=normal(r); q.s[j][m]=normal(r); p+=q.c[j][m]*q.c[j][m]+q.s[j][m]*q.s[j][m]; } }
    p=.5/sqrt(p/8); for(int j=0;j<3;j++) for(int m=0;m<4;m++){ q.c[j][m]*=p; q.s[j][m]*=p; } return q; }
static void sing(const Tune*q,double t,double*s){ for(int m=0;m<4;m++) s[m]=0; for(int j=0;j<3;j++){ double a=cos(q->f[j]*t),b=sin(q->f[j]*t); for(int m=0;m<4;m++) s[m]+=q->c[j][m]*a+q->s[j][m]*b; } }
/* ---- the body: three limbs with their own uneven rhythm, one shared level, and the mobile ---- */
typedef struct { double R[6][6],y[6],q[3],om,ze,th,ve; uint64_t r[4]; } Body;
static const double E6=.04; static double FEEL=.5; static int ALL=0; static double BK=0;                 /* BK: the way back while no mobile hangs (only with ALL) */
static void body_born(Body*b,uint64_t seed)
{ memset(b,0,sizeof*b); seedr(b->r,seed^0xB0D1); uint64_t*r=b->r; for(int l=0;l<3;l++){ double h=TAU/exp(log(8)+uni(r)*(log(20)-log(8))),z=1.1; b->R[2*l][2*l]=b->R[2*l+1][2*l+1]=z*cos(h); b->R[2*l][2*l+1]=-z*sin(h); b->R[2*l+1][2*l]=z*sin(h); }
  for(int i=0;i<6;i++){ b->y[i]=.3*normal(r); for(int j=0;j<6;j++) b->R[i][j]+=.02*normal(r); } b->om=TAU/exp(log(8)+uni(r)*(log(20)-log(8))); b->ze=.03*exp(uni(r)*log(5)); }
static double body_step(Body*b,const double*push,int tie,double*moved)                          /* returns the swing ; push: six forces on the limb cells */
{ uint64_t*r=b->r; double a[6],n=0; for(int c=0;c<6;c++){ double u=push?push[c]:0; for(int j=0;j<6;j++) u+=b->R[c][j]*b->y[j]; a[c]=tanh(u)+.005*normal(r); n+=a[c]*a[c]; }
  for(int l=0;l<3;l++){ double h=.9*normal(r),p=a[2*l],t=a[2*l+1]; a[2*l]=cos(h)*p-sin(h)*t; a[2*l+1]=sin(h)*p+cos(h)*t; }
  double up=.01*(1-n/6/E6); if(up<-.1) up=-.1; for(int c=0;c<6;c++) for(int j=0;j<6;j++) b->R[c][j]*=1+up;
  double f=.02*normal(r); for(int l=0;l<3;l++){ double d=.5*(b->y[2*l]-b->q[l]); b->q[l]+=d; moved[l]=fabs(d); if(l==tie) f+=d; } memcpy(b->y,a,sizeof a);
  for(int u=0;u<4;u++){ b->ve+=.25*(-b->om*b->om*b->th-2*b->ze*b->om*b->ve+f); b->th+=.25*b->ve; } return tanh(2*b->ve); }
/* one look of the whole: ear: the tune or 0 ; hang: the mobile is there ; other: another life's body whose mobile is seen instead */
static unsigned EARS=0xF;                                                                      /* which of the four ears are open when something is heard */
static double whole(Loop*L,const Law*k,Body*b,Body*o,int otie,const double*ear,int hang,int tie,double back,int learn,double*moved,double*said)
{
    static double was[4]; static int heard; double push[6]={0};                                             /* what came from outside runs back along the loop's own wires to the limb cells that foretold it: the mobile, and with ALL also the tune */
    if(back>0&&(hang||(ALL&&heard))){ double w[N]={0}; if(hang){ const double*c=L->C[10]; double z=o?tanh(2*o->ve):tanh(2*b->ve); for(int u=0;u<N;u++){ double t=c[u]*z; for(int j=0;j<N;j++) w[j]+=t*L->W[u][j]; } }
        if(ALL&&heard) for(int m=0;m<4;m++){ const double*c=L->C[m]; for(int u=0;u<N;u++){ double t=c[u]*was[m]; for(int j=0;j<N;j++) w[j]+=t*L->W[u][j]; } }
        for(int i=0;i<6;i++) push[i]=back*dot(w,L->C[4+i]); }
    heard=ear!=0; if(ear) for(int m=0;m<4;m++) was[m]=ear[m];
    double s[M]={0},m2[3],sw=body_step(b,push,hang?tie:-1,moved),so=0; if(o) so=body_step(o,0,hang?otie:-1,m2);
    if(ear) for(int m=0;m<4;m++) s[m]=ear[m]; for(int i=0;i<6;i++) s[4+i]=b->y[i]/.2*FEEL; s[10]=o?so:sw;
    double a[N],n,g=foresee(L,k,a,&n); if(said) for(int m=0;m<4;m++) said[m]=dot(L->C[m],a);
    return take(L,k,a,g,n,s,(ear?EARS:0)|0x3F0u|(hang?0x400u:0),learn);
}
static Loop E,Q; static Body EB;
static double goes(const Loop*L,const Law*k,const Body*b,const Tune*q,uint64_t*r)                  /* hears 12 s, then goes on by itself for 6 s ; the body goes on moving */
{ E=*L; EB=*b; double s[4],h[4],mv[3],A=0,B=0,D=0,t0=1e4*uni(r); for(int t=0;t<92;t++){ sing(q,t0+t,s); whole(&E,k,&EB,0,0,s,0,-1,BK,0,mv,0); }
  for(int t=92;t<138;t++){ whole(&E,k,&EB,0,0,0,0,-1,BK,0,mv,h); sing(q,t0+t,s); for(int m=0;m<4;m++){ A+=h[m]*s[m]; B+=h[m]*h[m]; D+=s[m]*s[m]; } } return A/sqrt(B*D+1e-300); }
/* hears only two of the four voices (12 s to find its place, then 6 s that count) and must fill in the other two by itself: their notes are nowhere in what it hears now, only in what it lived */
static double fills(const Loop*L,const Law*k,const Body*b,const Tune*q,uint64_t*r)
{ double tot=0; for(int half=0;half<2;half++){ E=*L; EB=*b; double s[4],h[4],mv[3],A=0,B=0,D=0,t0=1e4*uni(r); EARS=half?0xC:0x3; int o=half?0:2;
    for(int t=0;t<138;t++){ sing(q,t0+t,s); whole(&E,k,&EB,0,0,s,0,-1,BK,0,mv,h); if(t>=92) for(int m=o;m<o+2;m++){ A+=h[m]*s[m]; B+=h[m]*h[m]; D+=s[m]*s[m]; } } EARS=0xF; tot+=A/sqrt(B*D+1e-300)/2; } return tot; }
int main(int c,char**v)
{
    double days=atof(v[1]); uint64_t seed=strtoull(v[2],0,10); double back=atof(v[3]); int mv=atoi(v[4]); Law k=LAW; double lf=1e-5; sscanf(v[5],"%lf,%lf,%lf,%lf",&lf,&k.half,&k.quick,&k.trust); k.lam=1-lf; int twin=atoi(v[6]); if(c>7) FEEL=atof(v[7]); if(c>8) ALL=atoi(v[8]); BK=ALL?back:0;
    static Loop L; static Body b,o; born(&L,seed,&k); body_born(&b,seed); body_born(&o,seed^0x5EED5EEDull); uint64_t r[4],z[4]; seedr(r,seed^0xABCDEF); seedr(z,seed^0x123456);
    int lim[3]={0,1,2}; for(int i=2;i>0;i--){ int j=(int)(uni(r)*(i+1)),t=lim[i]; lim[i]=lim[j]; lim[j]=t; }
    const int64_t day=(int64_t)(86400/.132); int64_t t=0,end=(int64_t)(days*day); int n=0,turn=0,awake0=1; Tune known[5]; for(int i=0;i<5;i++) known[i]=fresh(r);
    double lo=9,hi=0; int d0=-1; double first=0,last=0,topf=0,topl=0,morn=0,mtop=0,olds=0; int ns=0;
    while(t<end){
        int d=(int)(t/day),up=t%day<day*2/3; int which=lim[(d/mv)%3];
        if(up){
            double m[3];
            if(turn%6==5){                                                                   /* the mobile is hung up for four minutes and a bit */
                double A[3]={0},B[3]={0},F[3]={0}; for(int i=0;i<2000;i++){ whole(&L,&k,&b,twin?&o:0,which,0,1,which,back,1,m,0); for(int l=0;l<3;l++){ if(i<450) A[l]+=m[l]; if(i<152) F[l]+=m[l]; if(i>=1550) B[l]+=m[l]; } if(i%512==0) even(&L); }
                first+=A[which]/(A[0]+A[1]+A[2]); last+=B[which]/(B[0]+B[1]+B[2]); topf+=A[which]>=A[0]&&A[which]>=A[1]&&A[which]>=A[2]; topl+=B[which]>=B[0]&&B[which]>=B[1]&&B[which]>=B[2]; if(!ns){ morn=F[which]/(F[0]+F[1]+F[2]); mtop=F[which]>=F[0]&&F[which]>=F[1]&&F[which]>=F[2]; olds=d?F[lim[((d-1)/mv)%3]]/(F[0]+F[1]+F[2]):0; } ns++;
            } else {
                int j=n<5?n:(int)(uni(r)*10); n++; Tune now=j<5?known[j]:fresh(r); double t0=1e4*uni(r),s[4]; for(int i=0;i<1400;i++){ sing(&now,t0+i,s); whole(&L,&k,&b,0,0,s,0,-1,BK,1,m,0); if(i%512==0) even(&L); }
                for(int i=0;i<600;i++) whole(&L,&k,&b,0,0,0,0,-1,BK,1,m,0);
            }
            turn++;
        } else for(int i=0;i<2000;i++){ double a[N],q,g=foresee(&L,&k,a,&q); take(&L,&k,a,g,q,0,0,1); }
        t+=2000; double l=level(&L); if(l<lo) lo=l; if(l>hi) hi=l; if(!(l<1e6)){ printf("BROKE seed %llu day %.2f\n",(unsigned long long)seed,t/(double)day); return 0; }
        int now_up=t%day<day*2/3; if(now_up!=awake0){                                          /* evening or morning */
            double ffam=0,fnew=0,fnev=0,nev=0,fam=0,worst=9,neu=0; for(int i=0;i<5;i++){ double x=0; for(int e=0;e<2;e++) x+=goes(&L,&k,&b,&known[i],z)/2; fam+=x/5; if(x<worst) worst=x; ffam+=fills(&L,&k,&b,&known[i],z)/5; }
            for(int i=0;i<4;i++){ Tune q=fresh(z); fnev+=fills(&L,&k,&b,&q,z)/4; nev+=goes(&L,&k,&b,&q,z)/4; Q=L; Body bb=b; double s[4],m[3],t0=1e4*uni(z); for(int u=0;u<1400;u++){ sing(&q,t0+u,s); whole(&Q,&k,&bb,0,0,s,0,-1,BK,1,m,0); } neu+=goes(&Q,&k,&bb,&q,z)/4; fnew+=fills(&Q,&k,&bb,&q,z)/4; }
            int dd=(int)(t/day); if(!now_up||1) printf("WHOLE N %d back %s law %s twin %d feel %g move %d seed %llu | day %d %s | familiar %.3f worst %.3f | brand-new %.3f | limb first minute %.3f most %.2f, last minute %.3f most %.2f (%d turns, day %d of this limb) | first 20 s of the first turn %.3f most %.0f, yesterday's limb %.3f | level %.3f %.3f | never heard %.3f | fills in the missing half: familiar %.3f brand-new %.3f never %.3f\n",N,v[3],v[5],twin,FEEL,mv,(unsigned long long)seed,now_up?dd:d,now_up?"morning":"evening",fam,worst,neu,ns?first/ns:0,ns?topf/ns:0,ns?last/ns:0,ns?topl/ns:0,ns,d%mv+1,ns?morn:0,ns?mtop:0,ns?olds:0,lo,hi,nev,ffam,fnew,fnev);
            fflush(stdout); if(!now_up){ first=last=topf=topl=0; ns=0; } lo=9; hi=0; awake0=now_up; }
    }
    return 0;
}
