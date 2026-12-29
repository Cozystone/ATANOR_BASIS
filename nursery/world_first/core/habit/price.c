/* price HOURS SEED HOW [K] : what could choosing be worth at all in this room?  The hand is held ; the experimenter sets the boxes going.
   HOW 0 by lot, 1 in turn, 2 always the one it knows least now (looked up on a copy : an oracle), 3 always the one it knows best among those not yet known (oracle), 4 always the same one.
   printed: how many of the K boxes the inside knows at the end (likeness beyond .6 over 3 s after a cue of 2.6 s), and the mean likeness */
#include "../howl/howl.h"
#ifndef PLAY
#define PLAY 152
#endif
#ifndef PAUSE
#define PAUSE 15
#endif
#define KM 64
static Law k; static Hand w; static World W0; static Being b; static double h[M],o[M],f[M],a[L];
static double inside(const Being*b0,const Tune*q){ static Being G; G=*b0; double X=0,Y=0,Z=0,u[M]; for(int t=0;t<20;t++){ sing(q,20+t,u); look(&G,&k,&w,&W0,u,HELD,0,h,o,f,a); } for(int g=0;g<23;g++){ look(&G,&k,&w,&W0,0,SHORTCUT,0,h,o,f,a); sing(q,40+g,u); for(int m=0;m<M;m++){ X+=f[m]*u[m]; Y+=f[m]*f[m]; Z+=u[m]*u[m]; } } return X/sqrt(Y*Z+1e-300); }
int main(int argc,char**v)
{
    double hours=atof(v[1]); uint64_t seed=strtoull(v[2],0,10); int how=atoi(v[3]),K=argc>4?atoi(v[4]):4; k=LAW; w=HAND; ring_born(&b,seed,&k); uint64_t r[4],r3[4]; seedr(r,seed^0xABC); bells(&W0,r); Tune first[4],box[KM]; for(int i=0;i<4;i++) first[i]=fresh(r); for(int i=0;i<K;i++) box[i]=fresh(r); (void)first; seedr(r3,seed^0x5151);
    for(int i=0;i<910;i++) look(&b,&k,&w,&W0,0,OK,1,h,o,f,a);
    long T=(long)(hours*3600/.132); long n=0; int on=0; int cnt[KM]={0};
    for(long t=0;t<T;){ int c=0; if(how==0) c=(int)(uni(r3)*K); else if(how==1) c=(int)(n%K); else if(how==4) c=0; else { double top=-9; for(int i=0;i<K;i++){ double z=inside(&b,&box[i]); double s=how==2?-z:(z>.8?-5+uni(r3):z); s+=1e-6*uni(r3); if(s>top){ top=s; c=i; } } } if(c>=K) c=K-1; cnt[c]++; n++;
        for(int i=0;i<PLAY&&t<T;i++,t++){ double u[M]; sing(&box[c],i,u); look(&b,&k,&w,&W0,u,HELD,1,h,o,f,a); if(t%512==0) even(&b.l); } for(int i=0;i<PAUSE&&t<T;i++,t++) look(&b,&k,&w,&W0,0,HELD,1,h,o,f,a); }
    double in=0; int ni=0,most=0; for(int i=0;i<K;i++){ double z=inside(&b,&box[i]); in+=z/K; ni+=z>.6; if(cnt[i]>most) most=cnt[i]; } (void)on;
    printf("%llu plays %ld inside %.3f known %d most %.2f\n",(unsigned long long)seed,n,in,ni,most/(double)n); return 0;
}
