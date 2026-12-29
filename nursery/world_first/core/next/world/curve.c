/* curve SEED J : how many times must a thing with J tones be heard until the hand can go along with it?
   One thing alone, played PLAY looks by the experimenter, then PAUSE looks in which the being has its own turn (its own hand, nothing answers) ; n times.
   printed per hearing: inside likeness after a cue ; how long the hand stays with the thing after it has hidden (longest run of MET, looks, of PAUSE) */
#include "wood.h"
#ifndef PAUSE
#define PAUSE 60
#endif
static Law k; static Hand w; static World W0; static Being b; static double h[M],o[M],f[M],a[L];
int main(int argc,char**v)
{
    uint64_t seed=strtoull(v[1],0,10); int J=atoi(v[2]),n=argc>3?atoi(v[3]):12; k=LAW; w=HAND; ring_born(&b,seed,&k); uint64_t r[4]; seedr(r,seed^0xABC); bells(&W0,r); Way q=way(r,J);
    for(int i=0;i<910;i++) look(&b,&k,&w,&W0,0,OK,1,h,o,f,a);
    printf("%llu J %d |",(unsigned long long)seed,J); double t=0; for(int i=0;i<n;i++){ double u[M]; for(int j=0;j<PLAY;j++,t++){ go(&q,t,u); look(&b,&k,&w,&W0,u,OK,1,h,o,f,a); }
        double A=1,E=1; int run=0,best=0,first=-1; for(int j=0;j<PAUSE;j++,t++){ look(&b,&k,&w,&W0,0,OK,1,h,o,f,a); go(&q,t,u); double x=0,y=0; for(int m=0;m<M;m++){ x+=u[m]*u[m]; y+=(u[m]-o[m])*(u[m]-o[m]); } A+=(x-A)/8; E+=(y-E)/8; if(A>2*E){ if(!run&&first<0) first=j; run++; if(run>best) best=run; } else run=0; }
        printf(" %.2f/%d", inside(&b,&k,&w,&W0,&q),best); (void)first; }
    printf("\n"); return 0;
}
