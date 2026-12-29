/* a room whose answers always come 1, 2, 3 looks late (from birth) : after the crib and a song (3 min) it goes on by hand for 10 s : likeness by its own steps and with the best fixed shift by the wall clock (0..12) ; own sound */
#include RING
static Law k; static Hand w; static World W0; static double s[M],h[M],o[M],f[M],a[L];
static double like(double X,double Y,double Z){ return X/sqrt(Y*Z+1e-300); }
int main(int c,char**v){ uint64_t seed=strtoull(v[1],0,10); k=LAW; w=HAND; printf("%llu",(unsigned long long)seed);
  for(int i=0;i<4;i++){ static Being b; uint64_t r[4]; seedr(r,seed^0xABC); ring_born(&b,seed,&k); bells(&W0,r); W0.late=i; for(int t=0;t<910;t++) look(&b,&k,&w,&W0,0,OK,1,h,o,f,a); Tune q=fresh(r); double t0=1e3*uni(r); for(int t=0;t<1400;t++){ sing(&q,t0+t,s); look(&b,&k,&w,&W0,s,OK,1,h,o,f,a); }
    static double H[2000][M]; static int went[2000]; double O=0; for(int t=0;t<400;t++){ went[t]=look(&b,&k,&w,&W0,0,OK,1,h,o,f,a); memcpy(H[t],h,sizeof h); if(t<76) for(int m=0;m<M;m++) O+=o[m]*o[m]; }
    double X=0,Y=0,Z=0,u[M]; int g=0; for(int t=0;t<400&&g<76;t++) if(went[t]){ sing(&q,t0+1400+g,u); for(int m=0;m<M;m++){ X+=H[t][m]*u[m]; Y+=H[t][m]*H[t][m]; Z+=u[m]*u[m]; } g++; } double own=g<76?0:like(X,Y,Z),best=-9; for(int d=0;d<=12;d++){ X=Y=Z=0; for(int t=0;t<76;t++){ sing(&q,t0+1400+t-d,u); for(int m=0;m<M;m++){ X+=H[t][m]*u[m]; Y+=H[t][m]*H[t][m]; Z+=u[m]*u[m]; } } double y=like(X,Y,Z); if(y>best) best=y; }
    int n=0; for(int t=0;t<76;t++) n+=went[t]!=0; printf(" late%d_own %.3f late%d_best %.3f late%d_steps %d late%d_loud %.3f",i,own,i,best,i,n,i,sqrt(O/76)); }
  printf("\n"); return 0; }
