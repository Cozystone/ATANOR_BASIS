/* gap2 SEED TRICK HOW : own playing alone after an hour in the room: HOW 0 = toys by lot, hand held ; 1 = its own life (GEAR as built) */
#define main shelf_main
#include "shelf.c"
#undef main
int main(int argc,char**v){ uint64_t seed=strtoull(v[1],0,10); TRICK=atoi(v[2]); int how=atoi(v[3]); NEW=4; OLD=4; KN=8; K=12; KEEP=.0125; H0=152; THR=.1; k=LAW; w=HAND; seedr(dq,77); static Life X; grow(&X,seed,(seed-2001)%2==0,0,30); Sum z={0}; const long T=27272;
    if(how) own(&X,T,1,OK,0,&z,1LL<<60); else { uint64_t rl[4]; seedr(rl,seed^0x777^SALT); int c=0; for(long t=0;t<T;t++){ double u[M]; if(t%H0==0) c=lot(rl,K); play(&X,c,u); look(&X.b,&k,&w,&X.W,u,HELD,1,h,o,f,a); if(t%512==0) even(&X.b.l); } }
    double loud=0; for(int t=0;t<2272;t++){ look(&X.b,&k,&w,&X.W,0,OK,1,h,o,f,a); if(t>=454) for(int m=0;m<M;m++) loud+=o[m]*o[m]/M/1818; } printf("%llu loud %.3f\n",(unsigned long long)seed,loud); return 0; }
