/* gap SEED : the same question for the life before the room (after the nursery only), as a measure for 'after' */
#define main shelf_main
#include "shelf.c"
#undef main
int main(int argc,char**v){ uint64_t seed=strtoull(v[1],0,10); NEW=4; OLD=4; KN=8; K=12; k=LAW; w=HAND; seedr(dq,77); static Life X; grow(&X,seed,(seed-2001)%2==0,0,30); double loud=0; for(int t=0;t<2272;t++){ look(&X.b,&k,&w,&X.W,0,OK,1,h,o,f,a); if(t>=454) for(int m=0;m<M;m++) loud+=o[m]*o[m]/M/1818; } printf("%llu loud %.3f\n",(unsigned long long)seed,loud); return 0; }
