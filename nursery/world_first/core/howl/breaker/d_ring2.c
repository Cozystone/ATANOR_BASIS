/* ring2 SEED : is the machine built as the design says?  crib 2 min, a tune sung 3 min, 20 s of its own playing; then every property on copies. one line of numbers a birth */
#ifndef RING
#define RING "d_howl.h"
#endif
#include RING
static Law k; static Hand w; static World W0; static double s[M],h[M],o[M],f[M],a[L];
static double like(double X,double Y,double Z){ return X/sqrt(Y*Z+1e-300); }
/* let it live n looks; path = how far the inside travels */
static double live(Being*e,int n,int cut,const Tune*q,double t0,double*sound){ double path=0,u=0; for(int t=0;t<n;t++){ double x0[N]; memcpy(x0,e->l.x,sizeof x0); if(q) sing(q,t0+t,s); look(e,&k,&w,&W0,q?s:0,cut,1,h,o,f,a); double d=0; for(int j=0;j<N;j++) d+=(e->l.x[j]-x0[j])*(e->l.x[j]-x0[j]); path+=sqrt(d); for(int m=0;m<M;m++) u+=o[m]*o[m]; } if(sound) *sound=sqrt(u/n); return path; }
/* n looks of playing alone, against tune q from place t on (inner time) */
static double plays(Being*e,int n,const Tune*q,double t,int*wait){ double X=0,Y=0,Z=0; int g=0; *wait=0; for(int i=0;i<20*n&&g<n;i++){ const int turn=e->mine; if(!turn) ++*wait; if(!look(e,&k,&w,&W0,0,OK,1,h,o,f,a)) continue; double u[M]; sing(q,t+g,u); if(turn) for(int m=0;m<M;m++){ X+=h[m]*u[m]; Y+=h[m]*h[m]; Z+=u[m]*u[m]; } g++; } return like(X,Y,Z); }
static double twin(Being*e,Being*g,int n){ double X=0,Y=0,Z=0; int i=0,j=0; static double U[20000][M],V[20000][M]; for(int t=0;t<20*n&&i<n;t++) if(look(e,&k,&w,&W0,0,OK,1,h,o,f,a)) memcpy(U[i++],h,sizeof h); for(int t=0;t<20*n&&j<n;t++) if(look(g,&k,&w,&W0,0,OK,1,h,o,f,a)) memcpy(V[j++],h,sizeof h); int z=i<j?i:j; for(int t=0;t<z;t++) for(int m=0;m<M;m++){ X+=U[t][m]*V[t][m]; Y+=U[t][m]*U[t][m]; Z+=V[t][m]*V[t][m]; } return z<n?0:like(X,Y,Z); }
static double teeth(const Being*b){ double z=0,y=0; for(int m=0;m<M;m++) for(int l=0;l<L;l++){ double u=0; for(int i=0;i<LAGS;i++) u+=b->D[m][i*L+l]; double d=u-W0.B[m][l]; z+=d*d; y+=W0.B[m][l]*W0.B[m][l]; } return sqrt(z/y); }
int main(int argc,char**v)
{
    uint64_t seed=strtoull(v[1],0,10); if(getenv("RANDF")) RANDF=1; if(getenv("NOCUT")) NOCUT=1; k=LAW; w=HAND; if(argc>2) w.wear=atof(v[2]); if(argc>3) w.theta=atof(v[3]); if(argc>4) w.tremble=atof(v[4]); static Being b,e,g; ring_born(&b,seed,&k); uint64_t r[4]; seedr(r,seed^0xABC); bells(&W0,r); if(argc>5) W0.late=atoi(v[5]); if(argc>6) W0.heavy=atof(v[6]); if(argc>7) W0.hiss=atof(v[7]); int wt; double u;
    long p0=0; for(int t=0;t<910;t++) p0+=look(&b,&k,&w,&W0,0,OK,1,h,o,f,a); double lm[L]={0}; e=b; for(int t=0;t<455;t++){ look(&e,&k,&w,&W0,0,OK,1,h,o,f,a); for(int l=0;l<L;l++) lm[l]+=a[l]*a[l]; } double tied=0,loose=0; for(int l=0;l<L;l++){ double y=0; for(int m=0;m<M;m++) y+=W0.B[m][l]*W0.B[m][l]; if(y>0) tied+=sqrt(lm[l]/455)/M; else loose+=sqrt(lm[l]/455)/(L-M); }
    printf("%llu teeth %.4f pass %.3f tied %.3f loose %.3f",(unsigned long long)seed,teeth(&b),p0/910.,tied,loose);
    Tune q=fresh(r),q2=fresh(r); double t0=1e3*uni(r); for(int t=0;t<1400;t++){ sing(&q,t0+t,s); look(&b,&k,&w,&W0,s,OK,1,h,o,f,a); if(t%512==0) even(&b.l); }
    e=b; live(&e,76,OK,&q,t0+1400,&u); printf(" rests %.3f teethsung %.4f",u,teeth(&b));                                                          /* others sing what it knows: loudness of its own hand */
    e=b; live(&e,76,OK,&q2,0,&u); printf(" restsnew %.3f",u);                                                               /* others sing something new */
    e=b; printf(" on10 %.3f",plays(&e,76,&q,t0+1400,&wt)); printf(" gap %d",wt); printf(" on30 %.3f",plays(&e,151,&q,t0+1476,&wt)); printf(" on60 %.3f",plays(&e,228,&q,t0+1627,&wt));
    live(&b,150,OK,0,0,0); e=b; double run=live(&e,455,OK,0,0,0); int cc[]={HELD,TEETH,DUMB,EAR,MEMORY,SHORTCUT}; const char*cn[]={"held","teethout","toyaway","earstop","wiresout","oldheld"}; for(int i=0;i<6;i++){ e=b; printf(" %s %.4f",cn[i],live(&e,455,cc[i],0,0,0)/run); }
    int hold[]={76,455,4545,27273}; for(int i=0;i<4;i++){ e=b; g=b; live(&e,hold[i],HELD,0,0,0); printf(" hold%d %.3f",hold[i],twin(&e,&g,76)); }                                                                       /* held for 10 s, 1 min, 10 min, an hour; then the next 10 s against the twin never held */
    for(int i=0;i<4;i++){ e=b; g=b; live(&e,hold[i],EAR,0,0,0); if(i==2) printf(" deaf%d %.3f",hold[i],twin(&e,&g,76)); }
    e=b; live(&e,76,OK,&q,t0+5000,0); printf(" lead %.3f",plays(&e,76,&q,t0+5076,&wt));                                          /* a parent takes the tune up at another place for 10 s: does it go on from there? */
    e=b; { Being z=b; live(&z,76,OK,&q,t0+5000,0); w.sign=-1; int wx; double X=0,Y=0,Z=0; long g=0; live(&z,60,OK,0,0,0); for(int i=0;i<455;i++) g+=look(&z,&k,&w,&W0,0,OK,1,h,o,f,a); printf(" minuspass %.3f",g/455.); z=b; live(&z,76,OK,&q,t0+5000,0); printf(" minuslead %.3f",plays(&z,76,&q,t0+5076,&wx)); w.sign=1; (void)X; (void)Y; (void)Z; }   /* the hand turned round: it makes the opposite of what was foretold */
    { double S[M][L]; memcpy(S,W0.B,sizeof S); e=b; for(int m=0;m<M;m++) for(int l=0;l<L;l++) W0.B[m][l]=S[m][(l+1)%L]; int t; for(t=0;t<9000;t++){ look(&e,&k,&w,&W0,0,OK,1,h,o,f,a); if(teeth(&e)<.05&&e.mine) break; } printf(" newbells %.1f",t*.132); live(&e,60,OK,0,0,0); long p=0; for(int i=0;i<455;i++) p+=look(&e,&k,&w,&W0,0,OK,1,h,o,f,a); printf(" then %.3f",p/455.); 
      e=b; long z=0; double lou=0; for(int i=0;i<4545;i++){ int y=look(&e,&k,&w,&W0,0,OK,0,h,o,f,a); if(i>=4090){ z+=y; for(int m=0;m<M;m++) lou+=o[m]*o[m]; } } printf(" nolearnpass %.3f nolearnloud %.3f",z/455.,sqrt(lou/455)); double te=teeth(&e); printf(" nolearnteeth %.3f",te); memcpy(W0.B,S,sizeof S); }   /* new bells and no learning: ten minutes later */
    { static Being A1,A2; static World V; double mv[L],sm[M],ow[M]; uint64_t rr[4]; seedr(rr,seed^0xABC); ring_born(&A1,seed,&k); ring_born(&A2,seed^0x77,&k); bells(&V,rr); long mi=0,ps=0; double lo2=0; for(int t=0;t<9000;t++){ look(&A2,&k,&w,&V,0,OK,1,0,ow,0,mv); memcpy(sm,ow,sizeof sm); World dumb=V; int y=look(&A1,&k,&w,&dumb,sm,DUMB,1,h,o,f,a); if(t>=8545){ mi+=A1.mine; ps+=y; for(int m=0;m<M;m++) lo2+=h[m]*h[m]; } } printf(" othersturn %.3f otherspass %.3f othersloud %.3f",1-mi/455.,ps/455.,sqrt(lo2/455)); }   /* its toy obeys somebody else's hand all the time */
    printf("\n"); return 0;
}
