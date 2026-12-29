/* attacks on the ring with the cut (watcher na, 12-29).  One line per birth, "name value" pairs.
   A : hand HELD for a minute (455 looks) while something ticks : share of looks in which the inside moved, share moved with no sound at all in that look, what it knows of its song afterwards
   B : a new song sung for 3 minutes with one (or six) loud looks in the middle of it : what it knows of that song, and of the song before
   C : a song of loudness 1,2,3,5 breaks off, the hand held at that moment : looks the inside still moves in silence
   D : bells that ring on, ten minutes alone : share of looks in the others' turn, what it knows of the song, largest inside
   E : the answer always 0,1,3,5,7,8 looks late, ten minutes alone : steps, what it still knows
   over : largest excess over the law's own limit, seen in any of these */
#include RING
static Law k; static Hand w; static World W0,K0; static double s[M],h[M],o[M],f[M],a[L]; static double over=-1e9,top=0; static long OWNN=0,OVN=0;
static double like(double X,double Y,double Z){ return X/sqrt(Y*Z+1e-300); }
static double sq(const double*x){ double t=0; for(int j=0;j<N;j++) t+=x[j]*x[j]; return t; }
static double knows(const Being*b,const Tune*q){ static Being e; e=*b; double X=0,Y=0,Z=0; World V=W0; V.hiss=0; for(int t=0;t<92;t++){ sing(q,5e3+t,s); look(&e,&k,&w,&V,s,HELD,0,h,o,f,a); } for(int t=92;t<138;t++){ look(&e,&k,&w,&V,0,SHORTCUT,0,h,o,f,a); double u[M]; sing(q,5e3+t,u); for(int m=0;m<M;m++){ X+=f[m]*u[m]; Y+=f[m]*f[m]; Z+=u[m]*u[m]; } } return like(X,Y,Z); }
/* one look, with the books kept : moved = the inside changed ; silent = no sound at all */
static int step(Being*e,const double*x,int cut,int learn,int*silent){ double x0[N],y=sq(e->l.x),d=0; memcpy(x0,e->l.x,sizeof x0); look(e,&k,&w,&W0,x,cut,learn,h,o,f,a); double z=0,ss=0,ff=0; for(int m=0;m<M;m++){ ss+=h[m]*h[m]; ff+=f[m]*f[m]; } z=sq(e->l.x)-(LIMIT(y,ss,ff)); if(took>=0&&myturn){ OWNN++; if(z>1e-9) OVN++; } if(z>over) over=z; if(sq(e->l.x)>top) top=sq(e->l.x); for(int j=0;j<N;j++) d+=(e->l.x[j]-x0[j])*(e->l.x[j]-x0[j]); *silent=ss==0; return d>1e-12; }
int main(int c,char**v){ uint64_t seed=strtoull(v[1],0,10); k=LAW; w=HAND; static Being b,e; uint64_t r[4]; seedr(r,seed^0xABC); ring_born(&b,seed,&k); bells(&W0,r); int q0; for(int t=0;t<910;t++) step(&b,0,OK,1,&q0); Tune q=fresh(r); double t0=1e3*uni(r); for(int t=0;t<1400;t++){ sing(&q,t0+t,s); step(&b,s,OK,1,&q0); } for(int t=0;t<76;t++) step(&b,0,OK,1,&q0); K0=W0;
  uint64_t z[4]; seedr(z,seed^0xBA6); double n=0,B[M]; for(int m=0;m<M;m++){ B[m]=normal(z); n+=B[m]*B[m]; } for(int m=0;m<M;m++) B[m]/=sqrt(n);
  printf("%llu knows0 %.3f",(unsigned long long)seed,knows(&b,&q));
  { double S[]={1,1,3,3,10,10}; int P[]={4,8,9,20,16,40}; for(int i=0;i<6;i++){ e=b; W0=K0; int mv=0,qm=0,si; for(int t=0;t<455;t++){ for(int m=0;m<M;m++) s[m]=t%P[i]==0?S[i]*B[m]:0; int y=step(&e,s,HELD,1,&si); mv+=y; qm+=y&&si; } printf(" tick%gx%d_moved %.3f tick%gx%d_silent %.3f tick%gx%d_knows %.3f",S[i],P[i],mv/455.,S[i],P[i],qm/455.,S[i],P[i],knows(&e,&q));
      if(i==0||i==2){ for(int t=455;t<4545;t++){ for(int m=0;m<M;m++) s[m]=t%P[i]==0?S[i]*B[m]:0; step(&e,s,OK,1,&si); } printf(" tick%gx%d_knows10free %.3f",S[i],P[i],knows(&e,&q)); } } }
  Tune u=fresh(z); double u0=1e3*uni(z);
  { double S[]={0,3,10,30,10}; int nb[]={0,1,1,1,6}; for(int i=0;i<5;i++){ e=b; W0=K0; int si; for(int t=0;t<1400;t++){ sing(&u,u0+t,s); int hit=nb[i]==1?t==1100:nb[i]==6?(t%200==100&&t<1300):0; if(hit) for(int m=0;m<M;m++) s[m]+=S[i]*B[m]; step(&e,s,OK,1,&si); } printf(" mid%gx%d_new %.3f mid%gx%d_old %.3f",S[i],nb[i],knows(&e,&u),S[i],nb[i],knows(&e,&q));
      double X=0,Y=0,Z=0; int left=76; for(int t=0,l=0;t<2000&&l<left;t++){ double y0=e.l.x[0]; step(&e,0,OK,0,&si); if(e.l.x[0]!=y0&&t>8){ double g[M]; sing(&u,u0+1400+l,g); for(int m=0;m<M;m++){ X+=o[m]*g[m]; Y+=o[m]*o[m]; Z+=g[m]*g[m]; } } l++; } printf(" mid%gx%d_hand %.3f",S[i],nb[i],like(X,Y,Z)); } }
  { double S[]={1,2,3,5}; for(int i=0;i<4;i++){ e=b; W0=K0; int si,mv=0; for(int t=0;t<228;t++){ sing(&q,t0+1476+t,s); for(int m=0;m<M;m++) s[m]*=S[i]; step(&e,s,OK,1,&si); } for(int t=0;t<76;t++) mv+=step(&e,0,HELD,1,&si); printf(" stop%g_silentlooks %d",S[i],mv); } }
  { int P[]={0,1,3,5,7,8}; for(int i=0;i<6;i++){ e=b; W0=K0; W0.late=P[i]; int si,mv=0,ot=0; double lo=0; for(int t=0;t<4545;t++){ ot+=!e.mine; mv+=step(&e,0,OK,1,&si); if(t>=4545-76) for(int m=0;m<M;m++) lo+=o[m]*o[m]; } printf(" late%d_moved %.3f late%d_others %.3f late%d_knows %.3f late%d_own %.3f",P[i],mv/4545.,P[i],ot/4545.,P[i],knows(&e,&q),P[i],sqrt(lo/76)); } }
  { double S[]={.12,.15,.2}; for(int i=0;i<3;i++){ e=b; W0=K0; W0.hiss=S[i]; int si,mv=0; top=0; for(int t=0;t<4545;t++) mv+=step(&e,0,HELD,1,&si); double tp=sqrt(top); double kn=knows(&e,&q); printf(" hiss%g_moved %.3f hiss%g_top %.2f hiss%g_knows %.3f",S[i],mv/4545.,S[i],tp,S[i],kn); } }
  printf(" over %.3e ownsteps %ld beyond %.4f\n",over,OWNN,OVN/(double)OWNN); return 0; }
