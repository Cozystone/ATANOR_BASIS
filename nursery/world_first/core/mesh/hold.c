/* The loop with cells that are not all alike: H straight ones (they turn, as in the living loop) and N-H that bend (tanh), each with its own pace.  All in one net: every cell feeds the same foretelling, and what is foretold (or heard) goes back to every cell.
   Learnt: only the foretelling wires R, by the same least squares with slow forgetting.  Everything else is fixed before birth.   bend DAYS SEED H LOUD TURN REST SLOWEST FORGET  */
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <math.h>
#include <string.h>
#ifndef N
#define N 128
#endif
#define M 7
#define TAU 6.283185307179586
static inline uint64_t rol(uint64_t v,int k){ return (v<<k)|(v>>(64-k)); }
static inline uint64_t draw(uint64_t*s){ uint64_t a=s[0]+s[3],t=s[1]<<17; s[2]^=s[0]; s[3]^=s[1]; s[1]^=s[2]; s[0]^=s[3]; s[2]^=t; s[3]=rol(s[3],45); return a; }
static inline double uni(uint64_t*s){ return (draw(s)>>11)*0x1p-53; }
static double normal(uint64_t*s){ double u=uni(s)+1e-300,v=uni(s); return sqrt(-2*log(u))*cos(TAU*v); }
static void seedr(uint64_t*s,uint64_t k){ for(int i=0;i<4;i++){ k+=0x9E3779B97F4A7C15ull; uint64_t z=k; z=(z^(z>>30))*0xBF58476D1CE4E5B9ull; z=(z^(z>>27))*0x94D049BB133111EBull; s[i]=z^(z>>31); } }
typedef struct { double J[N][N],D[M][N],P[N][N],R[M][N],S[M][N],b[N],a[N],x[N]; uint64_t r[4],n; int H; } Loop;
static double QUICK=0,HALF=1e4,TRUST=0;      /* two speeds, as in the living loop: R is the whole, S its slow part */
static double LAM=1-1e-5,LOUD=5,TURN=1.2,REST=.5,SLOW=50,TREMBLE=1e-3;
static void orth(double*A,int rows,int cols,int stride,uint64_t*r){ for(int i=0;i<rows;i++){ double*c=A+i*stride; for(int j=0;j<cols;j++) c[j]=normal(r); for(int o=0;o<i;o++){ double*d=A+o*stride,t=0; for(int j=0;j<cols;j++) t+=c[j]*d[j]; for(int j=0;j<cols;j++) c[j]-=t*d[j]; } double t=0; for(int j=0;j<cols;j++) t+=c[j]*c[j]; t=1/sqrt(t); for(int j=0;j<cols;j++) c[j]*=t; } }
static void born(Loop*L,uint64_t seed,int H)
{ memset(L,0,sizeof*L); seedr(L->r,seed); L->H=H; uint64_t*r=L->r; int B=N-H;
  if(H>0){ orth(&L->J[0][0],H,H,N,r); orth(&L->D[0][0],M,H,N,r); }                                   /* the straight ones turn among themselves; the senses sit in seven directions of them */
  for(int i=H;i<N;i++){ for(int j=0;j<N;j++) L->J[i][j]=TURN*normal(r)/sqrt(N)/ (j<H? .5:1); L->b[i]=REST*normal(r); L->a[i]=exp(-uni(r)*log(SLOW)); for(int m=0;m<M;m++) L->D[m][i]=LOUD*normal(r)/sqrt(B); }
  for(int i=0;i<N;i++) L->P[i][i]=1/(1e-2*N*.25); }
static inline double dot(const double*a,const double*b){ double t=0; for(int j=0;j<N;j++) t+=a[j]*b[j]; return t; }
static void look(Loop*L,const double*s,int open,int learn,double*said)
{ double f[M],h[M]; for(int m=0;m<M;m++) f[m]=dot(L->R[m],L->x); if(said) memcpy(said,f,sizeof f);
  if(open&&learn){ double q[N],r=0,es=0,e2[M],il=1/LAM; for(int i=0;i<N;i++){ q[i]=dot(L->P[i],L->x); r+=q[i]*L->x[i]; } for(int m=0;m<M;m++){ e2[m]=s[m]-(QUICK>0?dot(L->S[m],L->x):f[m]); es+=e2[m]*e2[m]; }
    double h1=TRUST>0?1/(1+es/M/.25/TRUST):1,g=h1/(LAM+h1*r),all=r/(1+r); if(all<QUICK) all=QUICK;
    for(int m=0;m<M;m++){ double t=(s[m]-f[m])*(QUICK>0?all/(r+1e-300):g),u=e2[m]*g; for(int j=0;j<N;j++){ L->R[m][j]+=t*q[j]; L->S[m][j]+=u*q[j]; } }
    if(QUICK>0&&++L->n%64==0){ double z=1-pow(.5,64/HALF); for(int m=0;m<M;m++) for(int j=0;j<N;j++) L->R[m][j]-=z*(L->R[m][j]-L->S[m][j]); } for(int i=0;i<N;i++){ double z=g*q[i],*p=L->P[i]; for(int j=0;j<N;j++) p[j]=(p[j]-z*q[j])*il; } }
  for(int m=0;m<M;m++){ h[m]=open?s[m]:f[m]; if(h[m]>2) h[m]=2; if(h[m]<-2) h[m]=-2; }
  int H=L->H; double y[N]; for(int i=0;i<N;i++) y[i]=dot(L->J[i],L->x);
  for(int m=0;m<M;m++){ const double*d=L->D[m]; double t=h[m]; if(H>0){ double c=0; for(int j=0;j<H;j++) c+=d[j]*y[j]; for(int j=0;j<H;j++) y[j]+=(t-c)*d[j]; } for(int j=H;j<N;j++) y[j]+=t*d[j]; }
  for(int i=H;i<N;i++) y[i]=L->x[i]+L->a[i]*(tanh(y[i]+L->b[i])-L->x[i]);
  for(int i=0;i<N;i++) L->x[i]=y[i]+TREMBLE*3.4641016*(uni(L->r)-.5); }
static void even(Loop*L){ for(int i=0;i<N;i++) for(int j=0;j<i;j++){ double t=.5*(L->P[i][j]+L->P[j][i]); L->P[i][j]=L->P[j][i]=t; } }
typedef struct { double f[3],c[3][4],s[3][4]; } Tune;
static Tune fresh(uint64_t*r){ Tune q; double p=0; for(int j=0;j<3;j++){ q.f[j]=TAU*exp(log(1/24.)+uni(r)*(log(1/5.)-log(1/24.))); for(int m=0;m<4;m++){ q.c[j][m]=normal(r); q.s[j][m]=normal(r); p+=q.c[j][m]*q.c[j][m]+q.s[j][m]*q.s[j][m]; } }
    p=.5/sqrt(p/8); for(int j=0;j<3;j++) for(int m=0;m<4;m++){ q.c[j][m]*=p; q.s[j][m]*=p; } return q; }
static void sing(const Tune*q,double t,double*s){ for(int m=0;m<4;m++) s[m]=0; for(int j=0;j<3;j++){ double a=cos(q->f[j]*t),b=sin(q->f[j]*t); for(int m=0;m<4;m++) s[m]+=q->c[j][m]*a+q->s[j][m]*b; } }
static double DD[2][1000];
static const double shape[3]={1,1,.5}; enum{LAG=8};
/* HOLD: a light flashes left or right.  Then a tune plays for a while (D0 to D1 looks) and says nothing about it.  Then something knocks, and one second later the same side flashes again.
   What has to be carried over the gap is in no sense at all during the gap. */
static int D0=10,D1=20,NOJ=0;
static void stretch(Loop*L,const Tune*qs,int n,uint64_t*r,int learn,double*st)
{ int t=0; while(t<n){ int w=uni(r)<.5,k=8+D0+(int)((D1-D0+1)*uni(r)),len=k+LAG+8; const Tune*q=qs+(uni(r)<.5); double t0=1e4*uni(r),s[M],h[M]; for(int i=0;i<len;i++,t++){ sing(q,t0+i,s); s[4]=s[5]=s[6]=0; if(i>=5&&i<8) s[5+w]=shape[i-5]; int u=i-k; if(u>=0&&u<3) s[4]=shape[u]; if(u>=LAG&&u<LAG+3) s[5+w]=shape[u-LAG];
    look(L,s,1,learn,h); if(u==LAG&&st){ int e=(int)st[4+w]; if(e<1000) DD[w][e]=h[5]-h[6]; st[4+w]+=1; st[0]+=h[5+w]>h[6-w]; st[1]+=1; st[2]+=h[5+w]; st[3]+=h[6-w]; } } } }
static double goes(const Loop*L,const Tune*q,uint64_t*z){ static Loop Q; double like=0; for(int e=0;e<4;e++){ Q=*L; double s[M]={0},h[M],A=0,B=0,D=0,t0=1e4*uni(z); for(int u=0;u<92;u++){ sing(q,t0+u,s); look(&Q,s,1,0,0); } for(int u=92;u<138;u++){ look(&Q,0,0,0,h); sing(q,t0+u,s); for(int m=0;m<4;m++){ A+=h[m]*s[m]; B+=h[m]*h[m]; D+=s[m]*s[m]; } } like+=A/sqrt(B*D+1e-300)/4; } return like; }
int main(int c,char**v)
{ double days=atof(v[1]); uint64_t seed=strtoull(v[2],0,10); int H=atoi(v[3]); LOUD=atof(v[4]); TURN=atof(v[5]); REST=atof(v[6]); SLOW=atof(v[7]); LAM=1-atof(v[8]); if(c>9) TREMBLE=atof(v[9]); if(getenv("QUICK")) QUICK=atof(getenv("QUICK")); if(getenv("TRUST")) TRUST=atof(getenv("TRUST")); if(getenv("HALF")) HALF=atof(getenv("HALF"));
  if(getenv("D0")) D0=atoi(getenv("D0")); if(getenv("D1")) D1=atoi(getenv("D1")); static Loop L,Q; born(&L,seed,H); if(getenv("NOJ")) for(int i=H;i<N;i++) memset(L.J[i],0,sizeof L.J[i]); uint64_t r[4],z[4]; seedr(r,seed^0xABCDEF); seedr(z,seed^0x123456); Tune q[2]={fresh(r),fresh(r)}; int64_t day=654545,t=0,end=(int64_t)(days*day); double marks[]={.1,.25,.5,.65,1,1.65,2,3,5,10}; int mk=0;
  while(t<end){ if(t%day<day*2/3){ for(int part=0;part<3;part++){ stretch(&L,q,467,r,1,0); even(&L); } for(int i=0;i<400;i++) look(&L,0,0,0,0); t+=1800; } else { for(int i=0;i<1800;i++) look(&L,0,0,0,0); t+=1800; }
    double lv=dot(L.x,L.x)/N; if(!(lv<1e6)){ printf("BROKE\n"); return 0; }
    if(mk<10&&t>=marks[mk]*day){ double st[6]={0}; for(int e=0;e<20;e++){ Q=L; for(int i=0;i<100;i++) look(&Q,0,0,0,0); stretch(&Q,q,4000,z,0,st); }
      double mid=0,fair=0; for(int w=0;w<2;w++){ double t=0; for(int i=0;i<st[4+w];i++) t+=DD[w][i]; mid+=t/st[4+w]/2; } for(int w=0;w<2;w++) for(int i=0;i<st[4+w];i++) fair+=((DD[w][i]>mid)==(w==0))/st[4+w]/2;      /* the same without its habit for one side */
      double old=0,nw=0,nv=0; for(int w=0;w<2;w++) old+=goes(&L,&q[w],z)/2; for(int e=0;e<4;e++){ Tune f=fresh(z); nv+=goes(&L,&f,z)/4; Q=L; double s[M]={0},t0=1e4*uni(z); for(int u=0;u<1400;u++){ sing(&f,t0+u,s); look(&Q,s,1,1,0); } nw+=goes(&Q,&f,z)/4; }
      printf("gap %d-%d looks | quick %g trust %g | N %d straight %d loud %s turn %s rest %s slowest %s forget %s seed %llu day %g | right light %.1f %% (side habit taken away %.1f %%) of %.0f, foretold right %.2f wrong %.2f | goes on: its two tunes %.2f, brand-new %.2f, never %.2f | level %.2f\n",D0,D1,QUICK,TRUST,N,H,v[4],v[5],v[6],v[7],v[8],(unsigned long long)seed,marks[mk],100*st[0]/st[1],100*fair,st[1],st[2]/st[1],st[3]/st[1],old,nw,nv,lv); fflush(stdout); mk++; } }
  return 0; }
