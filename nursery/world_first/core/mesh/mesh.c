/* Do the gears mesh?  No body.  One of two tunes plays.  Now and then something knocks.  One second later a light flashes: left if the first tune plays, right if the second does.
   Neither the tune alone nor the knock alone says which light.  Asked on a copy that does not learn: at the flash, is the light it foretells the right one?  Chance 50 %.
   mesh DAYS SEED BEND SLOPE REST LAW  */
#include <stdio.h>
#include <stdlib.h>
#include "loopm.h"
#define TAU 6.283185307179586
typedef struct { double f[3],c[3][4],s[3][4]; } Tune;
static Tune fresh(uint64_t*r){ Tune q; double p=0; for(int j=0;j<3;j++){ q.f[j]=TAU*exp(log(1/24.)+uni(r)*(log(1/5.)-log(1/24.))); for(int m=0;m<4;m++){ q.c[j][m]=normal(r); q.s[j][m]=normal(r); p+=q.c[j][m]*q.c[j][m]+q.s[j][m]*q.s[j][m]; } }
    p=.5/sqrt(p/8); for(int j=0;j<3;j++) for(int m=0;m<4;m++){ q.c[j][m]*=p; q.s[j][m]*=p; } return q; }
static void sing(const Tune*q,double t,double*s){ for(int m=0;m<4;m++) s[m]=0; for(int j=0;j<3;j++){ double a=cos(q->f[j]*t),b=sin(q->f[j]*t); for(int m=0;m<4;m++) s[m]+=q->c[j][m]*a+q->s[j][m]*b; } }
static FILE*DUMP=0; static double PRE[N];
static const double shape[3]={1,1,.5}; static int LAG=8; static double g_[M];
static double one_step(Loop*L,const Law*k,const double*s,unsigned open,int learn,double*said){ double a[N],n,g=foresee(L,k,a,&n); if(said) for(int m=0;m<M;m++) said[m]=dot(L->C[m],a); return take(L,k,a,g,n,s,open,learn); }
/* a stretch of n looks with tune w; asked: counts of right sides and mean foretold light on the right / the wrong side */
static void stretch(Loop*L,const Law*k,const Tune*q,int w,int n,uint64_t*r,int learn,double*right,double*all,double*good,double*bad)
{ double t0=1e4*uni(r),s[M],h[M]; int next=40+(int)(80*uni(r)),d=0; double acc=0; for(int t=0;t<n;t++){ sing(q,t0+t,s); s[4]=s[5]=s[6]=0; int u=t-next; if(u>=0&&u<3) s[4]=shape[u]; if(u>=LAG&&u<LAG+3) s[5+w]=shape[u-LAG];
    memcpy(PRE,L->x,sizeof PRE); one_step(L,k,s,0x7F,learn,h); if(u>=LAG&&u<LAG+3&&right){ if(u==LAG&&DUMP){ fwrite(&w,4,1,DUMP); fwrite(PRE,8,N,DUMP); } if(u==LAG){ acc=h[5+w]-h[6-w]; *good+=h[5+w]; *bad+=h[6-w]; } }      /* only what it foretells before the first glimpse of the light */ if(u==LAG+2){ if(right){ *right+=acc>0; *all+=1; acc=0; } next=t+40+(int)(80*uni(r)); } } (void)d; }
int main(int c,char**v)
{ double days=atof(v[1]); uint64_t seed=strtoull(v[2],0,10); BEND=atoi(v[3]); SLOPE=atof(v[4]); REST0=atof(v[5]); Law k=LAW; double lf=1e-5; if(c>6) sscanf(v[6],"%lf,%lf,%lf,%lf",&lf,&k.half,&k.quick,&k.trust); k.lam=1-lf; if(c>7) LAG=atoi(v[7]); if(getenv("TIRE")) TIRE=atof(getenv("TIRE")); if(getenv("RT")) REST_T=atof(getenv("RT"));
  static Loop L,Q; born(&L,seed,&k); uint64_t r[4],z[4]; seedr(r,seed^0xABCDEF); seedr(z,seed^0x123456); for(int i=0;i<N;i++) RESTB[i]=REST0*normal(r); Tune q[2]={fresh(r),fresh(r)}; int64_t day=654545,t=0,end=(int64_t)(days*day); double marks[]={.1,.25,.5,.65,1,1.65,2,3,5,10}; int mk=0;
  while(t<end){ if(t%day<day*2/3){ int w=uni(r)<.5; for(int part=0;part<3;part++){ stretch(&L,&k,&q[w],w,467,r,1,0,0,0,0); even(&L); } for(int i=0;i<400;i++) one_step(&L,&k,0,0,1,0); t+=1800; } else { for(int i=0;i<1800;i++) one_step(&L,&k,0,0,1,0); t+=1800; }
    double lv=level(&L); if(!(lv<1e6)){ printf("BROKE\n"); return 0; }
    if(mk<10&&t>=marks[mk]*day){ double a=0,b=0,g=0,h=0; for(int e=0;e<10;e++) for(int w=0;w<2;w++){ Q=L; for(int i=0;i<100;i++) one_step(&Q,&k,0,0,0,0); stretch(&Q,&k,&q[w],w,1000,z,0,&a,&b,&g,&h); }
      /* and does it still go on with a tune by itself? */ double like=0; for(int w=0;w<2;w++) for(int e=0;e<4;e++){ Q=L; double s[M]={0},hh[M],A=0,B=0,D=0,t0=1e4*uni(z); for(int u=0;u<92;u++){ sing(&q[w],t0+u,s); one_step(&Q,&k,s,0x7F,0,0); } for(int u=92;u<138;u++){ one_step(&Q,&k,0,0,0,hh); sing(&q[w],t0+u,s); for(int m=0;m<4;m++){ A+=hh[m]*s[m]; B+=hh[m]*hh[m]; D+=s[m]*s[m]; } } like+=A/sqrt(B*D+1e-300)/8; }
      printf("tire %g over %g | bend %d slope %s rest %s N %d seed %llu lag %d day %g | right light %.1f %% of %.0f | foretold on the right side %.3f, on the wrong side %.3f | tunes go on %.3f | level %.3f\n",TIRE,REST_T,BEND,v[4],v[5],N,(unsigned long long)seed,LAG,marks[mk],100*a/b,b,g/b,h/b,like,lv); fflush(stdout); mk++; } }
  if(getenv("DUMP")){ DUMP=fopen(getenv("DUMP"),"wb"); double a=0,b=0,g=0,h=0; for(int e=0;e<300;e++) for(int w=0;w<2;w++){ Q=L; for(int i=0;i<100;i++) one_step(&Q,&k,0,0,0,0); stretch(&Q,&k,&q[w],w,1000,z,0,&a,&b,&g,&h); } fclose(DUMP); }
  return 0; }
