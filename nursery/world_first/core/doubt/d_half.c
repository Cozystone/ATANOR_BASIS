/* Watcher NA, 2026-12-29.  (d_half.c : d_year.c with the half-tune question of year6.c, longer and shorter listening, and how wrong it is.)  The life of year4.c, the same births, the same draws, the same exam (checked: same numbers), with
     inside : 0 grown as born() makes it ; 1 tape ; 4 the first random wires made loss-free in one stroke, no growing ; 5 N/2 two-cell pendulums, periods evenly spread on a log scale 5..24, random ears
     eps    : the rule that turns the level toward the set level while the ear is shut (1e-3 in the sheet ; 0 = rule taken away)
   and with questions that year4.c does not ask, on the same thrown-away copies, with a random stream of their own:
     half   : only channels 0 and 1 are heard for 12 s, nothing learnt ; how like the truth is what it says about channels 2 and 3 (last 6 s).  Nobody can know this of a tune never heard.
     free   : the usual question, but the learning is left on during the 12 s that are heard, as it always is in its life ; asked of the staples, of tunes never heard, and of a NEWBORN loop of the same birth that has heard nothing at all
   d_year key=value ... */
#include <stdio.h>
#include <stdlib.h>
#include "loop3.h"
#include <omp.h>
#define TAU 6.283185307179586
typedef struct { double f[3],c[3][M],s[3][M]; } Tune;
static Tune fresh(uint64_t*r){ Tune q; double p=0; for(int j=0;j<3;j++){ q.f[j]=TAU*exp(log(1/24.)+uni(r)*(log(1/5.)-log(1/24.))); for(int m=0;m<M;m++){ q.c[j][m]=normal(r); q.s[j][m]=normal(r); p+=q.c[j][m]*q.c[j][m]+q.s[j][m]*q.s[j][m]; } }
    p=.5/sqrt(p/2/M); for(int j=0;j<3;j++) for(int m=0;m<M;m++){ q.c[j][m]*=p; q.s[j][m]*=p; } return q; }
static void sing(const Tune*q,double t,double*s){ for(int m=0;m<M;m++) s[m]=0; for(int j=0;j<3;j++){ double a=cos(q->f[j]*t),b=sin(q->f[j]*t); for(int m=0;m<M;m++) s[m]+=q->c[j][m]*a+q->s[j][m]*b; } }
static int INSIDE=0,HALFQ=1,WIPE=0,SPREADK=0,PART=0; static Law k;
static void nearest_turn(double A[N][N]){ static _Thread_local double X[N][2*N],Y[N][N]; for(int it=0;it<60;it++){ for(int i=0;i<N;i++){ for(int j=0;j<N;j++){ X[i][j]=A[i][j]; X[i][N+j]=(i==j); } }
      for(int c=0;c<N;c++){ int b=c; for(int i=c+1;i<N;i++) if(fabs(X[i][c])>fabs(X[b][c])) b=i; if(b!=c) for(int j=0;j<2*N;j++){ double t=X[b][j]; X[b][j]=X[c][j]; X[c][j]=t; } double d=1/X[c][c]; for(int j=0;j<2*N;j++) X[c][j]*=d; for(int i=0;i<N;i++) if(i!=c&&X[i][c]!=0){ double f=X[i][c]; for(int j=c;j<2*N;j++) X[i][j]-=f*X[c][j]; } }
      double g=0,ni=0,na=0; for(int i=0;i<N;i++) for(int j=0;j<N;j++){ Y[i][j]=X[j][N+i]; ni+=Y[i][j]*Y[i][j]; na+=A[i][j]*A[i][j]; } double z=it<8?sqrt(sqrt(ni/na)):1; for(int i=0;i<N;i++) for(int j=0;j<N;j++){ double t=.5*(z*A[i][j]+Y[i][j]/z); g+=fabs(t-A[i][j]); A[i][j]=t; } if(g<1e-11*N*N) break; } }
static void inside(Loop*L,uint64_t seed)
{   if(INSIDE==0) return; uint64_t r[4]; seedr(r,seed^0x51DE); memset(L->W,0,sizeof L->W);
    if(INSIDE==1){ memset(L->C,0,sizeof L->C); for(int i=0;i<N;i++) L->W[(i+1)%N][i]=1; for(int m=0;m<M;m++) L->C[m][m*(N/M)]=1; }
    if(INSIDE==4){ for(int i=0;i<N;i++) for(int j=0;j<N;j++) L->W[i][j]=(i==j)+normal(r)/sqrt(N); nearest_turn(L->W); }
    if(INSIDE==5) for(int l=0;l<N/2;l++){ double u=(l+.5)/(N/2),h=TAU/exp(log(5)+u*(log(24)-log(5))); L->W[2*l][2*l]=L->W[2*l+1][2*l+1]=cos(h); L->W[2*l][2*l+1]=-sin(h); L->W[2*l+1][2*l]=sin(h); }
    memcpy(L->S,L->W,sizeof L->S); }
static double exam(const Loop*L,Loop*E,const Tune*q,uint64_t*r,int learn)
{ *E=*L; double s[M],h[M],A=0,B=0,D=0,t0=1e4*uni(r); for(int t=0;t<92;t++){ sing(q,t0+t,s); look(E,&k,s,learn,0); }
  for(int t=92;t<138;t++){ look(E,&k,0,0,h); sing(q,t0+t,s); for(int m=0;m<M;m++){ A+=h[m]*s[m]; B+=h[m]*h[m]; D+=s[m]*s[m]; } } return A/sqrt(B*D+1e-300); }
/* the question of year6.c `fills`, word for word in what it does: two voices are heard for `cue` looks to find the place and 46 more that count; the other two are read from the loop's own foresight; both ways round.
   err: squared wrongness of what it says about the unheard voices, against saying nothing at all (1 = no better than silence) ; amp: loudness of what it says against the truth */
static double fills(const Loop*L,Loop*E,const Tune*q,uint64_t*r,int cue,double*err,double*amp)
{ double tot=0; for(int half=0;half<2;half++){ *E=*L; if(WIPE) for(int i=0;i<N;i++) E->x[i]=1e-3*normal(E->r); /* what was still ringing is wiped; only the wires are left */ double s[M],A=0,B=0,D=0,t0=1e4*uni(r); int o=half?0:2,o2=half?2:0; for(int t=0;t<cue+46;t++){ sing(q,t0+t,s); double a[N],n=0,h[M]; for(int i=0;i<N;i++){ double z=0; const double*w=E->W[i]; for(int j=0;j<N;j++) z+=w[j]*E->x[j]; a[i]=z; n+=z*z; } double g=sqrt((1+k.e/k.soft)/(1+n/N/k.soft)); for(int i=0;i<N;i++) a[i]*=g;
    double v[N]={0}; for(int m=0;m<M;m++){ h[m]=0; for(int j=0;j<N;j++) h[m]+=E->C[m][j]*a[j]; } for(int m=o2;m<o2+2;m++){ double e=s[m]-h[m]; for(int j=0;j<N;j++) v[j]+=E->C[m][j]*e; } for(int i=0;i<N;i++) E->x[i]=a[i]+v[i]+k.spark*3.4641016*(uni(E->r)-.5);
    if(t>=cue) for(int m=o;m<o+2;m++){ A+=h[m]*s[m]; B+=h[m]*h[m]; D+=s[m]*s[m]; } } tot+=A/sqrt(B*D+1e-300)/2; if(err) *err+=(B-2*A+D)/D/2; if(amp) *amp+=sqrt(B/D)/2; } return tot; }
/* the engineer's diagnostic of 11:37 (half_diag2.c, fillsK), copied : the same wires, but what the two open ears correct is spread over the whole state by a table of how unsure the state is */
static double fillsK(const Loop*L,Loop*E,const Tune*q,uint64_t*r,int cue,double*err,double*amp)
{ double (*S)[N]=malloc(sizeof(double)*N*N),(*A2)[N]=malloc(sizeof(double)*N*N),(*B2)[N]=malloc(sizeof(double)*N*N),tot=0;
  for(int half=0;half<2;half++){ *E=*L; if(WIPE) for(int i=0;i<N;i++) E->x[i]=1e-3*normal(E->r); if(PART==1) memcpy(E->W,E->S,sizeof E->W); /* 1: only the slow part of the wires is asked */ double s[M],a[N],Aa=0,Bb=0,Dd=0,t0=1e4*uni(r); int op=half?2:0,o=half?0:2;
    for(int i=0;i<N;i++) for(int j=0;j<N;j++) S[i][j]=(i==j)*k.e;
    for(int t=0;t<cue+46;t++){ sing(q,t0+t,s); double n=0;
        for(int i=0;i<N;i++){ double u=0; for(int j=0;j<N;j++) u+=E->W[i][j]*E->x[j]; a[i]=u; n+=u*u; }
        double g=sqrt((1+k.e/k.soft)/(1+n/N/k.soft)); for(int i=0;i<N;i++) a[i]*=g;
        for(int i=0;i<N;i++){ double*w=A2[i]; memset(w,0,sizeof(double)*N); for(int l=0;l<N;l++){ double u=E->W[i][l]*g; const double*p=S[l]; for(int j=0;j<N;j++) w[j]+=u*p[j]; } }
        for(int i=0;i<N;i++) for(int j=0;j<=i;j++){ double u=0; for(int l=0;l<N;l++) u+=A2[i][l]*E->W[j][l]; B2[i][j]=B2[j][i]=u*g+(i==j)*1e-3*k.e; }
        if(t>=cue) for(int m=o;m<o+2;m++){ double h=0; for(int j=0;j<N;j++) h+=E->C[m][j]*a[j]; Aa+=h*s[m]; Bb+=h*h; Dd+=s[m]*s[m]; }
        for(int m=op;m<op+2;m++){ double z[N],d=1e-6,y=s[m]; for(int i=0;i<N;i++){ double u=0; for(int j=0;j<N;j++) u+=B2[i][j]*E->C[m][j]; z[i]=u; d+=E->C[m][i]*u; y-=E->C[m][i]*a[i]; }
            for(int i=0;i<N;i++) a[i]+=z[i]/d*y; for(int i=0;i<N;i++) for(int j=0;j<N;j++) B2[i][j]-=z[i]*z[j]/d; }
        memcpy(S,B2,sizeof(double)*N*N); memcpy(E->x,a,sizeof a); }
    tot+=Aa/sqrt(Bb*Dd+1e-300)/2; if(err) *err+=(Bb-2*Aa+Dd)/Dd/2; if(amp) *amp+=sqrt(Bb/Dd)/2; }
  free(S); free(A2); free(B2); return tot; }
#define FILLS(...) (SPREADK?fillsK(__VA_ARGS__):fills(__VA_ARGS__))
#define MK 12
#define Q_ 14
static const double marks[MK]={.6,1,2.6,3,9.6,10,29.6,30,99.6,100,364.6,365};
int main(int c,char**v)
{   int lives=8,threads=4; uint64_t s0=2001; double days=10.1; k=(Law)LAW; k.lam=1-1e-5; k.how=7; k.half=1e4; k.quick=.05; k.trust=1e-4; k.sleep=0;
    for(int i=1;i<c;i++){ char*e=strchr(v[i],'='); if(!e) continue; *e=0; const char*n=v[i]; double x=atof(e+1);
        #define SET(name,var) if(!strcmp(n,name)) var=x;
        SET("lives",lives) if(!strcmp(n,"seed")) s0=strtoull(e+1,0,10); SET("inside",INSIDE) SET("wipe",WIPE) SET("spread",SPREADK) SET("part",PART) SET("how",k.how) SET("days",days) SET("eps",k.eps) SET("spark",k.spark) SET("threads",threads) if(!strcmp(n,"forget")) k.lam=1-x; SET("half",k.half) SET("quick",k.quick) SET("trust",k.trust) *e='='; }
    omp_set_num_threads(threads); static double R[256][MK][Q_]; static double lo[256],hi[256];
    #pragma omp parallel for schedule(dynamic)
    for(int b=0;b<lives;b++){ uint64_t seed=s0+b; Loop*L=malloc(sizeof(Loop)),*Q=malloc(sizeof(Loop)),*E=malloc(sizeof(Loop)),*New=malloc(sizeof(Loop)); born(L,seed,&k); inside(L,seed); *New=*L; uint64_t r[4],z[4],z2[4]; seedr(r,seed^0xABCDEF); seedr(z,seed^0x123456); seedr(z2,seed^0x777777);
        int64_t day=(int64_t)(86400/.132),end=(int64_t)(days*day),t=0; int mk=0,n=0; Tune known[5],last; for(int i=0;i<5;i++) known[i]=fresh(r); last=known[0]; double s[M]; lo[b]=9; hi[b]=0;
        while(t<end){
            if(t%day<day*2/3){ int j=n<5?n:(int)(uni(r)*10); n++; if(j>=5) last=fresh(r); const Tune*q=j<5?&known[j]:&last; double t0=1e4*uni(r); for(int i=0;i<1400;i++){ sing(q,t0+i,s); look(L,&k,s,1,0); } even(L); for(int i=0;i<400;i++) look(L,&k,0,1,0); t+=1800; }
            else { for(int i=0;i<1800;i++) look(L,&k,0,1,0); t+=1800; }
            double m=0; for(int i=0;i<200;i++){ look(L,&k,0,1,0); m+=level(L)/200; } t+=200; if(m<lo[b]) lo[b]=m; if(m>hi[b]) hi[b]=m; if(!(m<1e6)){ printf("BROKE seed %llu day %.2f\n",(unsigned long long)seed,t/(double)day); break; }
            if(mk<MK&&t>=marks[mk]*day){ double*o=R[b][mk];
                for(int i=0;i<5;i++) o[0]+=exam(L,E,&known[i],z,0)/5; (void)exam(L,E,&last,z,0);
                for(int i=0;i<8;i++){ Tune q=fresh(z); o[1]+=exam(L,E,&q,z,0)/8; *Q=*L; double t0=1e4*uni(z); for(int u=0;u<1400;u++){ sing(&q,t0+u,s); look(Q,&k,s,1,0); } o[2]+=exam(Q,E,&q,z,0)/8; }
                static const int cues[4]={92,227,455,909}; for(int e=0;e<2;e++) for(int i=0;i<5;i++){ double er=0,am=0; o[3]+=FILLS(L,E,&known[i],z2,92,&er,&am)/10; o[4]+=er/10; o[5]+=am/10; } for(int u=1;u<(SPREADK?2:4);u++) for(int i=0;i<5;i++) o[5+u+(u>2)]+=FILLS(L,E,&known[i],z2,cues[u],0,0)/5;
                for(int i=0;i<8;i++){ Tune q=fresh(z2); o[10]+=FILLS(L,E,&q,z2,92,0,0)/8; if(!SPREADK) o[11]+=FILLS(L,E,&q,z2,909,0,0)/8; *Q=*L; double t0=1e4*uni(z2); for(int u=0;u<1400;u++){ sing(&q,t0+u,s); look(Q,&k,s,1,0); } double er=0; o[12]+=FILLS(Q,E,&q,z2,92,&er,0)/8; o[13]+=er/8; } o[8]=1; mk++; }
        }
        free(L); free(Q); free(E); free(New); }
    for(int m=0;m<MK;m++){ double a[Q_]={0},n=0,w=9; for(int b=0;b<lives;b++) if(R[b][m][8]>0){ n++; for(int i=0;i<Q_;i++) a[i]+=R[b][m][i]; if(R[b][m][0]<w) w=R[b][m][0]; } if(!n) continue; for(int i=0;i<Q_;i++) a[i]/=n;
        for(int i=1;i<c;i++) printf("%s ",v[i]); printf("N %d day %g lives %.0f | goes on: staples %.3f never %.3f new %.3f || unheard half: staples 12 s %.3f, 30 s %.3f, 60 s %.3f, 120 s %.3f (12 s: wrong against silence %.2f, loudness %.2f) | never 12 s %.3f, 120 s %.3f | new after 3 min %.3f (wrong against silence %.2f)\n",N,marks[m],n,a[0],a[1],a[2],a[3],a[6],a[7],a[9],a[4],a[5],a[10],a[11],a[12],a[13]); }
    double l=9,h=0; for(int b=0;b<lives;b++){ if(lo[b]<l) l=lo[b]; if(hi[b]>h) h=hi[b]; } for(int i=1;i<c;i++) printf("%s ",v[i]); printf("level (26 s means) %.3f .. %.3f\n",l,h); return 0; }
