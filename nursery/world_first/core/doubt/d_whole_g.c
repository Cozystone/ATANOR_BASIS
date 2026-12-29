/* Watcher NA, 2026-12-29.  The month of whole.c: same births, same body, same mobile, same tunes, same questions, same printed line (read_whole.py can judge it).  Only WHO lives it can be changed.
     mode 0 : one loop, exactly as whole.c with ALL=1 (checked: same numbers)
     mode 1 : two loops side by side with no wire between them: one has only the ear (senses 0-3), the other only the limbs and the mobile (senses 4-10) ; N cells each
     mode 2 : no loop at all.  Body: the textbook line fit on eight numbers (six limb cells, the swing's last two values: 8 weights and an 8x8 table) and the same way back.
              Tunes: nothing is kept.  The twelve seconds that the question itself plays are fitted with eight numbers, and it goes on from there.
     late   : the mobile answers `late` looks (.13 s each) later
     gate 1 : a question that needs ear and limb in the same wires.  In every mobile turn one of two staples plays all the while; the string is on limb X when the first plays, on limb Y when the second plays.
              Right = of X and Y, the limb that belongs to this tune is moved more: in the first 20 s, and in the last minute.  Chance 50%.
     d_whole key=value ...   (days seed lives threads mode back law feel move twin late wb fg) */
#include <stdio.h>
#include <stdlib.h>
#include "loop5.h"
#include <omp.h>
#define TAU 6.283185307179586
typedef struct { double f[3],c[3][4],s[3][4]; } Tune;
static Tune fresh(uint64_t*r){ Tune q; double p=0; for(int j=0;j<3;j++){ q.f[j]=TAU*exp(log(1/24.)+uni(r)*(log(1/5.)-log(1/24.))); for(int m=0;m<4;m++){ q.c[j][m]=normal(r); q.s[j][m]=normal(r); p+=q.c[j][m]*q.c[j][m]+q.s[j][m]*q.s[j][m]; } }
    p=.5/sqrt(p/8); for(int j=0;j<3;j++) for(int m=0;m<4;m++){ q.c[j][m]*=p; q.s[j][m]*=p; } return q; }
static void sing(const Tune*q,double t,double*s){ for(int m=0;m<4;m++) s[m]=0; for(int j=0;j<3;j++){ double a=cos(q->f[j]*t),b=sin(q->f[j]*t); for(int m=0;m<4;m++) s[m]+=q->c[j][m]*a+q->s[j][m]*b; } }
typedef struct { double R[6][6],y[6],q[3],om,ze,th,ve; uint64_t r[4]; double line[16]; int at; } Body;
static const double E6=.04; static double FEEL=.03,BACK=2,WB=4,FG=1e-5; static int MODE=0,LATE=0,TWIN=0,MV=2,GATE=0,REST=0; static char LAWS[80]="1e-5,1e4,.05,.0001"; static Law k;
static void body_born(Body*b,uint64_t seed)
{ memset(b,0,sizeof*b); seedr(b->r,seed^0xB0D1); uint64_t*r=b->r; for(int l=0;l<3;l++){ double h=TAU/exp(log(8)+uni(r)*(log(20)-log(8))),z=1.1; b->R[2*l][2*l]=b->R[2*l+1][2*l+1]=z*cos(h); b->R[2*l][2*l+1]=-z*sin(h); b->R[2*l+1][2*l]=z*sin(h); }
  for(int i=0;i<6;i++){ b->y[i]=.3*normal(r); for(int j=0;j<6;j++) b->R[i][j]+=.02*normal(r); } b->om=TAU/exp(log(8)+uni(r)*(log(20)-log(8))); b->ze=.03*exp(uni(r)*log(5)); }
static double body_step(Body*b,const double*push,int tie,double*moved)
{ uint64_t*r=b->r; double a[6],n=0; for(int c=0;c<6;c++){ double u=push?push[c]:0; for(int j=0;j<6;j++) u+=b->R[c][j]*b->y[j]; a[c]=tanh(u)+.005*normal(r); n+=a[c]*a[c]; }
  for(int l=0;l<3;l++){ double h=.9*normal(r),p=a[2*l],t=a[2*l+1]; a[2*l]=cos(h)*p-sin(h)*t; a[2*l+1]=sin(h)*p+cos(h)*t; }
  double up=.01*(1-n/6/E6); if(up<-.1) up=-.1; for(int c=0;c<6;c++) for(int j=0;j<6;j++) b->R[c][j]*=1+up;
  double f=.02*normal(r),d0=0; for(int l=0;l<3;l++){ double d=.5*(b->y[2*l]-b->q[l]); b->q[l]+=d; moved[l]=fabs(d); if(l==tie) d0=d; } if(LATE>0){ double x=b->line[b->at]; b->line[b->at]=d0; b->at=(b->at+1)%LATE; d0=x; } f+=d0; memcpy(b->y,a,sizeof a);
  for(int u=0;u<4;u++){ b->ve+=.25*(-b->om*b->om*b->th-2*b->ze*b->om*b->ve+f); b->th+=.25*b->ve; } return tanh(2*b->ve); }
/* ---- the eight-number line fit that stands in for the loop's body side in mode 2 ---- */
typedef struct { double P[8][8],g[8],old[8],felt; int seen; } Fit;
static void fit_born(Fit*F){ memset(F,0,sizeof*F); for(int i=0;i<8;i++) F->P[i][i]=100; }
static void fit_look(Fit*F,const Body*b,double sw,int hang,int learn)
{ if(hang&&F->seen>=2&&learn){ double q[8],rr=0,e=sw; for(int i=0;i<8;i++){ q[i]=0; for(int j=0;j<8;j++) q[i]+=F->P[i][j]*F->old[j]; rr+=q[i]*F->old[i]; e-=F->g[i]*F->old[i]; } double dn=1/(1+rr); for(int i=0;i<8;i++) F->g[i]+=e*q[i]*dn;
    for(int i=0;i<8;i++) for(int j=0;j<8;j++) F->P[i][j]-=q[i]*q[j]*dn; for(int i=0;i<8;i++) F->P[i][i]+=FG; for(int i=0;i<8;i++) for(int j=0;j<i;j++){ double m=.5*(F->P[i][j]+F->P[j][i]); F->P[i][j]=F->P[j][i]=m; } }
  for(int c=0;c<6;c++) F->old[c]=b->y[c]/.2*.5; F->old[7]=F->felt; F->old[6]=sw; F->felt=sw; F->seen=hang?F->seen+1:0; if(!hang) F->old[6]=F->old[7]=F->felt=0; }
/* tunes in mode 2: the question's own 92 looks, eight numbers, nothing else */
#define DD 8
static double from_nothing(const Tune*q,uint64_t*r)
{   double X[138][4],Y[138][4],G[DD][DD+1]={{0}},t0=1e4*uni(r); for(int t=0;t<138;t++) sing(q,t0+t,X[t]); memcpy(Y,X,sizeof X);
    for(int t=DD;t<92;t++) for(int m=0;m<4;m++) for(int i=0;i<DD;i++){ for(int j=0;j<DD;j++) G[i][j]+=X[t-1-i][m]*X[t-1-j][m]; G[i][DD]+=X[t-1-i][m]*X[t][m]; } double tr=0; for(int i=0;i<DD;i++) tr+=G[i][i]; for(int i=0;i<DD;i++) G[i][i]+=1e-9*tr/DD;
    for(int c=0;c<DD;c++){ int b=c; for(int i=c+1;i<DD;i++) if(fabs(G[i][c])>fabs(G[b][c])) b=i; for(int j=0;j<=DD;j++){ double t=G[b][j]; G[b][j]=G[c][j]; G[c][j]=t; } double d=1/G[c][c]; for(int j=0;j<=DD;j++) G[c][j]*=d; for(int i=0;i<DD;i++) if(i!=c){ double f=G[i][c]; for(int j=0;j<=DD;j++) G[i][j]-=f*G[c][j]; } }
    double A=0,B=0,D=0; for(int t=92;t<138;t++) for(int m=0;m<4;m++){ double z=0; for(int i=0;i<DD;i++) z+=G[i][DD]*Y[t-1-i][m]; Y[t][m]=z; A+=z*X[t][m]; B+=z*z; D+=X[t][m]*X[t][m]; } return A/sqrt(B*D+1e-300); }
/* ---- one that lives: one loop, two loops, or the fit ---- */
typedef struct { Loop A,B; Fit F; double was[4]; int heard; } Who;
static void back_through(const Loop*L,const double*from,unsigned open,double*push)
{ double w[N]={0}; for(int m=0;m<M;m++) if(open>>m&1){ const double*c=L->C[m]; for(int u=0;u<N;u++){ double t=c[u]*from[m]; for(int j=0;j<N;j++) w[j]+=t*L->W[u][j]; } } for(int i=0;i<6;i++) push[i]=BACK*dot(w,L->C[4+i]); }
static void one_look(Who*L,Body*b,Body*o,int otie,const double*ear,int hang,int tie,int learn,double*moved,double*said)
{   double push[6]={0},from[M]={0}; unsigned op=0; if(hang){ from[10]=o?tanh(2*o->ve):tanh(2*b->ve); op|=0x400u; } if(L->heard){ for(int m=0;m<4;m++) from[m]=L->was[m]; op|=0xFu; }
    if(MODE==2){ if(hang) for(int i=0;i<6;i++) push[i]=WB*L->F.g[i]*from[10]; } else if(BACK>0&&op) back_through(MODE?&L->B:&L->A,from,MODE?op&~0xFu:op,push);
    L->heard=ear!=0; if(ear) for(int m=0;m<4;m++) L->was[m]=ear[m];
    double s[M]={0},m2[3],sw=body_step(b,push,hang?tie:-1,moved),so=0; if(o) so=body_step(o,0,hang?otie:-1,m2);
    if(ear) for(int m=0;m<4;m++) s[m]=ear[m]; for(int i=0;i<6;i++) s[4+i]=b->y[i]/.2*FEEL; s[10]=o?so:sw;
    if(MODE==2){ fit_look(&L->F,b,s[10],hang,learn); return; }
    double a[N],n,g=foresee(&L->A,&k,a,&n); if(said) for(int m=0;m<4;m++) said[m]=dot(L->A.C[m],a);
    if(MODE==0) take(&L->A,&k,a,g,n,s,(ear?0xFu:0)|0x3F0u|(hang?0x400u:0),learn);
    else { take(&L->A,&k,a,g,n,s,ear?0xFu:0,learn); g=foresee(&L->B,&k,a,&n); take(&L->B,&k,a,g,n,s,0x3F0u|(hang?0x400u:0),learn&&!(REST&&(REST==2?!hang:ear!=0))); } }   /* REST 1: the body's loop does not learn while a tune plays ; 2: it learns only while the mobile hangs */
static double goes(const Who*L,Who*E,const Body*b,const Tune*q,uint64_t*r)
{ if(MODE==2) return from_nothing(q,r); *E=*L; Body EB=*b; double s[4],h[4],mv[3],A=0,B=0,D=0,t0=1e4*uni(r); for(int t=0;t<92;t++){ sing(q,t0+t,s); one_look(E,&EB,0,0,s,0,-1,0,mv,0); }
  for(int t=92;t<138;t++){ one_look(E,&EB,0,0,0,0,-1,0,mv,h); sing(q,t0+t,s); for(int m=0;m<4;m++){ A+=h[m]*s[m]; B+=h[m]*h[m]; D+=s[m]*s[m]; } } return A/sqrt(B*D+1e-300); }
int main(int c,char**v)
{   int lives=8,threads=4; uint64_t s0=2001; double days=30.7; k=(Law)LAW;
    for(int i=1;i<c;i++){ char*e=strchr(v[i],'='); if(!e) continue; *e=0; const char*n=v[i]; double x=atof(e+1);
        #define SET(name,var) if(!strcmp(n,name)) var=x;
        SET("lives",lives) if(!strcmp(n,"seed")) s0=strtoull(e+1,0,10); SET("days",days) SET("threads",threads) SET("mode",MODE) SET("back",BACK) SET("feel",FEEL) SET("move",MV) SET("twin",TWIN) SET("late",LATE) SET("gate",GATE) SET("rest",REST) SET("wb",WB) SET("fg",FG) if(!strcmp(n,"law")) snprintf(LAWS,80,"%s",e+1); *e='='; }
    double lf=1e-5; sscanf(LAWS,"%lf,%lf,%lf,%lf",&lf,&k.half,&k.quick,&k.trust); k.lam=1-lf; omp_set_num_threads(threads); double hs[3]={0},hn[3]={0},ga[6]={0};
    #pragma omp parallel for schedule(dynamic) reduction(+:hs[:3],hn[:3],ga[:6])
    for(int bb0=0;bb0<lives;bb0++){ uint64_t seed=s0+bb0; Who*L=calloc(1,sizeof(Who)),*E=calloc(1,sizeof(Who)),*Q=calloc(1,sizeof(Who)); Body b,o; born(&L->A,seed,&k); if(MODE==1) born(&L->B,seed^0x2B2B2Bull,&k); fit_born(&L->F); body_born(&b,seed); body_born(&o,seed^0x5EED5EEDull); uint64_t r[4],z[4]; seedr(r,seed^0xABCDEF); seedr(z,seed^0x123456);
        int lim[3]={0,1,2}; for(int i=2;i>0;i--){ int j=(int)(uni(r)*(i+1)),t=lim[i]; lim[i]=lim[j]; lim[j]=t; }
        const int64_t day=(int64_t)(86400/.132); int64_t t=0,end=(int64_t)(days*day); int n=0,turn=0,awake0=1; Tune known[5]; for(int i=0;i<5;i++) known[i]=fresh(r);
        double lo=9,hi=0; double first=0,last=0,topf=0,topl=0,morn=0,mtop=0,olds=0; int ns=0; uint64_t z3[4],z4[4]; seedr(z3,seed^0x3C3C3Cull); seedr(z4,seed^0x5D5D5Dull); int lastg=-1;
        #define EVEN() { if(MODE!=2){ even(&L->A); if(MODE==1) even(&L->B); } }
        #define HH(K_) { if(MODE==0){ hs[K_]+=h_last; hn[K_]+=1; } }
        while(t<end){
            int d=(int)(t/day),up=t%day<day*2/3; int which=lim[(d/MV)%3];
            if(up){ double m[3];
                if(turn%6==5&&GATE){
                    int g=uni(z3)<.5; double t0=1e4*uni(z3),s[4],F[3]={0},B[3]={0}; int tune=GATE==2?(int)(uni(z4)*2):g; /* 2: the tune that plays says nothing about the limb */ for(int i=0;i<2000;i++){ sing(&known[tune],t0+i,s); one_look(L,&b,0,0,s,1,lim[g],1,m,0); for(int l=0;l<3;l++){ if(i<152) F[l]+=m[l]; if(i>=1550) B[l]+=m[l]; } if(i%512==0) EVEN() }
                    if(d>=2){ int same=lastg==g; ga[same?0:3]+=1; ga[same?1:4]+=F[lim[g]]>F[lim[1-g]]; ga[same?2:5]+=B[lim[g]]>B[lim[1-g]]; } lastg=g;
                } else if(turn%6==5){
                    double A[3]={0},B[3]={0},F[3]={0}; for(int i=0;i<2000;i++){ one_look(L,&b,TWIN?&o:0,which,0,1,which,1,m,0); HH(1) for(int l=0;l<3;l++){ if(i<450) A[l]+=m[l]; if(i<152) F[l]+=m[l]; if(i>=1550) B[l]+=m[l]; } if(i%512==0) EVEN() }
                    first+=A[which]/(A[0]+A[1]+A[2]); last+=B[which]/(B[0]+B[1]+B[2]); topf+=A[which]>=A[0]&&A[which]>=A[1]&&A[which]>=A[2]; topl+=B[which]>=B[0]&&B[which]>=B[1]&&B[which]>=B[2]; if(!ns){ morn=F[which]/(F[0]+F[1]+F[2]); mtop=F[which]>=F[0]&&F[which]>=F[1]&&F[which]>=F[2]; olds=d?F[lim[((d-1)/MV)%3]]/(F[0]+F[1]+F[2]):0; } ns++;
                } else {
                    int j=n<5?n:(int)(uni(r)*10); n++; Tune now=j<5?known[j]:fresh(r); double t0=1e4*uni(r),s[4]; for(int i=0;i<1400;i++){ sing(&now,t0+i,s); one_look(L,&b,0,0,s,0,-1,1,m,0); HH(0) if(i%512==0) EVEN() }
                    for(int i=0;i<600;i++){ one_look(L,&b,0,0,0,0,-1,1,m,0); HH(2) }
                }
                turn++;
            } else if(MODE!=2) for(int i=0;i<2000;i++){ double a[N],q,g=foresee(&L->A,&k,a,&q); take(&L->A,&k,a,g,q,0,0,1); if(MODE==1){ g=foresee(&L->B,&k,a,&q); take(&L->B,&k,a,g,q,0,0,1); } }
            t+=2000; double l=MODE==2?.25:level(&L->A); if(l<lo) lo=l; if(l>hi) hi=l; if(MODE==1){ l=level(&L->B); if(l<lo) lo=l; if(l>hi) hi=l; } if(!(l<1e6)){ printf("BROKE seed %llu day %.2f\n",(unsigned long long)seed,t/(double)day); break; }
            int now_up=t%day<day*2/3; if(now_up!=awake0){
                double fam=0,worst=9,neu=0; for(int i=0;i<5;i++){ double x=0; for(int e=0;e<2;e++) x+=goes(L,E,&b,&known[i],z)/2; fam+=x/5; if(x<worst) worst=x; }
                for(int i=0;i<4;i++){ Tune q=fresh(z); *Q=*L; Body bb=b; double s[4],m[3],t0=1e4*uni(z); if(MODE!=2) for(int u=0;u<1400;u++){ sing(&q,t0+u,s); one_look(Q,&bb,0,0,s,0,-1,1,m,0); } neu+=goes(Q,E,&bb,&q,z)/4; }
                int dd=(int)(t/day); if(MODE!=2){ uint64_t zz[4]; seedr(zz,seed^0x777777ull^(uint64_t)(2*dd+now_up)*7919); double nv=0; for(int i=0;i<8;i++){ Tune q=fresh(zz); nv+=goes(L,E,&b,&q,zz)/8; } 
                #pragma omp critical
                printf("NEVER seed %llu day %d %s : a tune it never heard %.3f, its regulars %.3f\n",(unsigned long long)seed,now_up?dd:d,now_up?"morning":"evening",nv,fam); }

                #pragma omp critical
                { printf("WHOLE N %d back %g law %s twin %d feel %g move %d seed %llu | day %d %s | familiar %.3f worst %.3f | brand-new %.3f | limb first minute %.3f most %.2f, last minute %.3f most %.2f (%d turns, day %d of this limb) | first 20 s of the first turn %.3f most %.0f, yesterday's limb %.3f | level %.3f %.3f\n",N,BACK,LAWS,TWIN,FEEL,MV,(unsigned long long)seed,now_up?dd:d,now_up?"morning":"evening",fam,worst,neu,ns?first/ns:0,ns?topf/ns:0,ns?last/ns:0,ns?topl/ns:0,ns,d%MV+1,ns?morn:0,ns?mtop:0,ns?olds:0,lo,hi); fflush(stdout); }
                if(!now_up){ first=last=topf=topl=0; ns=0; } lo=9; hi=0; awake0=now_up; }
        }
        free(L); free(E); free(Q); }
    if(GATE) printf("GATE%d mode %d N %d days %g | the tune that plays belongs to the same limb as in the turn before (%.0f turns): right limb of the two, first 20 s %.0f%%, last minute %.0f%% | to the other limb (%.0f turns): first 20 s %.0f%%, last minute %.0f%% | all: first 20 s %.0f%%, last minute %.0f%%\n",GATE,MODE,N,days,ga[0],100*ga[1]/ga[0],100*ga[2]/ga[0],ga[3],100*ga[4]/ga[3],100*ga[5]/ga[3],100*(ga[1]+ga[4])/(ga[0]+ga[3]),100*(ga[2]+ga[5])/(ga[0]+ga[3]));
    if(MODE==0) fprintf(stderr,"mean weight h of an experience: tune heard %.4f, mobile seen %.4f, quiet (limbs only) %.4f\n",hs[0]/hn[0],hs[1]/hn[1],hs[2]/hn[2]);
    return 0;
}
