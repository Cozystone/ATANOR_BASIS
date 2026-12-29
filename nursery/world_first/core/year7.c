/* A whole life of the learning loop: 16 hours awake, 8 hours asleep (ear shut), day after day, for years.
   Awake it hears something for 3 min, then a minute of quiet.  Half of what it hears are five familiar tunes, half is brand new and never comes again.
   Along the way, on copies that are thrown away: the familiar ones, the last new one, one never heard, and how fast a brand-new one is learnt.
   gcc -O3 -march=native -fassociative-math -fno-signed-zeros -fno-trapping-math -freciprocal-math year.c -o year.exe ;  year DAYS SEED LAM TREMBLE */
#include <stdio.h>
#include <stdlib.h>
#include "loop3m.h"
#define TAU 6.283185307179586
typedef struct { double f[3],c[3][M],s[3][M]; } Tune;
static Tune fresh(uint64_t*r){ Tune q; double p=0; for(int j=0;j<3;j++){ q.f[j]=TAU*exp(log(1/24.)+uni(r)*(log(1/5.)-log(1/24.))); for(int m=0;m<M;m++){ q.c[j][m]=normal(r); q.s[j][m]=normal(r); p+=q.c[j][m]*q.c[j][m]+q.s[j][m]*q.s[j][m]; } }
    p=.5/sqrt(p/2/M); for(int j=0;j<3;j++) for(int m=0;m<M;m++){ q.c[j][m]*=p; q.s[j][m]*=p; } return q; }
static void sing(const Tune*q,double t,double*s){ for(int m=0;m<M;m++) s[m]=0; for(int j=0;j<3;j++){ double a=cos(q->f[j]*t),b=sin(q->f[j]*t); for(int m=0;m<M;m++) s[m]+=q->c[j][m]*a+q->s[j][m]*b; } }
static Loop E;                                                                                   /* the copy that is examined */
static void exam(const Loop*L,const Law*k,const Tune*q,uint64_t*r,double*wrong,double*like)
{ E=*L; double s[M],h[M],A=0,B=0,D=0,t0=1e4*uni(r); *wrong=0;
  for(int t=0;t<92;t++){ sing(q,t0+t,s); double w=look(&E,k,s,0,0); if(t>=15&&t<46) *wrong+=w/31; }
  for(int t=92;t<138;t++){ look(&E,k,0,0,h); sing(q,t0+t,s); for(int m=0;m<M;m++){ A+=h[m]*s[m]; B+=h[m]*h[m]; D+=s[m]*s[m]; } } *like=A/sqrt(B*D+1e-300); }
/* the half-tune question: two of the four voices are heard (12 s to find its place, then 6 s that count), the other two must come from what it lived; nothing of them is in what it hears now */
static double fills(const Loop*L,const Law*k,const Tune*q,uint64_t*r)
{ double tot=0; for(int half=0;half<2;half++){ E=*L; double s[M],h[M],A=0,B=0,D=0,t0=1e4*uni(r); int o=half?0:2;
    for(int t=0;t<138;t++){ sing(q,t0+t,s); EARS=half?0xC:0x3; look(&E,k,s,0,h); EARS=0xF; if(t>=92) for(int m=o;m<o+2;m++){ A+=h[m]*s[m]; B+=h[m]*h[m]; D+=s[m]*s[m]; } } tot+=A/sqrt(B*D+1e-300)/2; } return tot; }
/* the same question to the same wires, listened to with doubt: what the two open ears correct is spread over the whole state in proportion to how unsure each direction is (Kalman filter).
   S: how unsure it is of where it is; full (e) when the tune begins, a thousandth of that is added at every look.  No learning, nothing kept from before the question. */
static double WR;                    /* how wrong the filled-in half is, against saying nothing (1) */
static double fillsK(const Loop*L,const Law*k,const Tune*q,uint64_t*r)
{ static double S[N][N],A2[N][N],B2[N][N]; double tot=0; WR=0;
  for(int half=0;half<2;half++){ E=*L; double s[M],a[N],Aa=0,Bb=0,Dd=0,t0=1e4*uni(r); int op=half?2:0,o=half?0:2;
    for(int i=0;i<N;i++) for(int j=0;j<N;j++) S[i][j]=(i==j)*k->e;
    for(int t=0;t<138;t++){ sing(q,t0+t,s); double n=0;
        for(int i=0;i<N;i++){ double u=0; for(int j=0;j<N;j++) u+=E.W[i][j]*E.x[j]; a[i]=u; n+=u*u; }
        double g=sqrt((1+k->e/k->soft)/(1+n/N/k->soft)); for(int i=0;i<N;i++) a[i]*=g;
        for(int i=0;i<N;i++){ double*restrict p=A2[i]; memset(p,0,sizeof(double)*N); for(int l=0;l<N;l++){ double w=E.W[i][l]*g; const double*restrict u=S[l]; for(int j=0;j<N;j++) p[j]+=w*u[j]; } }
        for(int i=0;i<N;i++) for(int j=0;j<N;j++){ double u=0; const double*restrict p=A2[i],*restrict w=E.W[j]; for(int l=0;l<N;l++) u+=p[l]*w[l]; B2[i][j]=u*g+(i==j)*1e-3*k->e; }
        if(t>=92) for(int m=o;m<o+2;m++){ double h=0; for(int j=0;j<N;j++) h+=E.C[m][j]*a[j]; Aa+=h*s[m]; Bb+=h*h; Dd+=s[m]*s[m]; }
        for(int m=op;m<op+2;m++){ double z[N],d=1e-6,y=s[m]; for(int i=0;i<N;i++){ double u=0; for(int j=0;j<N;j++) u+=B2[i][j]*E.C[m][j]; z[i]=u; d+=E.C[m][i]*u; y-=E.C[m][i]*a[i]; }
            for(int i=0;i<N;i++) a[i]+=z[i]/d*y; for(int i=0;i<N;i++) for(int j=0;j<N;j++) B2[i][j]-=z[i]*z[j]/d; }
        memcpy(S,B2,sizeof S); memcpy(E.x,a,sizeof a); }
    tot+=Aa/sqrt(Bb*Dd+1e-300)/2; WR+=(Bb-2*Aa+Dd)/Dd/2; } return tot; }
int main(int c,char**v)
{
    double days=atof(v[1]); uint64_t seed=strtoull(v[2],0,10); Law k=LAW; k.lam=1-atof(v[3]); k.spark=atof(v[4]); if(c>6){ k.how=atoi(v[5]); sscanf(v[6],"%lf,%lf,%lf,%lf,%lf",&k.lamf,&k.half,&k.quick,&k.sleep,&k.trust); k.lamf=1-k.lamf; } static Loop L,Q; born(&L,seed,&k); uint64_t r[4],z[4]; seedr(r,seed^0xABCDEF); seedr(z,seed^0x123456); uint64_t y[4]; seedr(y,seed^0x777777); uint64_t y2[4]; seedr(y2,seed^0x999999); double hf,hw,hn,hb,kf,kw,kn,kb,ef,eb;
    const double DT=.132; int64_t day=(int64_t)(86400/DT),end=(int64_t)(days*day),t=0; double marks[]={.6,1,2.6,3,9.6,10,29.6,30,99.6,100,364.6,365}; int mk=0,n=0; Tune known[5],last; for(int i=0;i<5;i++) known[i]=fresh(r); last=known[0];
    double lo=9,hi=0,big=0,sure=0,s[M]; int64_t heard=0;
    while(t<end){
        if(t%day<day*2/3){
            int j=n<5?n:(int)(uni(r)*10); n++; if(j>=5) last=fresh(r); const Tune*q=j<5?&known[j]:&last; double t0=1e4*uni(r);
            for(int i=0;i<1400;i++){ sing(q,t0+i,s); look(&L,&k,s,1,0); } even(&L); heard+=1400;
            for(int i=0;i<400;i++) look(&L,&k,0,1,0); t+=1800;
        } else { for(int i=0;i<1800;i++) look(&L,&k,0,1,0); t+=1800; }
        double m=0; Q=L; for(int i=0;i<200;i++){ look(&L,&k,0,1,0); m+=level(&L)/200; } t+=200;
        double b=0,p=0; for(int i=0;i<N*N;i++){ double w=fabs(L.W[0][i]),u=fabs(L.P[0][i]); if(w>b) b=w; if(u>p) p=u; }
        if(!(m<1e6)||!(b<1e12)||!(p<1e12)){ printf("BROKE seed %llu lam %s tremble %s how %s open %s day %.3f level %g wire %g sureness %g\n",(unsigned long long)seed,v[3],v[4],c>6?v[5]:"0",c>6?v[6]:"0",t/(double)day,m,b,p); return 0; }
        if(m<lo) lo=m; if(m>hi) hi=m; if(b>big) big=b; if(p>sure) sure=p;
        if(mk<12&&t>=marks[mk]*day){
            double fw=0,fg=0,worst=9,nw=0,ng=0,lw,lg,got=0,gg=0; for(int i=0;i<5;i++){ double a,b2; exam(&L,&k,&known[i],z,&a,&b2); fw+=a/5; fg+=b2/5; if(b2<worst) worst=b2; }
            exam(&L,&k,&last,z,&lw,&lg); hf=hn=hb=0; hw=9; for(int i=0;i<5;i++){ double a=(fills(&L,&k,&known[i],y)+fills(&L,&k,&known[i],y))/2; hf+=a/5; if(a<hw) hw=a; } kf=kn=kb=ef=eb=0; kw=9; for(int i=0;i<5;i++){ double a=0; for(int e=0;e<2;e++){ a+=fillsK(&L,&k,&known[i],y2)/2; ef+=WR/10; } kf+=a/5; if(a<kw) kw=a; }
            for(int i=0;i<8;i++){ Tune q=fresh(z); double a,b2; exam(&L,&k,&q,z,&a,&b2); nw+=a/8; ng+=b2/8; hn+=fills(&L,&k,&q,y)/8; kn+=fillsK(&L,&k,&q,y2)/8; Q=L; double w=1,t0=1e4*uni(z); int g=1400; for(int u=0;u<1400;u++){ sing(&q,t0+u,s); double y=look(&Q,&k,s,1,0); w+=((y<9?y:9)-w)/20; if(g==1400&&u>20&&w<.05) g=u; } got+=g/8.; exam(&Q,&k,&q,z,&a,&b2); gg+=b2/8; hb+=fills(&Q,&k,&q,y)/8; kb+=fillsK(&Q,&k,&q,y2)/8; eb+=WR/8; }
            printf("%s %s how %s open %s N %d seed %llu day %g | familiar %.3f %.3f worst %.3f | last %.3f %.3f | never %.3f %.3f | learnt %.0f then %.3f | level %.3f %.3f | wire %.2f sure %.3g | half: familiar %.3f worst %.3f brand-new %.3f never %.3f | with doubt: familiar %.3f worst %.3f brand-new %.3f never %.3f wrong %.3f %.3f\n",v[3],v[4],c>6?v[5]:"0",c>6?v[6]:"0",N,(unsigned long long)seed,marks[mk],fw,fg,worst,lw,lg,nw,ng,got,gg,lo,hi,big,sure,hf,hw,hb,hn,kf,kw,kb,kn,ef,eb); fflush(stdout); mk++; lo=9; hi=0;
        }
    }
    return 0;
}
