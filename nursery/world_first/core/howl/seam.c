/* seam DAYS SEED : after some life, look by look round the end of a familiar song: what is lost when the hand takes over? */
#include "howl.h"
static Law k; static Hand w; static World W0; static double h[M],o[M],f[M],a[L];
static void dream(Being*b,int learn){ double p[N],n,g=foresee(&b->l,&k,p,&n); take(&b->l,&k,p,g,n,0,0,learn); }
static double teeth(const Being*b){ double z=0,y=0; for(int m=0;m<M;m++) for(int l=0;l<L;l++){ for(int i=0;i<LAGS;i++){ double t=b->D[m][i*L+l]-(i?0:W0.B[m][l]); z+=t*t; } y+=W0.B[m][l]*W0.B[m][l]; } return sqrt(z/y); }
static double cs(const double*x,const double*y){ double p=0,q=0,r=0; for(int m=0;m<M;m++){ p+=x[m]*y[m]; q+=x[m]*x[m]; r+=y[m]*y[m]; } return p/sqrt(q*r+1e-300); }
static double nm(const double*x){ double q=0; for(int m=0;m<M;m++) q+=x[m]*x[m]; return sqrt(q); }
int main(int c,char**v){ double days=atof(v[1]); uint64_t seed=strtoull(v[2],0,10); k=LAW; w=HAND; static Being b,E,G; ring_born(&b,seed,&k); uint64_t r[4],z[4],y[4]; seedr(r,seed^0xABCDEF); seedr(z,seed^0x123456); seedr(y,seed^0xABC); bells(&W0,y); const int64_t day=(int64_t)(86400/.132),end=(int64_t)(days*day); Tune known[5],last; for(int i=0;i<5;i++) known[i]=fresh(r); last=known[0]; double s[M]; int n=0;
    for(int i=0;i<910;i++) look(&b,&k,&w,&W0,0,OK,1,h,o,f,a);
    for(int64_t t=0;t<end;){ if(t%day<day*2/3){ int j=n<5?n:(int)(uni(r)*10); n++; if(j>=5) last=fresh(r); const Tune*q=j<5?&known[j]:&last; double t0=1e4*uni(r); for(int i=0;i<1400;i++){ sing(q,t0+i,s); look(&b,&k,&w,&W0,s,OK,1,h,o,f,a); } even(&b.l); for(int i=0;i<400;i++) look(&b,&k,&w,&W0,0,OK,1,h,o,f,a); t+=1800; } else { for(int i=0;i<1800;i++) dream(&b,1); t+=1800; } }
    printf("teeth %.3f level %.3f\n",teeth(&b),level(&b.l)); if(c>3) w.tremble=atof(v[3]);
    for(int i=0;i<5;i++){ E=b; double t0=1e4*uni(z); double H=0,Hh=0,Hf=0,F=0,Ff=0,Z=0; for(int t=0;t<92;t++){ sing(&known[i],t0+t,s); look(&E,&k,&w,&W0,s,OK,0,h,o,f,a); if(i==0&&(t<12||t>85)) printf("  cue %3d foretold %.2f like %.3f own %.2f share %.2f\n",t,nm(f),cs(f,s),nm(o),E.qf); } G=E; double fa[46][M]; for(int t=92;t<138;t++){ look(&E,&k,&w,&W0,0,SHORTCUT,0,h,o,f,a); memcpy(fa[t-92],f,sizeof f); }
        for(int t=92;t<138;t++){ look(&G,&k,&w,&W0,0,OK,0,h,o,f,a); sing(&known[i],t0+t,s); double*q=fa[t-92]; for(int m=0;m<M;m++){ H+=h[m]*s[m]; Hh+=h[m]*h[m]; Hf+=q[m]*s[m]; Ff+=q[m]*q[m]; Z+=s[m]*s[m]; } if(i<2&&(t<104||t%6==0)) printf("  tune %d look %3d song %.2f | fancy %.2f like %.3f | by hand foretold %.2f like %.3f, heard %.2f like %.3f, share %.2f\n",i,t-92,nm(s),nm(q),cs(q,s),nm(f),cs(f,s),nm(h),cs(h,s),G.qf); }
        printf("tune %d : fancy %.3f by hand %.3f\n",i,Hf/sqrt(Ff*Z),H/sqrt(Hh*Z)); }
    return 0; }
