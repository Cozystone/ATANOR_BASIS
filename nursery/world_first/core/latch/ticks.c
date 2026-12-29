/* ticks SEED DAYS : a being that has lived DAYS days (the life of ringyear.c) ; then one minute in a room in which nobody sings and something ticks ; what it knows of its five familiar tunes right after it, and later.
   none / tick1 = as loud as a song, every half second / tick3 = three times as loud, once in 1.2 s / tick10 = ten times, once in 2.1 s (the doubter's three, 12-29 17:32) ; free = its hand is its own, held = the hand held in that minute
   then, hand free : q10 q30 q60 = after ten, thirty, sixty minutes alone in a quiet room ; l60 = after sixty minutes of its usual life (three minutes of a tune, one of quiet).  fancy and hand as in ringyear.c's exam */
#ifndef RING
#define RING "ring.h"
#endif
#include RING
static Law k; static Hand w; static World W0; static double h[M],o[M],f[M],a[L];
static void dream(Being*b,int learn){ double p[N],n,g=foresee(&b->l,&k,p,&n); take(&b->l,&k,p,g,n,0,0,learn); }
#ifdef SECOND
static void anew(Being*b){ b->mine=1; b->O=0; b->wait=-1; b->still=0; }
#else
static void anew(Being*b){ b->mine=1; b->O=0; b->due=-1; }
#endif
static Being E;
/* 12 s of the tune, then 6 s of its own: in fancy (fan) and through the hand (han) */
static double same,sameT[2]; /* in fancy, over the very looks in which the hand played */
static double wall;           /* the hand counted by the wall clock: every look counts, also the one lost when the singer stops (asked for by watcher ga, 12-29 16:57, before any unseen birth was run) */
static void exam(const Being*b,const Tune*q,uint64_t*r,double*wrong,double*fan,double*han)
{   E=*b; double s[M],X=0,Y=0,Z=0,U=0,V=0,t0=1e4*uni(r); *wrong=0; for(int t=0;t<92;t++){ sing(q,t0+t,s); look(&E,&k,&w,&W0,s,OK,0,h,o,f,a); if(t>=15&&t<46){ double y=0; for(int m=0;m<M;m++) y+=(s[m]-f[m])*(s[m]-f[m]); *wrong+=y/M/k.e/31; } } static Being G; G=E;
    static double fa[46][M]; for(int t=92;t<138;t++){ look(&E,&k,&w,&W0,0,SHORTCUT,0,h,o,f,a); memcpy(fa[t-92],f,sizeof f); sing(q,t0+t,s); for(int m=0;m<M;m++){ X+=f[m]*s[m]; Y+=f[m]*f[m]; Z+=s[m]*s[m]; } } *fan=X/sqrt(Y*Z+1e-300); X=Y=Z=0;
    { static Being H; H=G; static World keep; keep=W0; for(int t=92;t<138;t++){ look(&H,&k,&w,&W0,0,OK,0,h,o,f,a); sing(q,t0+t,s); for(int m=0;m<M;m++){ X+=h[m]*s[m]; Y+=h[m]*h[m]; Z+=s[m]*s[m]; } } W0=keep; wall=X/sqrt(Y*Z+1e-300); X=Y=Z=0; }
    int g=0; for(int i=0;i<2000&&g<46;i++){ const int turn=G.mine; if(!look(&G,&k,&w,&W0,0,OK,0,h,o,f,a)) continue; sing(q,t0+92+g,s); if(turn) for(int m=0;m<M;m++){ X+=h[m]*s[m]; Y+=h[m]*h[m]; Z+=s[m]*s[m]; U+=fa[g][m]*s[m]; V+=fa[g][m]*fa[g][m]; } g++; } *han=g<46?0:X/sqrt(Y*Z+1e-300); same=U/sqrt(V*Z+1e-300); }

int main(int argc,char**v)
{
    uint64_t seed=strtoull(v[1],0,10); double days=atof(v[2]); k=LAW; w=HAND; static Being b,q,p; ring_born(&b,seed,&k); uint64_t r[4],z[4],y[4]; seedr(r,seed^0xABCDEF); seedr(z,seed^0x123456); seedr(y,seed^0xABC); bells(&W0,y);
    const int64_t day=(int64_t)(86400/.132),end=(int64_t)(days*day); int n=0; Tune known[5],last; for(int i=0;i<5;i++) known[i]=fresh(r); last=known[0]; double s[M]; int64_t t=0;
    for(int i=0;i<910;i++) look(&b,&k,&w,&W0,0,OK,1,h,o,f,a);
    while(t<end){ if(t%day<day*2/3){ int j=n<5?n:(int)(uni(r)*10); n++; if(j>=5) last=fresh(r); const Tune*u=j<5?&known[j]:&last; double t0=1e4*uni(r); for(int i=0;i<1400;i++){ sing(u,t0+i,s); look(&b,&k,&w,&W0,s,OK,1,h,o,f,a); } even(&b.l); for(int i=0;i<400;i++) look(&b,&k,&w,&W0,0,OK,1,h,o,f,a); t+=1800; } else { for(int i=0;i<1800;i++) dream(&b,1); t+=1800; } }
    anew(&b); double B[M],nn=0; for(int m=0;m<M;m++){ B[m]=normal(z); nn+=B[m]*B[m]; } static World K0; K0=W0; uint64_t zk[4],rk[4]; memcpy(zk,z,sizeof z); memcpy(rk,r,sizeof r); const Tune lastk=last;
    #define TELL(e,name) { double c1,c2,c3,F=0,H=0; memcpy(z,zk,sizeof z); for(int i=0;i<5;i++){ exam(e,&known[i],z,&c1,&c2,&c3); F+=c2/5; H+=c3/5; } printf(" %s_fancy %.3f %s_hand %.3f",name,F,name,H); }
    printf("%llu",(unsigned long long)seed); const double S[]={0,1,3,10}; const int P[]={4,4,9,16}; const char*nm[]={"none","tick1","tick3","tick10"}; char x[64];
    for(int c=0;c<4;c++) for(int hh=0;hh<(c?2:1);hh++){ q=b; W0=K0; int mv=0,si=0; for(int i=0;i<455;i++){ double x0=q.l.x[0],hs=0; for(int m=0;m<M;m++) s[m]=i%P[c]==0?S[c]*B[m]/sqrt(nn):0; look(&q,&k,&w,&W0,s,hh?HELD:OK,1,h,o,f,a); for(int m=0;m<M;m++) hs+=h[m]*h[m]; if(q.l.x[0]!=x0){ mv++; si+=hs==0; } }
        const char*g=hh?"held":"free"; printf(" %s_%s_moved %.3f %s_%s_silent %.3f",nm[c],g,mv/455.,nm[c],g,si/455.); snprintf(x,64,"%s_%s_after",nm[c],g); TELL(&q,x) static World K1; K1=W0;
        p=q; int at[]={4545,13636,27273},j=0; const char*an[]={"q10","q30","q60"}; for(int i=0;i<27273;i++){ look(&p,&k,&w,&W0,0,OK,1,h,o,f,a); if(i+1==at[j]){ World K2=W0; snprintf(x,64,"%s_%s_%s",nm[c],g,an[j]); TELL(&p,x) W0=K2; j++; } }
        p=q; W0=K1; memcpy(r,rk,sizeof r); last=lastk; for(int u=0;u<15;u++){ int j2=(int)(uni(r)*10); if(j2>=5) last=fresh(r); const Tune*uu=j2<5?&known[j2]:&last; double t0=1e4*uni(r); for(int i=0;i<1400;i++){ sing(uu,t0+i,s); look(&p,&k,&w,&W0,s,OK,1,h,o,f,a); } even(&p.l); for(int i=0;i<400;i++) look(&p,&k,&w,&W0,0,OK,1,h,o,f,a); } snprintf(x,64,"%s_%s_l60",nm[c],g); TELL(&p,x) }
    printf("\n"); return 0;
}
