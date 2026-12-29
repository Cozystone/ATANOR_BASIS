/* walk HOURS BEING WORLD HOW S G R [LEARN] [CUT] : the unchanged ring among S walkers.
   By light (DAY looks) it hears the one it is with.  Then it is dark (NIGHT looks) ; all go on, unheard.
   It is still with the same one at dawn if in the dark its hand went along with it:  sum(hand . place) > KEEP sum(place . place).
   Else it has lost it, and if its hand moved at all it is with somebody by lot.  A hand that does not move : 0 > KEEP |place|2 is never true, and it meets nobody.
   G of the walkers have a way of their own : R gaits (1,2,3,4,6,8 tones, over again), which they go through day after day, whether anybody is with them or not.  The others never go the same way twice, and change in the dark.
   HOW  0 the law of the walk ; 1 somebody by lot every day ; 2 in turn ; 3 perfect knowledge: always with those that have a way of their own, in turn, a day each ; 4 always the same one (by lot, for life)
        5 copied: what another being heard among these very walkers ; 6 copied by number from another being among other walkers ; 8 perfect knowledge, always with the first that has a way of its own */
#include "lamp.h"
#ifndef KEEP
#define KEEP .35
#endif
#define SM 64
#define RM 24
typedef struct { Way q[RM]; int can,off; Way now; } Walker;
static Law k; static Hand w; static World W0; static Walker wk[SM]; static uint64_t rn[4]; static double h[M],o[M],f[M],a[L];
static const int JJ[6]={1,2,3,4,6,8};
static void walkers(uint64_t ws,int S,int G,int R)
{
    uint64_t r[4]; seedr(r,ws^0xABC); bells(&W0,r); seedr(rn,ws^0x9A7); int can[SM]; for(int i=0;i<S;i++) can[i]=i<G; for(int i=S-1;i>0;i--){ int j=(int)(uni(r)*(i+1)); int t=can[i]; can[i]=can[j]; can[j]=t; }
    for(int i=0;i<S;i++){ wk[i].can=can[i]; wk[i].off=(int)(uni(r)*R); for(int j=0;j<R;j++) wk[i].q[j]=way(r,JJ[j%6]); }
}
typedef struct { int*up; Way*x; } Rec;
typedef struct { long days,good,silent,kept,keptgood,goodn,keptbad,badn; double lategood; int distinct; } Count;
static Count live(Being*b,long T,int how,int S,int G,int R,int learn,int cut,Rec*rec,const Rec*play,uint64_t lot,FILE*log)
{
    Count c; memset(&c,0,sizeof c); uint64_t rl[4]; seedr(rl,lot); int up=-1,turn=0,mine=(int)(uni(rl)*S); int good[SM],g=0; for(int i=0;i<S;i++) if(wk[i].can) good[g++]=i; const int P=DAY+NIGHT; long D=T/P,late=0,lateg=0; Way now; memset(&now,0,sizeof now);
    for(long d=0;d<D;d++){
        if(up>=0&&!wk[up].can) now=way(rn,JJ[(int)(uni(rn)*6)]); double C=0,Q=0,H=0;
        for(int j=0;j<NIGHT;j++){ long t=d*P+j; look(b,&k,&w,&W0,0,cut,learn,h,o,f,a); if(t%512==0) even(&b->l); double s[M]={0}; if(up>=0) go(&now,t,s); for(int m=0;m<M;m++){ C+=o[m]*s[m]; Q+=s[m]*s[m]; H+=o[m]*o[m]; } }
        int was=up,kept=Q>0&&C>KEEP*Q; if(up>=0){ c.kept+=kept; if(wk[up].can){ c.goodn++; c.keptgood+=kept; } else { c.badn++; c.keptbad+=kept; } }
        if(!kept) up=H>.01*NIGHT?(int)(uni(rl)*S):-1; if(up>=S) up=S-1;
        if(how==1) up=(int)(uni(rl)*S); else if(how==2) up=(turn++)%S; else if(how==3) up=good[d%G]; else if(how==4) up=mine; else if(how==8) up=good[0]; else if(how==5||how==6) up=play->up[d]; if(up>=S) up=S-1;
        if(up>=0) now=wk[up].can?wk[up].q[(d+wk[up].off)%R]:way(rn,JJ[(int)(uni(rn)*6)]); if(how==5&&up>=0) now=play->x[d]; if(rec){ rec->up[d]=up; rec->x[d]=now; }
        if(log) fprintf(log,"%ld %d %c %.2f %d\n",d,up,up<0?'-':wk[up].can?'A':'x',Q>0?C/Q:0,was); c.days++; if(up>=0) c.good+=wk[up].can; else c.silent++; if(d>=D*3/4){ late++; if(up>=0) lateg+=wk[up].can; }
        for(int j=NIGHT;j<P;j++){ long t=d*P+j; double u[M]={0}; if(up>=0) go(&now,t,u); look(b,&k,&w,&W0,up>=0?u:0,cut,learn,h,o,f,a); if(t%512==0) even(&b->l); }
    }
    c.lategood=lateg/(double)late; return c;
}
int main(int argc,char**v)
{
    double hours=atof(v[1]); uint64_t being=strtoull(v[2],0,10),world=strtoull(v[3],0,10); int how=atoi(v[4]),S=atoi(v[5]),G=atoi(v[6]),R=atoi(v[7]),learn=argc>8?atoi(v[8]):1,cut=argc>9?atoi(v[9]):0; k=LAW; w=HAND; long T=(long)(hours*3600/.132); static Being b,d; Rec rr={0,0};
    uint64_t other=being+1>2048?2001:being+1,oworld=world+1>2048?2001:world+1; long D=T/(DAY+NIGHT);
    if(how==5||how==6){ rr.up=malloc(D*sizeof*rr.up); rr.x=malloc(D*sizeof(Way)); ring_born(&d,other,&k); walkers(how==6?oworld:world,S,G,R); for(int i=0;i<910;i++) look(&d,&k,&w,&W0,0,OK,1,h,o,f,a); live(&d,T,0,S,G,R,1,0,&rr,0,other^0x3C3,0); }
    ring_born(&b,being,&k); walkers(world,S,G,R); for(int i=0;i<910;i++) look(&b,&k,&w,&W0,0,OK,1,h,o,f,a);
    static double Wb[N][N]; memcpy(Wb,b.l.W,sizeof Wb); FILE*log=getenv("LOG")?fopen(getenv("LOG"),"w"):0; Count c=live(&b,T,how,S,G,R,learn,cut,0,rr.up?&rr:0,being^0x3C3,log); if(log) fclose(log); double W1=0; for(int i=0;i<N*N;i++) W1+=pow(b.l.W[0][i]-Wb[0][i],2);
    double in=0; int ni=0,kn=0,hard=0,nh=0; for(int i=0;i<S;i++) if(wk[i].can) for(int j=0;j<R;j++){ double z=inside(&b,&k,&w,&W0,&wk[i].q[j]); in+=z; ni+=z>.6; kn++; if(wk[i].q[j].J>=4){ nh++; hard+=z>.6; } }
    printf("%llu plays %ld known %d of %d inside %.3f hard %d of %d good %.3f lategood %.3f keptgood %.3f keptbad %.3f silent %.3f moved %.4f\n",(unsigned long long)being,c.days,ni,kn,in/kn,hard,nh,c.days>c.silent?c.good/(double)(c.days-c.silent):0,c.lategood,c.goodn?c.keptgood/(double)c.goodn:0,c.badn?c.keptbad/(double)c.badn:0,c.silent/(double)c.days,sqrt(W1)); return 0;
}
