/* round HOURS BEING WORLD HOW K U [LEARN] [CUT] [MM] : the unchanged ring in a wood in which every thing leads somewhere.
   K things.  By day one of them runs in the open (DAY looks), then it is dark (NIGHT looks) and the thing runs on, unheard.
   r = how far the hand went along with it in the dark = sum(hand . place) / sum(place . place).
     r > FAR  : the hand has come to where the thing goes : there the next thing starts up, always the same one, next[i] (drawn by lot when the world was made)
     r > NEAR : it went along a part of the way and lost it : the same thing starts up again
     else     : it has strayed : any thing, by lot, if the hand moved at all.  A hand that does not move: r = 0 and nothing starts up ; it stays dark.
   U of the K things change their way every night (never to be known).
   HOW  0 the wood ; 1 by lot every day ; 2 in turn ; 3 perfect knowledge: the MM easiest that can be known, in turn ; 4 always the same (the first that can be known)
        5 copied: what another being heard in this wood ; 6 copied by number from another being in another wood ; 7 the wood, but where a thing leads is drawn anew every time */
#include "lamp.h"
#ifndef FAR
#define FAR .5
#endif
#ifndef NEAR
#define NEAR .2
#endif
#undef KM
#define KM 512
typedef struct { Way q; int can,next; } Thing;
static Law k; static Hand w; static World W0; static Thing th[KM]; static uint64_t rn[4]; static double h[M],o[M],f[M],a[L];
static void wood_born(uint64_t ws,int K,int U)
{
    static const int JJ[6]={1,2,3,4,6,8}; uint64_t r[4]; seedr(r,ws^0xABC); bells(&W0,r); seedr(rn,ws^0x9A7); static int can[KM]; for(int i=0;i<K;i++) can[i]=i>=U; for(int i=K-1;i>0;i--){ int j=(int)(uni(r)*(i+1)); int t=can[i]; can[i]=can[j]; can[j]=t; }
    int e=0; for(int i=0;i<K;i++){ int J=can[i]?JJ[e++%6]:JJ[(int)(uni(r)*6)]; th[i].q=way(r,J); th[i].can=can[i]; do th[i].next=(int)(uni(r)*K); while(th[i].next==i||th[i].next>=K); }
}
typedef struct { int*up; Way*x; } Rec;
typedef struct { long days,good,silent,far,near,stray; int distinct,late; } Count;
static Count live(Being*b,long T,int how,int K,int learn,int cut,int mm,Rec*rec,const Rec*play,uint64_t lot,FILE*log)
{
    Count c; memset(&c,0,sizeof c); uint64_t rl[4]; seedr(rl,lot); int up=-1,turn=0; static int order[KM]; static char seen[KM],late[KM]; memset(seen,0,sizeof seen); memset(late,0,sizeof late); for(int i=0;i<K;i++) order[i]=i; for(int i=0;i<K;i++) for(int j=i+1;j<K;j++){ int x=order[i],y=order[j],vx=th[x].can?th[x].q.J:99,vy=th[y].can?th[y].q.J:99; if(vy<vx){ order[i]=y; order[j]=x; } }
    int first=0; while(first<K-1&&!th[first].can) first++; const int P=DAY+NIGHT; long D=T/P;
    for(long d=0;d<D;d++){
        if(up>=0&&!th[up].can) th[up].q=way(rn,th[up].q.J); double C=0,Q=0,H=0;
        for(int j=0;j<NIGHT;j++){ long t=d*P+j; look(b,&k,&w,&W0,0,cut,learn,h,o,f,a); if(t%512==0) even(&b->l); double s[M]={0}; if(up>=0) go(&th[up].q,t,s); for(int m=0;m<M;m++){ C+=o[m]*s[m]; Q+=s[m]*s[m]; H+=o[m]*o[m]; } }
        double r=Q>0?C/Q:0; int was=up; if(r>FAR){ c.far++; up=how==7?(int)(uni(rl)*K):th[up].next; } else if(r>NEAR) c.near++; else if(H>.01*NIGHT){ c.stray++; up=(int)(uni(rl)*K); } else up=-1; if(up>=K) up=K-1; (void)was;
        if(how==1) up=(int)(uni(rl)*K); else if(how==2) up=(turn++)%K; else if(how==3) up=order[d%mm]; else if(how==4) up=first; else if(how==5||how==6) up=play->up[d]; if(up>=K) up=K-1;
        if(how==5&&up>=0) th[up].q=play->x[d]; if(rec){ rec->up[d]=up; if(up>=0) rec->x[d]=th[up].q; } if(log) fprintf(log,"%ld %d %c %.2f\n",d,up,up<0?'-':th[up].can?'A':'x',r);
        c.days++; if(up>=0){ c.good+=th[up].can; seen[up]=1; if(d>=D*3/4) late[up]=1; } else c.silent++;
        for(int j=NIGHT;j<P;j++){ long t=d*P+j; double u[M]={0}; if(up>=0) go(&th[up].q,t,u); look(b,&k,&w,&W0,up>=0?u:0,cut,learn,h,o,f,a); if(t%512==0) even(&b->l); }
    }
    for(int i=0;i<K;i++){ c.distinct+=seen[i]; c.late+=late[i]; } return c;
}
int main(int argc,char**v)
{
    double hours=atof(v[1]); uint64_t being=strtoull(v[2],0,10),world=strtoull(v[3],0,10); int how=atoi(v[4]),K=atoi(v[5]),U=atoi(v[6]),learn=argc>7?atoi(v[7]):1,cut=argc>8?atoi(v[8]):0,mm=argc>9?atoi(v[9]):6; k=LAW; w=HAND; long T=(long)(hours*3600/.132); static Being b,d; Rec R={0,0};
    uint64_t other=being+1>2048?2001:being+1,oworld=world+1>2048?2001:world+1; long D=T/(DAY+NIGHT);
    if(how==5||how==6){ R.up=malloc(D*sizeof*R.up); R.x=malloc(D*sizeof(Way)); ring_born(&d,other,&k); wood_born(how==6?oworld:world,K,U); for(int i=0;i<910;i++) look(&d,&k,&w,&W0,0,OK,1,h,o,f,a); live(&d,T,0,K,1,0,0,&R,0,other^0x3C3,0); }
    ring_born(&b,being,&k); wood_born(world,K,U); for(int i=0;i<910;i++) look(&b,&k,&w,&W0,0,OK,1,h,o,f,a);
    static double Wb[N][N]; memcpy(Wb,b.l.W,sizeof Wb); FILE*log=getenv("LOG")?fopen(getenv("LOG"),"w"):0; Count c=live(&b,T,how,K,learn,cut,mm,0,R.up?&R:0,being^0x3C3,log); if(log) fclose(log); double W1=0; for(int i=0;i<N*N;i++) W1+=pow(b.l.W[0][i]-Wb[0][i],2);
    double in=0; int ni=0,kn=0,hard=0,nh=0; for(int i=0;i<K;i++) if(th[i].can){ double z=inside(&b,&k,&w,&W0,&th[i].q); in+=z>0?z:0; ni+=z>.6; kn++; if(th[i].q.J>=4){ nh++; hard+=z>.6; } }
    printf("%llu plays %ld known %d of %d inside %.3f hard %d of %d good %.3f far %.3f near %.3f stray %.3f silent %.3f distinct %d late %d moved %.4f\n",(unsigned long long)being,c.days,ni,kn,in,hard,nh,c.days>c.silent?c.good/(double)(c.days-c.silent):0,c.far/(double)c.days,c.near/(double)c.days,c.stray/(double)c.days,c.silent/(double)c.days,c.distinct,c.late,sqrt(W1)); return 0;
}
