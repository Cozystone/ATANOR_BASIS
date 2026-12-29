/* lamp HOURS BEING WORLD HOW K U [LEARN] [CUT] [MM] : the unchanged ring in the room with the lamp in its own hand (lamp.h).
   HOW  0 the law of the room: up in the light is what its hand went along with in the dark
        1 as many things up as in life 0 of the same being, day for day, but WHICH is drawn by lot ; 2 the next ones in turn
        3 perfect knowledge: the MM easiest things that can be known are up every day ; 4 always the same: the first MM things, whatever they are
        5 copied: day for day what another being (BEING+1) had up while it lived in this very room is played to it
        6 copied by number: the things with the same numbers are up as in the life of another being in another room
   K things, U of them never the same.  The others have 1,2,3,4,6,8 tones. */
#include "lamp.h"
typedef struct { Way q; int can; double C,P; } Thing;
static Law k; static Hand w; static World W0; static Thing th[KM]; static uint64_t rn[4]; static double h[M],o[M],f[M],a[L];
static void room_born(uint64_t ws,int K,int U)
{
    static const int JJ[6]={1,2,3,4,6,8}; uint64_t r[4]; seedr(r,ws^0xABC); bells(&W0,r); seedr(rn,ws^0x9A7); int can[KM]; for(int i=0;i<K;i++) can[i]=i>=U; for(int i=K-1;i>0;i--){ int j=(int)(uni(r)*(i+1)); int t=can[i]; can[i]=can[j]; can[j]=t; }
    int e=0; for(int i=0;i<K;i++){ int J=can[i]?JJ[e++%6]:JJ[(int)(uni(r)*6)]; th[i].q=way(r,J); th[i].can=can[i]; th[i].C=th[i].P=0; }
}
typedef struct { unsigned long long*up; Way*x; } Rec;   /* what was up on every day ; and the ways of the never-the-same things, day by day */
typedef struct { long days,sum,good,silent; double lateup,lategood; int distinct; } Count;
static Count live(Being*b,long T,int how,int K,int learn,int cut,int mm,Rec*rec,const Rec*play,uint64_t lot,char*tail)
{
    Count c; memset(&c,0,sizeof c); uint64_t rl[4]; seedr(rl,lot); unsigned long long up=0,seen=0; int turn=0,order[KM]; for(int i=0;i<K;i++) order[i]=i; for(int i=0;i<K;i++) for(int j=i+1;j<K;j++){ int x=order[i],y=order[j],vx=th[x].can?th[x].q.J:99,vy=th[y].can?th[y].q.J:99; if(vy<vx){ order[i]=y; order[j]=x; } }
    const int P=DAY+NIGHT; long D=T/P;
    for(long d=0;d<D;d++){
        /* the dark */
        for(int i=0;i<K;i++){ if(!th[i].can) th[i].q=(play&&how==5)?play->x[d*K+i]:way(rn,th[i].q.J); if(rec) rec->x[d*K+i]=th[i].q; th[i].C=th[i].P=0; }
        for(int j=0;j<NIGHT;j++){ long t=d*P+j; look(b,&k,&w,&W0,0,cut,learn,h,o,f,a); if(t%512==0) even(&b->l); for(int i=0;i<K;i++){ double s[M]; go(&th[i].q,t,s); for(int m=0;m<M;m++){ th[i].C+=o[m]*s[m]; th[i].P+=s[m]*s[m]; } } }
        up=0; int n=0; for(int i=0;i<K;i++) if(th[i].C>THETA*th[i].P){ up|=1ull<<i; n++; }
        if(how==1||how==2){ n=__builtin_popcountll(play->up[d]); up=0; for(int e=0;e<n;){ int i=how==1?(int)(uni(rl)*K):(turn=(turn+1)%K); if(i<K&&!(up>>i&1)){ up|=1ull<<i; e++; } } } else if(how==3){ up=0; for(int e=0;e<mm&&e<K;e++) up|=1ull<<order[e]; } else if(how==4){ up=(1ull<<mm)-1; } else if(how==5||how==6) up=play->up[d];
        if(rec) rec->up[d]=up; int g=0; n=0; for(int i=0;i<K;i++) if(up>>i&1){ n++; g+=th[i].can; } c.days++; c.sum+=n; c.good+=g; c.silent+=n==0; seen|=up; if(d>=D*3/4){ c.lateup+=n/(double)(D-D*3/4); c.lategood+=g/(double)(D-D*3/4); }
        /* the light */
        for(int j=NIGHT;j<P;j++){ long t=d*P+j; double u[M]={0}; for(int i=0;i<K;i++) if(up>>i&1){ double s[M]; go(&th[i].q,t,s); for(int m=0;m<M;m++) u[m]+=s[m]; } look(b,&k,&w,&W0,up?u:0,cut,learn,h,o,f,a); if(t%512==0) even(&b->l); }
    }
    c.distinct=__builtin_popcountll(seen); if(tail){ int z=0; for(int i=0;i<K;i++) if(up>>i&1) tail[z++]=(th[i].can?'A':'a')+i%26; tail[z]=0; } return c;
}
int main(int argc,char**v)
{
    double hours=atof(v[1]); uint64_t being=strtoull(v[2],0,10),world=strtoull(v[3],0,10); int how=atoi(v[4]),K=atoi(v[5]),U=atoi(v[6]),learn=argc>7?atoi(v[7]):1,cut=argc>8?atoi(v[8]):0,mm=argc>9?atoi(v[9]):4; k=LAW; w=HAND; long T=(long)(hours*3600/.132); static Being b,d; Rec R={0,0};
    uint64_t other=being+1>2048?2001:being+1,oworld=world+1>2048?2001:world+1; long D=T/(DAY+NIGHT);
    if(how==1||how==2||how==5||how==6){ R.up=malloc(D*sizeof*R.up); R.x=malloc(D*K*sizeof(Way)); ring_born(&d,how<=2?being:other,&k); room_born(how==6?oworld:world,K,U); for(int i=0;i<910;i++) look(&d,&k,&w,&W0,0,OK,1,h,o,f,a); live(&d,T,0,K,1,0,0,&R,0,1,0); }
    ring_born(&b,being,&k); room_born(world,K,U); for(int i=0;i<910;i++) look(&b,&k,&w,&W0,0,OK,1,h,o,f,a);
    char tail[KM+1]={0}; static double Wb[N][N]; memcpy(Wb,b.l.W,sizeof Wb); Count c=live(&b,T,how,K,learn,cut,mm,0,R.up?&R:0,being^0x3C3,tail); double W1=0; for(int i=0;i<N*N;i++) W1+=pow(b.l.W[0][i]-Wb[0][i],2);
    double in=0; int ni=0,kn=0,hard=0,nh=0; for(int i=0;i<K;i++) if(th[i].can){ double z=inside(&b,&k,&w,&W0,&th[i].q); in+=z; ni+=z>.6; kn++; if(th[i].q.J>=4){ nh++; hard+=z>.6; } }
    printf("%llu plays %ld known %d of %d inside %.3f hard %d of %d good %.3f up %.2f silent %.3f lateup %.2f lategood %.2f distinct %d moved %.4f last %s\n",(unsigned long long)being,c.days,ni,kn,in/kn,hard,nh,c.sum?c.good/(double)c.sum:0,c.sum/(double)c.days,c.silent/(double)c.days,c.lateup,c.lategood,c.distinct,sqrt(W1),tail[0]?tail:"-"); return 0;
}
