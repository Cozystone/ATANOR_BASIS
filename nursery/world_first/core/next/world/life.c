/* life HOURS BEING WORLD HOW K U REST [LEARN] [CUT] : the unchanged ring in the wood of things that run, hide and run on (wood.h).
   HOW  0 the wood itself decides which thing runs (the one its hand has met and lost)
        1 the same being, the same moments, but WHICH thing runs is drawn by lot ; 2 in turn ; 3 always the same one (the first that can be known) ; 4 an oracle: the least known of those that can be known
        5 copied: what another being (BEING+1) heard while it lived in this very wood is played to it, its own hand changes nothing
        6 copied by number: the thing with the same number runs at the same moments as in the life of another being in another wood
   K things, U of them never the same.  The others have 1,2,3,4,6,8 tones.
   printed: how often something ran ; how often one was had ; known at the end (inside > .6) of those that can be known ; share of the runs that were of things that can be known ; again = part of the runs after a run of a knowable thing that are of the same thing again */
#include "wood.h"
#ifndef HOLD
#define HOLD 24
#endif
#ifndef REACH
#define REACH 4.                                                                                  /* over how many looks the thing feels the hand */
#endif
#define KM 64
typedef struct { Way q; int can; double A,E; int run,met; long gone; } Thing;
static Law k; static Hand w; static World W0; static Thing th[KM]; static uint64_t rn[4]; static double h[M],o[M],f[M],a[L];
static void wood_born(uint64_t ws,int K,int U)
{
    static const int JJ[6]={1,2,3,4,6,8}; uint64_t r[4]; seedr(r,ws^0xABC); bells(&W0,r); seedr(rn,ws^0x9A7); int can[KM]; for(int i=0;i<K;i++) can[i]=i>=U; for(int i=K-1;i>0;i--){ int j=(int)(uni(r)*(i+1)); int t=can[i]; can[i]=can[j]; can[j]=t; }
    int e=0; for(int i=0;i<K;i++){ int J=can[i]?JJ[e++%6]:JJ[(int)(uni(r)*6)]; memset(&th[i],0,sizeof th[i]); th[i].q=way(r,J); th[i].can=can[i]; th[i].A=th[i].E=1; }
}
static void still(int K){ for(int i=0;i<K;i++){ th[i].A=th[i].E=1; th[i].run=th[i].met=0; } }
typedef struct { long plays,good,had,again,againn,quiet; int distinct; long first3; } Count;
/* one life. rec: if given, what runs at every look is written there (-1 = nothing) ; play: if given, what runs is read from there */
typedef struct { signed char*out; float*u; } Rec;
static Count live(Being*b,long T,int how,int K,long rest,int learn,int cut,Rec*rec,const Rec*play,uint64_t lot,char*tail)
{
    Count c; memset(&c,0,sizeof c); uint64_t rl[4]; seedr(rl,lot); int out=-1,at=0,last=-1,first=0,turn=0; int seen[KM]={0}; int tl=0; while(first<K&&!th[first].can) first++;
    for(long t=0;t<T;t++){
        double u[M]={0}; if(play&&how==5){ out=play->out[t]; for(int m=0;m<M;m++) u[m]=play->u[t*M+m]; if(out>=0&&(t==0||play->out[t-1]!=out||at>=PLAY)){ at=0; c.plays++; c.good+=th[out].can; if(!seen[out]){ seen[out]=1; c.distinct++; } } if(out>=0) at++; }
        else if(out>=0){ go(&th[out].q,t,u); at++; }
        if(rec){ rec->out[t]=out; for(int m=0;m<M;m++) rec->u[t*M+m]=u[m]; }
        look(b,&k,&w,&W0,out>=0?u:0,cut,learn,h,o,f,a); if(t%512==0) even(&b->l); c.quiet+=out<0;
        if(play&&how==5) continue;
        if(out>=0){ if(at>=PLAY){ if(!th[out].can) th[out].q=way(rn,th[out].q.J); last=out; out=-1; still(K); } for(int i=0;i<K;i++) if(th[i].gone) th[i].gone--; continue; }
        int bolt=-1,longest=0; for(int i=0;i<K;i++){ Thing*x=&th[i]; if(x->gone){ x->gone--; continue; } double s[M],p=0,e=0; go(&x->q,t+1,s); go(&x->q,t,s); for(int m=0;m<M;m++){ p+=s[m]*s[m]; e+=(s[m]-o[m])*(s[m]-o[m]); } x->A+=(p-x->A)/REACH; x->E+=(e-x->E)/REACH;
            if(x->A>2*x->E){ x->met=1; if(++x->run>=HOLD){ c.had++; x->gone=rest; x->A=x->E=1; x->run=x->met=0; } } else if(x->met){ if(x->run>=longest){ longest=x->run; bolt=i; } x->run=x->met=0; } }
        if(play&&how==6){ bolt=(t+1<T&&play->out[t+1]>=0&&play->out[t]<0)?play->out[t+1]:-1; }
        else if(bolt>=0&&how){ int free[KM],n=0; for(int i=0;i<K;i++) if(!th[i].gone) free[n++]=i; if(how==1) bolt=free[(int)(uni(rl)*n)]; else if(how==2){ do turn=(turn+1)%K; while(th[turn].gone); bolt=turn; } else if(how==3) bolt=first; else if(how==4){ double low=9; for(int i=0;i<K;i++) if(th[i].can&&!th[i].gone){ double z=inside(b,&k,&w,&W0,&th[i].q); if(z<low){ low=z; bolt=i; } } } }
        if(bolt>=0){ out=bolt; at=0; c.plays++; c.good+=th[bolt].can; if(!seen[bolt]){ seen[bolt]=1; c.distinct++; } if(last>=0&&th[last].can){ c.againn++; c.again+=last==bolt; } if(tail){ char z=(th[bolt].can?'A':'a')+bolt%26; if(tl<60) tail[tl++]=z; else { memmove(tail,tail+1,59); tail[59]=z; } } still(K); }
    }
    return c;
}
int main(int argc,char**v)
{
    double hours=atof(v[1]); uint64_t being=strtoull(v[2],0,10),world=strtoull(v[3],0,10); int how=atoi(v[4]),K=atoi(v[5]),U=atoi(v[6]); long rest=atol(v[7]); int learn=argc>8?atoi(v[8]):1,cut=argc>9?atoi(v[9]):0; k=LAW; w=HAND; long T=(long)(hours*3600/.132); static Being b,d; Rec R={0,0};
    uint64_t other=being+1>2048?2001:being+1,oworld=world+1>2048?2001:world+1;
    if(how>=5){ R.out=malloc(T); R.u=malloc(T*M*sizeof(float)); ring_born(&d,other,&k); wood_born(how==5?world:oworld,K,U); for(int i=0;i<910;i++) look(&d,&k,&w,&W0,0,OK,1,h,o,f,a); live(&d,T,0,K,rest,1,0,&R,0,other,0); }
    ring_born(&b,being,&k); wood_born(world,K,U); for(int i=0;i<910;i++) look(&b,&k,&w,&W0,0,OK,1,h,o,f,a);
    char tail[61]={0}; double W1=0; static double Wb[N][N]; memcpy(Wb,b.l.W,sizeof Wb); Count c=live(&b,T,how,K,rest,learn,cut,0,how>=5?&R:0,being^0x3C3,tail); for(int i=0;i<N*N;i++) W1+=pow(b.l.W[0][i]-Wb[0][i],2);
    double in=0; int ni=0,kn=0,hard=0,nh=0; for(int i=0;i<K;i++) if(th[i].can){ double z=inside(&b,&k,&w,&W0,&th[i].q); in+=z; ni+=z>.6; kn++; if(th[i].q.J>=4){ nh++; hard+=z>.6; } }
    printf("%llu plays %ld known %d of %d inside %.3f hard %d of %d good %.3f had %ld again %.3f distinct %d quiet %.3f moved %.4f %s\n",(unsigned long long)being,c.plays,ni,kn,in/kn,hard,nh,c.plays?c.good/(double)c.plays:0,c.had,c.againn?c.again/(double)c.againn:0,c.distinct,c.quiet/(double)T,sqrt(W1),tail[0]?tail:"-"); return 0;
}
