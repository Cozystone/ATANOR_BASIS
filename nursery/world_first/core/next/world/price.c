/* price HOURS SEED HOW K U [m] : what can choosing be worth in the wood at all?  The hand is held ; the experimenter lets one thing after another run in the open for PLAY looks, PAUSE looks of quiet between.
   K things, U of them go another way every time they come out (they can never be known) ; the others have 1,2,3,4,6 or 8 tones, by lot.
   HOW 0 by lot ; 1 in turn ; 2 always the same one (the first that can be known)
       3 oracle: always the least known of those that can be known ; 4 oracle: the best known of those not yet known (.8), else the least known
       5 oracle: stays with one until it is known (.8), then the least known ; 6 oracle: a timetable, the m easiest that can be known in turn ; 7 mindless timetable: the first m things in turn, whatever they are
   printed at the end of the life: how many of those that can be known are known (inside > .6), mean likeness, share of the plays spent on what can be known */
#include "wood.h"
#ifndef PAUSE
#define PAUSE 45
#endif
#define KM 64
static Law k; static Hand w; static World W0; static Being b; static double h[M],o[M],f[M],a[L];
int main(int argc,char**v)
{
    double hours=atof(v[1]); uint64_t seed=strtoull(v[2],0,10); int how=atoi(v[3]),K=atoi(v[4]),U=atoi(v[5]),mm=argc>6?atoi(v[6]):4; k=LAW; w=HAND; ring_born(&b,seed,&k); uint64_t r[4],r3[4],rn[4]; seedr(r,seed^0xABC); bells(&W0,r); seedr(r3,seed^0x5151); seedr(rn,seed^0x9A7);
    static const int JJ[6]={1,2,3,4,6,8}; Way q[KM]; int can[KM],order[KM]; for(int i=0;i<K;i++){ can[i]=i>=U; } for(int i=K-1;i>0;i--){ int j=(int)(uni(r)*(i+1)); int t=can[i]; can[i]=can[j]; can[j]=t; }
    int e=0; for(int i=0;i<K;i++){ int J=can[i]?JJ[e++%6]:JJ[(int)(uni(r)*6)]; q[i]=way(r,J); } for(int i=0;i<K;i++) order[i]=i; for(int i=0;i<K;i++) for(int j=i+1;j<K;j++){ int x=order[i],y=order[j]; int vx=can[x]?q[x].J:99,vy=can[y]?q[y].J:99; if(vy<vx){ order[i]=y; order[j]=x; } }
    for(int i=0;i<910;i++) look(&b,&k,&w,&W0,0,OK,1,h,o,f,a);
    long T=(long)(hours*3600/.132),n=0,good=0; int c=0,first=0; while(!can[first]) first++; c=first; double t0=0;
    for(long t=0;t<T;){
        if(how==0) c=(int)(uni(r3)*K); else if(how==1) c=(int)(n%K); else if(how==2) c=first; else if(how==6) c=order[n%mm]; else if(how==7) c=(int)(n%mm);
        else { double z[KM]; for(int i=0;i<K;i++) z[i]=can[i]?inside(&b,&k,&w,&W0,&q[i]):9; int low=-1,best=-1; for(int i=0;i<K;i++) if(can[i]){ if(low<0||z[i]<z[low]) low=i; if(z[i]<.8&&(best<0||z[i]>z[best])) best=i; } if(how==3) c=low; if(how==4) c=best>=0?best:low; if(how==5&&!(n>0&&z[c]<.8)) c=low; }
        if(c>=K) c=K-1; if(!can[c]) q[c]=way(rn,q[c].J); good+=can[c]; n++;
        for(int i=0;i<PLAY&&t<T;i++,t++){ double u[M]; go(&q[c],t0+t,u); look(&b,&k,&w,&W0,u,HELD,1,h,o,f,a); if(t%512==0) even(&b.l); } for(int i=0;i<PAUSE&&t<T;i++,t++) look(&b,&k,&w,&W0,0,HELD,1,h,o,f,a); }
    double in=0; int ni=0,kn=0; int hard=0,nh=0; for(int i=0;i<K;i++) if(can[i]){ double z=inside(&b,&k,&w,&W0,&q[i]); in+=z; ni+=z>.6; kn++; if(q[i].J>=4){ nh++; hard+=z>.6; } }
    printf("%llu plays %ld known %d of %d inside %.3f hard %d of %d good %.2f\n",(unsigned long long)seed,n,ni,kn,in/kn,hard,nh,good/(double)n); return 0;
}
