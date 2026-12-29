/* knowable HOURS SEED LEARN [HOW] : four boxes on four bells, as in habit.c.  Two of them always play the same tune (they can be known), two play a brand new tune every time (they never can).  Nobody sings, nothing is paid, no liking is written in ; the howl is not changed by one letter.
   Where does its hand end up?  share = part of the turns, in the last half of the life, that set a knowable box going (by lot : .5).  Which two bells carry the knowable ones changes from birth to birth.
   stay = after a knowable box, part of the turns that go to a knowable box again ; back = after an unknowable one, part of the turns that go to a knowable one
   HOW 0 its own hand ; 1 the box is drawn by lot when its hand strikes hard (the same being, the same moments, only WHICH box is taken out of its hand) */
#ifndef RING
#define RING "../howl/howl.h"
#endif
#include RING
#define K 4
#define PLAY 152
#ifndef PAUSE
#define PAUSE 15
#endif
static Law k; static Hand w; static World W0; static Being b; static double h[M],o[M],f[M],a[L];
static int limb[K]; static double weight[K],chord[K][M];
static double inside(const Being*b0,const Tune*q){ static Being G; G=*b0; double X=0,Y=0,Z=0,u[M]; for(int t=0;t<20;t++){ sing(q,20+t,u); look(&G,&k,&w,&W0,u,HELD,0,h,o,f,a); } for(int g=0;g<23;g++){ look(&G,&k,&w,&W0,0,SHORTCUT,0,h,o,f,a); sing(q,40+g,u); for(int m=0;m<M;m++){ X+=f[m]*u[m]; Y+=f[m]*f[m]; Z+=u[m]*u[m]; } } return X/sqrt(Y*Z+1e-300); }
static int follows(const Tune*q,int at,double thr){ for(int t=0;t<400;t++){ double u[M]; sing(q,at+t,u); int best=-1; double top=thr; for(int i=0;i<K;i++){ double z=0; for(int m=0;m<M;m++) z+=chord[i][m]*u[m]; z=fabs(z)/weight[i]; if(z>top){ top=z; best=i; } } if(best>=0) return best; } return -1; }
int main(int argc,char**v)
{
    double hours=atof(v[1]),thr=.6; uint64_t seed=strtoull(v[2],0,10); int learn=atoi(v[3]),how=argc>4?atoi(v[4]):0; k=LAW; w=HAND; ring_born(&b,seed,&k); uint64_t r[4],rn[4],rl[4]; seedr(r,seed^0xABC); bells(&W0,r); seedr(rn,seed^0x9A7); seedr(rl,seed^0x3C3); Tune box[K]; for(int i=0;i<K;i++) box[i]=fresh(r);
    int n=0; for(int l=0;l<L;l++){ double e=0; for(int m=0;m<M;m++) e+=W0.B[m][l]*W0.B[m][l]; if(e>0&&n<K){ weight[n]=sqrt(e); for(int m=0;m<M;m++) chord[n][m]=W0.B[m][l]/weight[n]; limb[n++]=l; } }
    static const int pair[6][2]={{0,1},{0,2},{0,3},{1,2},{1,3},{2,3}}; int can[K]={0}; can[pair[seed%6][0]]=can[pair[seed%6][1]]=1; int closed=1; for(int i=0;i<K;i++) if(can[i]){ int z=follows(&box[i],PLAY+PAUSE,thr); if(z<0||!can[z]) closed=0; }
    for(int i=0;i<910;i++) look(&b,&k,&w,&W0,0,OK,1,h,o,f,a);
    long T=(long)(hours*3600/.132); int on=-1,at=0,wait=0,last=-1; long all=0,turns=0,kn=0,sk=0,sn=0,bk=0,bn=0,own=0; Tune now; char tail[41]={0}; int tl=0; long q1=0,q1n=0;
    for(long t=0;t<T;t++){ double u[M]={0}; if(on>=0){ sing(&now,at,u); at++; } look(&b,&k,&w,&W0,on>=0?u:0,OK,learn,h,o,f,a);
        if(on>=0&&at>=PLAY){ last=on; on=-1; wait=PAUSE; } else if(on<0&&wait>0) wait--; else if(on<0){ int best=-1; double top=thr; for(int i=0;i<K;i++) if(fabs(a[limb[i]])>top){ top=fabs(a[limb[i]]); best=i; }
            if(best>=0){ if(how==1) best=(int)(uni(rl)*K); if(best>3) best=3; on=best; at=0; now=can[best]?box[best]:fresh(rn); all++; if(t<T/4){ q1n++; q1+=can[best]; } if(t>=T/2){ turns++; kn+=can[best]; if(last>=0){ if(can[last]){ sn++; sk+=can[best]; } else { bn++; bk+=can[best]; } } } char c=(can[best]?'A':'a')+best; if(tl<40) tail[tl++]=c; else { memmove(tail,tail+1,39); tail[39]=c; } } }
        if(t%512==0) even(&b.l); }
    double in=0; for(int i=0;i<K;i++) if(can[i]) in+=inside(&b,&box[i])/2; (void)own;
    printf("%llu plays %ld first %.3f share %.3f stay %.3f back %.3f knows %.3f closed %d %s\n",(unsigned long long)seed,all,q1n?q1/(double)q1n:0,turns?kn/(double)turns:0,sn?sk/(double)sn:-1,bn?bk/(double)bn:-1,in,closed,tl?tail:"-"); return 0;
}
