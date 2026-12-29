/* stay SEED TRICK BEFOREmin HOURS : the drawing says: with learning off each toy's pull is a fixed number, so it is held for ever or let go at once.
   The being lives BEFORE minutes, then learning is switched off for HOURS ; every stay begun after that is written down by toy.
   one line per toy: kind, number of ended stays, shortest and longest ended stay (looks), how many ended stays were longer than 3 H0, held to the end (1/0) and how long */
#define main shelf_main
#include "shelf_theirs.c"
#undef main
int main(int argc,char**v)
{
    uint64_t seed=strtoull(v[1],0,10); TRICK=atoi(v[2]); double before=atof(v[3]),hours=atof(v[4]); NEW=4; OLD=4; KN=8; K=12; KEEP=.0125; H0=152; THR=.1; k=LAW; w=HAND; seedr(dq,77); static Life X; grow(&X,seed,(seed-2001)%2==0,0,30); limbs(&X.W);
    const long T0=(long)(before*60/.132),T=T0+(long)(hours*3600/.132); int on=-1,fresh_=0; double wind=0; long len=0,n[KM]={0},mn[KM],mx[KM]={0},big[KM]={0},hold[KM]={0}; double sum[KM]={0}; for(int i=0;i<KM;i++) mn[i]=1L<<40;
    for(long t=0;t<T;t++){ double u[M]={0}; const int learn=t<T0; if(on>=0) play(&X,on,u); look(&X.b,&k,&w,&X.W,on>=0?u:0,OK,learn,h,o,f,a);
        if(on>=0){ double p=0; for(int m=0;m<M;m++) p+=o[m]*u[m]; p/=.25*M; wind+=(p/KEEP-1)/H0; if(wind>1) wind=1; len++; if(wind<=0){ if(fresh_){ n[on]++; sum[on]+=len; if(len<mn[on]) mn[on]=len; if(len>mx[on]) mx[on]=len; if(len>3*H0) big[on]++; } on=-1; } }
        else { double top=THR; int hit=-1; for(int i=0;i<M;i++) if(fabs(a[limb[i]])>top){ top=fabs(a[limb[i]]); hit=i; } if(hit>=0){ on=lot(X.rl,K); wind=1; len=0; fresh_=!learn; } }
        if(learn&&t%512==0) even(&X.b.l); }
    if(on>=0&&fresh_) hold[on]=len;
    for(int j=0;j<K;j++) printf("%llu toy %d kind %d stays %ld short %ld mean %.1f long %ld over %ld endhold %ld\n",(unsigned long long)seed,j,j>=KN?2:X.old[j]?1:0,n[j],n[j]?mn[j]:0,n[j]?sum[j]/n[j]:0,mx[j],big[j],hold[j]);
    return 0;
}
