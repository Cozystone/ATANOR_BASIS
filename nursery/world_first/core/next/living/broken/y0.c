/* y0 SEED TRICK MINUTES : "when S has caught up on a tune, y = 0 again" (claim 1).
   After the hour every tune is played to a copy (hand held, nothing learnt) for 40 s ; the first 10 s are left out.  printed for each tune: how well the slow wires know it (S in W's place), and the size of what the hand would strike, |f_W-f_S| against |f_S| (0 = nothing left to strike) */
#define main shelf_main
#include "shelf_theirs.c"
#undef main
int main(int argc,char**v)
{
    uint64_t seed=strtoull(v[1],0,10); TRICK=atoi(v[2]); double minutes=atof(v[3]); NEW=4; OLD=4; KN=8; K=12; KEEP=.0125; H0=152; THR=.1; k=LAW; w=HAND; seedr(dq,77); static Life X; static Being c; grow(&X,seed,(seed-2001)%2==0,0,30); limbs(&X.W); const long T=(long)(minutes*60/.132); int on=-1; double wind=0;
    for(long t=0;t<T;t++){ double u[M]={0}; if(on>=0) play(&X,on,u); look(&X.b,&k,&w,&X.W,on>=0?u:0,OK,1,h,o,f,a); if(on>=0){ double p=0; for(int m=0;m<M;m++) p+=o[m]*u[m]; p/=.25*M; wind+=(p/KEEP-1)/H0; if(wind>1) wind=1; if(wind<=0) on=-1; } else { double top=THR; int hit=-1; for(int i=0;i<M;i++) if(fabs(a[limb[i]])>top){ top=fabs(a[limb[i]]); hit=i; } if(hit>=0){ on=lot(X.rl,K); wind=1; } } if(t%512==0) even(&X.b.l); }
    for(int j=0;j<KN;j++){ double s=inside(&X.b,&X.box[j],1),yy=0,ff=0; c=X.b; World q=X.W; Life*Z=&X; double ph=Z->ph[j]; for(int t=0;t<303;t++){ double u[M]={0}; play(Z,j,u); look(&c,&k,&w,&q,u,HELD,0,h,o,f,a); if(t<76) continue; double p[N],n,g=foresee(&c.l,&k,p,&n),Sx[N]; mul(c.l.S,c.l.x,Sx); for(int m=0;m<M;m++){ double fw=dot(c.l.C[m],p),fs=g*dot(c.l.C[m],Sx); yy+=(fw-fs)*(fw-fs); ff+=fs*fs; } } Z->ph[j]=ph;
        printf("%llu tune %d old %d settled %.4f rest %.4f\n",(unsigned long long)seed,j,X.old[j],s,sqrt(yy/ff)); }
    return 0;
}
