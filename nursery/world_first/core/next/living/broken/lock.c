/* lock SEED HOURS TOYS NEWBELLS [name=value] : a grown being whose bells change (its teeth no longer fit), alone in a silent room (TOYS 0) or on the shelf (TOYS 1).
   The teeth are learnt only in its own turn ; its own sound that the teeth do not foretell counts as somebody else's ; the old ring rests then, so its turn comes back ; the new hand goes on striking.
   Built twice: GEAR=1 the drawing, GEAR=0 the ring of the year.
   printed at 1, 5, 20 min, 1, 2, 4, 8, 24 h: share of the looks since the last reading in its own turn ; error of the teeth ; how hard it strikes ; level inside ; how much it still knows (S) of the nursery's old tunes */
#define main shelf_main
#include "shelf_theirs.c"
#undef main
static double teeth(const Life*x){ double e=0,z=0; for(int m=0;m<M;m++) for(int t=0;t<LAGS;t++) for(int l=0;l<L;l++){ double b=t==x->W.late?x->W.B[m][l]:0; e+=pow(x->b.D[m][t*L+l]-b,2); z+=b*b; } return sqrt(e/z); }
int main(int argc,char**v)
{
    uint64_t seed=strtoull(v[1],0,10); double hours=atof(v[2]); int toys=atoi(v[3]),nb=atoi(v[4]); TRICK=0; NEW=4; OLD=4; KN=8; K=12; KEEP=.0125; H0=152; THR=.1; k=LAW; w=HAND; seedr(dq,77); static Life X; grow(&X,seed,(seed-2001)%2==0,0,30); double hiss=0; for(int i=5;i<argc;i++) if(!strncmp(v[i],"hiss=",5)) hiss=atof(v[i]+5);
    if(nb){ World W; uint64_t r[4]; seedr(r,seed^0xBE77); bells(&W,r); W.late=X.W.late; if(nb==1) X.W=W; else for(int m=0;m<M;m++) for(int l=0;l<L;l++) X.W.B[m][l]*=nb==2?-1:nb==3?2:.5; } X.W.hiss=hiss; limbs(&X.W);
    const double at[]={1/60.,5/60.,20/60.,1,2,4,8,24,48}; int na=0,on=-1; double wind=0,hit2=0; long own=0,span=0; const long T=(long)(hours*3600/.132);
    for(long t=0;t<T;t++){ double u[M]={0}; if(on>=0) play(&X,on,u); own+=X.b.mine; look(&X.b,&k,&w,&X.W,on>=0?u:0,OK,1,h,o,f,a); span++; for(int l=0;l<L;l++) hit2+=a[l]*a[l];
        if(on>=0){ double p=0; for(int m=0;m<M;m++) p+=o[m]*u[m]; p/=.25*M; wind+=(p/KEEP-1)/H0; if(wind>1) wind=1; if(wind<=0) on=-1; }
        else if(toys){ double top=THR; int hit=-1; for(int i=0;i<M;i++) if(fabs(a[limb[i]])>top){ top=fabs(a[limb[i]]); hit=i; } if(hit>=0){ on=lot(X.rl,K); wind=1; } }
        if(t%512==0) even(&X.b.l);
        if(t+1>=(long)(at[na]*3600/.132)||t+1==T){ double os=0,ns=0; for(int j=0;j<KN;j++){ double q=inside(&X.b,&X.box[j],1); if(X.old[j]) os+=q/OLD; else ns+=q/NEW; }
            printf("%llu way h%.2f own %.4f teeth %.4f strike %.4f level %.3f old %.4f new %.4f\n",(unsigned long long)seed,at[na],own/(double)span,teeth(&X),sqrt(hit2/span),dot(X.b.l.x,X.b.l.x)/N,os,ns); fflush(stdout); own=0; span=0; hit2=0; if(++na>8) break; } }
    return 0;
}
