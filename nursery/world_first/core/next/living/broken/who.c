/* who SEED TRICK MINUTES : who holds the toy?   The own life of the drawing (shelf_theirs.c, untouched, same salt, body one look late), counted look by look:
     share of the looks with a toy sounding in which the law thinks it is its OWN turn (then it strikes the WHOLE foretelling plus fidget, not quick-less-slow)
     share of the push (own sound . toy's sound) that comes from strokes made in "own turn" while a toy sounds, by kind of toy (new, old, unknowable)
     how the hold would have gone without them is another program (who_cut)
   and how far the learnt table is off, at the start, and after the hour */
#define main shelf_main
#include "shelf_theirs.c"
#undef main
static double teeth(const Life*x){ double e=0,z=0; for(int m=0;m<M;m++) for(int t=0;t<LAGS;t++) for(int l=0;l<L;l++){ double b=t==x->W.late?x->W.B[m][l]:0; e+=pow(x->b.D[m][t*L+l]-b,2); z+=b*b; } return sqrt(e/z); }
int main(int argc,char**v)
{
    uint64_t seed=strtoull(v[1],0,10); TRICK=atoi(v[2]); double minutes=atof(v[3]); NEW=4; OLD=4; KN=8; K=12; KEEP=.0125; H0=152; THR=.1; k=LAW; w=HAND; seedr(dq,77); static Life X; grow(&X,seed,(seed-2001)%2==0,0,30); limbs(&X.W); const long T=(long)(minutes*60/.132);
    int on=-1,len=0; double wind=0; int was[LAGS+2]={0}; long looks[3]={0},mineon[3]={0},first=0,stays=0,quiet=0,quietmine=0; double pm[3]={0},po[3]={0},t0=teeth(&X); double am=0,ao=0; long nm=0,no=0;
    for(long t=0;t<T;t++){ double u[M]={0}; if(on>=0) play(&X,on,u); const int mine=X.b.mine; memmove(was+1,was,LAGS*sizeof(int)); was[0]=mine; look(&X.b,&k,&w,&X.W,on>=0?u:0,OK,1,h,o,f,a);
        if(on>=0){ const int z=on>=KN?2:X.old[on]?1:0; double p=0,s=0; for(int m=0;m<M;m++) p+=o[m]*u[m]; p/=.25*M; for(int l=0;l<L;l++) s+=a[l]*a[l]; looks[z]++; mineon[z]+=mine; if(was[X.W.late]) pm[z]+=p; else po[z]+=p; if(mine){ am+=sqrt(s); nm++; } else { ao+=sqrt(s); no++; } wind+=(p/KEEP-1)/H0; if(wind>1) wind=1; len++; if(wind<=0) on=-1; }
        else { quiet++; quietmine+=mine; double top=THR; int hit=-1; for(int i=0;i<M;i++) if(fabs(a[limb[i]])>top){ top=fabs(a[limb[i]]); hit=i; } if(hit>=0){ on=lot(X.rl,K); wind=1; len=0; stays++; } }
        if(t%512==0) even(&X.b.l); }
    const char*nk[]={"new","old","hiss"}; printf("%llu stays %ld quiet %.3f quietmine %.3f",(unsigned long long)seed,stays,quiet/(double)T,quiet?quietmine/(double)quiet:0); for(int z=0;z<3;z++) printf(" %s_looks %ld %s_ownturn %.4f %s_pushown %.5f %s_pushother %.5f",nk[z],looks[z],nk[z],looks[z]?mineon[z]/(double)looks[z]:0,nk[z],looks[z]?pm[z]/looks[z]:0,nk[z],looks[z]?po[z]/looks[z]:0); printf(" strokeown %.3f strokeother %.3f teeth0 %.4f teeth1 %.4f\n",nm?am/nm:0,no?ao/no:0,t0,teeth(&X)); return 0;
}
