/* after SEED TRICK : is the being whole after such a life?  An hour in the room by its own hand, then all toys taken away for five minutes.
   printed: how far the learnt teeth are from the true ones (0 = right, 1 = as far as none) before and after ; share of the last four minutes that is its own turn ; share of looks in which a tooth passes (one look late: at most one in two) ;
   largest |x|2 per cell met in the whole hour ; size of the hand's strokes in the hour, mean and largest ; how soon after the last sound it is its own turn again */
#define main shelf_main
#include "shelf.c"
#undef main
static double teeth(const Life*x){ double e=0,z=0; for(int m=0;m<M;m++) for(int t=0;t<LAGS;t++) for(int l=0;l<L;l++){ double b=t==x->W.late?x->W.B[m][l]:0; e+=pow(x->b.D[m][t*L+l]-b,2); z+=b*b; } return sqrt(e/z); }
int main(int argc,char**v)
{
    uint64_t seed=strtoull(v[1],0,10); TRICK=argc>2?atoi(v[2]):0; NEW=4; OLD=4; KN=8; K=12; KEEP=.0125; H0=152; THR=.1; k=LAW; w=HAND; seedr(dq,77); static Life X; grow(&X,seed,(seed-2001)%2==0,0,30); limbs(&X.W); const long T=27272; int on=-1; double wind=0,top2=0,am=0,at=0; long an=0; double t0=teeth(&X);
    for(long t=0;t<T;t++){ double u[M]={0}; if(on>=0) play(&X,on,u); look(&X.b,&k,&w,&X.W,on>=0?u:0,OK,1,h,o,f,a); double q=dot(X.b.l.x,X.b.l.x)/N; if(q>top2) top2=q; q=0; for(int l=0;l<L;l++) q+=a[l]*a[l]; q=sqrt(q); if(on>=0&&q>.05){ am+=q; an++; if(q>at) at=q; } if(on>=0){ double p=0; for(int m=0;m<M;m++) p+=o[m]*u[m]; p/=.25*M; wind+=(p/KEEP-1)/H0; if(wind>1) wind=1; if(wind<=0) on=-1; } else { double top=THR; int hit=-1; for(int i=0;i<M;i++) if(fabs(a[limb[i]])>top){ top=fabs(a[limb[i]]); hit=i; } if(hit>=0){ on=lot(X.rl,K); wind=1; } } if(t%512==0) even(&X.b.l); }
    double t1=teeth(&X); long mine=0,pass=0; int first=-1; double loud=0; for(int t=0;t<2272;t++){ int p=look(&X.b,&k,&w,&X.W,0,OK,1,h,o,f,a); if(first<0&&X.b.mine) first=t; if(t>=454){ mine+=X.b.mine; pass+=p; for(int m=0;m<M;m++) loud+=o[m]*o[m]/M/1818; } }
    printf("%llu teethbefore %.4f teethafter %.4f ownturn %.3f pass %.3f ownturnafter %d loud %.3f largest %.2f stroke %.3f strokemax %.3f\n",(unsigned long long)seed,t0,t1,mine/1818.,pass/1818.,first,loud,top2,am/an,at); return 0;
}
