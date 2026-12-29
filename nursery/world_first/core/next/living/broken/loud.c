/* loud SEED TRICK MINUTES SPREAD [SAME] : the drawing's room, but every toy has its own loudness, exp(SPREAD*normal) (in the drawing every tune has exactly the same loudness, set by the maker in fresh()).
   By the form the push is s.(f_W - f_S), so it grows with the SQUARE of the loudness while KEEP stays the same: a loud tune should hold the hand long after it is known, a soft one never.
   SAME=1: KEEP is set in the measure of each toy's own loudness (a toy as easy to keep going whether loud or soft) - to see what the drawing owes to its equal loudness.
   One line per toy: loudness, kind (0 new, 1 old, 2 unknowable), share of the time under the own hand and under the lottery, settled likeness at the end under both */
#define main shelf_main
#include "shelf_theirs.c"
#undef main
static double loud[KM];
int main(int argc,char**v)
{
    uint64_t seed=strtoull(v[1],0,10); TRICK=atoi(v[2]); double minutes=atof(v[3]),spread=atof(v[4]); int same=argc>5?atoi(v[5]):0; NEW=4; OLD=4; KN=8; K=12; KEEP=.0125; H0=152; THR=.1; k=LAW; w=HAND; seedr(dq,77); static Life A0,X; grow(&A0,seed,(seed-2001)%2==0,0,30); const long T=(long)(minutes*60/.132);
    { uint64_t r[4]; seedr(r,(2001+((seed-2001)/2)*2)^0x51D); for(int j=0;j<K;j++) loud[j]=exp(spread*normal(r)); }
    double share[2][KM]={{0}},set[2][KM]={{0}},now[2][KM]={{0}};
    for(int y=0;y<2;y++){ X=A0; uint64_t rl[4]; seedr(rl,seed^0x777^SALT); limbs(&X.W); int on=-1,c=0; double wind=0;
        for(long t=0;t<T;t++){ double u[M]={0}; if(y==1){ if(t%H0==0) c=lot(rl,K); on=c; } if(on>=0){ play(&X,on,u); for(int m=0;m<M;m++) u[m]*=loud[on]; } look(&X.b,&k,&w,&X.W,on>=0?u:0,y==0?OK:HELD,1,h,o,f,a);
            if(on>=0){ share[y][on]+=1./T; if(y==0){ double p=0; for(int m=0;m<M;m++) p+=o[m]*u[m]; p/=.25*M; if(same) p/=loud[on]*loud[on]; wind+=(p/KEEP-1)/H0; if(wind>1) wind=1; if(wind<=0) on=-1; } }
            else if(y==0){ double top=THR; int hit=-1; for(int i=0;i<M;i++) if(fabs(a[limb[i]])>top){ top=fabs(a[limb[i]]); hit=i; } if(hit>=0){ on=lot(X.rl,K); wind=1; } }
            if(t%512==0) even(&X.b.l); }
        for(int j=0;j<KN;j++){ set[y][j]=inside(&X.b,&X.box[j],1); now[y][j]=inside(&X.b,&X.box[j],0); } }
    for(int j=0;j<K;j++) printf("%llu toy %d kind %d loud %.4f own %.4f lot %.4f setown %.4f setlot %.4f nowown %.4f nowlot %.4f\n",(unsigned long long)seed,j,j>=KN?2:X.old[j]?1:0,loud[j],share[0][j],share[1][j],set[0][j],set[1][j],now[0][j],now[1][j]);
    return 0;
}
