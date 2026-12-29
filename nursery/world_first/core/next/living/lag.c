/* lag SEED [MINUTES HISS KEEP H0 TRICK] : why does the hand choose better in a body whose sound comes one look late?
   In a life by its own hand: y(t) = quick less slow foretelling of the sound at look t.  How much does y(t) go with the toy's sound j looks later, and the quick and the slow foretelling alone, and does the slow one simply foretell 'as just now'?
   all per loudness of the toy's sound, separately for new, old, hissing toys */
#define main shelf_main
#include "shelf.c"
#undef main
#define J 7
int main(int argc,char**v)
{
    uint64_t seed=strtoull(v[1],0,10); double minutes=argc>2?atof(v[2]):60; NEW=4; OLD=4; int HISS=argc>3?atoi(v[3]):4; KN=8; K=KN+HISS; KEEP=argc>4?atof(v[4]):.0125; H0=argc>5?atoi(v[5]):152; TRICK=argc>6?atoi(v[6]):0; THR=.1; k=LAW; w=HAND; seedr(dq,77);
    static Life X; grow(&X,seed,(seed-2001)%2==0,0,30); limbs(&X.W); const long T=(long)(minutes*60/.132); int on=-1,len=0; double wind=0; static double hy[J][M],hw[J][M],hs[J][M]; double Y[3][J]={{0}},Fw[3][J]={{0}},Fs[3][J]={{0}},prev[3]={0},LL[3]={0},LP[3]={0},SS[3]={0}; double up[M]={0};
    for(long t=0;t<T;t++){ double u[M]={0}; if(on>=0) play(&X,on,u);
        if(on>=0){ double Wx[N],Sx[N],nn=0; mul(X.b.l.W,X.b.l.x,Wx); mul(X.b.l.S,X.b.l.x,Sx); for(int i=0;i<N;i++) nn+=Wx[i]*Wx[i]; double g=sqrt((1+k.e/k.soft)/(1+nn/N/k.soft)); memmove(hy[1],hy[0],(J-1)*sizeof hy[0]); memmove(hw[1],hw[0],(J-1)*sizeof hw[0]); memmove(hs[1],hs[0],(J-1)*sizeof hs[0]); const int z=on>=KN?2:X.old[on]?1:0;
            for(int m=0;m<M;m++){ hw[0][m]=g*dot(X.b.l.C[m],Wx); hs[0][m]=g*dot(X.b.l.C[m],Sx); hy[0][m]=hw[0][m]-hs[0][m]; LL[z]+=u[m]*u[m]; SS[z]+=hs[0][m]*hs[0][m]; if(len>0){ prev[z]+=hs[0][m]*up[m]; } }
            for(int j=0;j<J&&j<=len;j++) for(int m=0;m<M;m++){ Y[z][j]+=hy[j][m]*u[m]; Fw[z][j]+=hw[j][m]*u[m]; Fs[z][j]+=hs[j][m]*u[m]; } memcpy(up,u,sizeof up); }
        look(&X.b,&k,&w,&X.W,on>=0?u:0,OK,1,h,o,f,a); if(on>=0){ double p=0; for(int m=0;m<M;m++) p+=o[m]*u[m]; p/=.25*M; wind+=(p/KEEP-1)/H0; if(wind>1) wind=1; len++; if(wind<=0) on=-1; } else { double top=THR; int hit=-1; for(int i=0;i<M;i++) if(fabs(a[limb[i]])>top){ top=fabs(a[limb[i]]); hit=i; } if(hit>=0){ on=lot(X.rl,K); wind=1; len=0; } } if(t%512==0) even(&X.b.l); }
    printf("%llu",(unsigned long long)seed); const char*nm[]={"new","old","hiss"}; for(int z=0;z<3;z++){ for(int j=0;j<J;j++) printf(" %s_y%d %.4f",nm[z],j,Y[z][j]/LL[z]); for(int j=0;j<J;j++) printf(" %s_w%d %.4f",nm[z],j,Fw[z][j]/LL[z]); for(int j=0;j<J;j++) printf(" %s_s%d %.4f",nm[z],j,Fs[z][j]/LL[z]); printf(" %s_slowlikejustnow %.4f",nm[z],prev[z]/sqrt(LL[z]*SS[z]+1e-300)); } printf("\n"); return 0;
}
