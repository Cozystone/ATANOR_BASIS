/* cut SEED : the deciding cut, in the middle of a life.  Half an hour in the main room by its own hand ; then three copies of the same being live the next half hour:
     whole ; with learning switched off ; with the hand cut from the world.
   printed: stays begun, longest stay, share of time at new / old / hissing toys, relative change of the slow and quick wires and of the hand's table in that half hour, and the look at which any of them changed for the last time.
   And the sum behind the push, look by look in the first half hour, for new, old and hissing toys: s.(fW-fS) = 1/2(|s-fS|^2-|s-fW|^2) + 1/2(|fW|^2-|fS|^2), all by |s|^2 */
#define main shelf_main
#include "shelf.c"
#undef main
static Life A0,X; static double W1[N*N],S1[N*N],D1[M*LT];
int main(int argc,char**v)
{
    uint64_t seed=strtoull(v[1],0,10); NEW=4; OLD=4; KN=8; K=12; KEEP=.0125; H0=152; THR=.1; k=LAW; w=HAND; seedr(dq,77); grow(&A0,seed,(seed-2001)%2==0,0,30); limbs(&A0.W); const long T=13636; int on=-1,len=0; double wind=0; double sum[3][4]={{0}}; long n[3]={0};
    for(long t=0;t<T;t++){ double u[M]={0}; if(on>=0) play(&A0,on,u);
        if(on>=0){ double Wx[N],Sx[N],nn=0; mul(A0.b.l.W,A0.b.l.x,Wx); mul(A0.b.l.S,A0.b.l.x,Sx); for(int i=0;i<N;i++) nn+=Wx[i]*Wx[i]; double g=sqrt((1+k.e/k.soft)/(1+nn/N/k.soft)),p=0,ew=0,es=0,fw=0,fs=0,ss=0; for(int m=0;m<M;m++){ double a1=g*dot(A0.b.l.C[m],Wx),a2=g*dot(A0.b.l.C[m],Sx); p+=u[m]*(a1-a2); ew+=(u[m]-a1)*(u[m]-a1); es+=(u[m]-a2)*(u[m]-a2); fw+=a1*a1; fs+=a2*a2; ss+=u[m]*u[m]; } int z=on>=KN?2:A0.old[on]?1:0; sum[z][0]+=p; sum[z][1]+=.5*(es-ew); sum[z][2]+=.5*(fw-fs); sum[z][3]+=ss; n[z]++; }
        look(&A0.b,&k,&w,&A0.W,on>=0?u:0,OK,1,h,o,f,a); if(on>=0){ double p=0; for(int m=0;m<M;m++) p+=o[m]*u[m]; p/=.25*M; wind+=(p/KEEP-1)/H0; if(wind>1) wind=1; if(wind<=0) on=-1; } else { double top=THR; int hit=-1; for(int i=0;i<M;i++) if(fabs(a[limb[i]])>top){ top=fabs(a[limb[i]]); hit=i; } if(hit>=0){ on=lot(A0.rl,K); wind=1; } } if(t%512==0) even(&A0.b.l); }
    printf("%llu",(unsigned long long)seed); const char*nm[]={"new","old","hiss"}; for(int z=0;z<3;z++) printf(" %s_push %.4f %s_halfdiff %.4f %s_loud %.4f",nm[z],sum[z][0]/sum[z][3],nm[z],sum[z][1]/sum[z][3],nm[z],sum[z][2]/sum[z][3]);
    memcpy(W1,A0.b.l.W,sizeof W1); memcpy(S1,A0.b.l.S,sizeof S1); memcpy(D1,A0.b.D,sizeof D1); const int on0=on; const double wind0=wind; const char*c[]={"whole","off","held"};
    for(int y=0;y<3;y++){ X=A0; on=on0; wind=wind0; int stays=0,longest=0,longends=0; len=0; long tt[3]={0},last=0,lastS=0; static Being was; for(long t=0;t<T;t++){ double u[M]={0}; if(on>=0) play(&X,on,u); was=X.b; look(&X.b,&k,&w,&X.W,on>=0?u:0,y==2?HELD:OK,y!=1,h,o,f,a); if(memcmp(was.l.W,X.b.l.W,sizeof was.l.W)||memcmp(was.l.S,X.b.l.S,sizeof was.l.S)||memcmp(was.D,X.b.D,sizeof was.D)) last=t+1;
            if(on>=0){ double p=0; for(int m=0;m<M;m++) p+=o[m]*u[m]; p/=.25*M; wind+=(p/KEEP-1)/H0; if(wind>1) wind=1; len++; if(len>longest) longest=len; tt[on>=KN?2:X.old[on]?1:0]++; if(wind<=0){ on=-1; if(len>3*H0) longends++; } } else { double top=THR; int hit=-1; if(y!=2) for(int i=0;i<M;i++) if(fabs(a[limb[i]])>top){ top=fabs(a[limb[i]]); hit=i; } if(hit>=0){ on=lot(X.rl,K); wind=1; len=0; stays++; } } if(t%512==0&&y!=1&&(y!=2||t<200)) even(&X.b.l); }
        double dW=0,dS=0,dD=0,w0=0,s0=0,d0=0; for(int i=0;i<N*N;i++){ dW+=pow(X.b.l.W[0][i]-W1[i],2); w0+=W1[i]*W1[i]; dS+=pow(X.b.l.S[0][i]-S1[i],2); s0+=S1[i]*S1[i]; } for(int i=0;i<M*LT;i++){ dD+=pow(X.b.D[0][i]-D1[i],2); d0+=D1[i]*D1[i]; }
        printf(" %s_longends %d %s_longgoing %d",c[y],longends,c[y],on>=0&&len>3*H0); printf(" %s_stays %d %s_longest %d %s_new %.3f %s_old %.3f %s_hiss %.3f %s_dW %.6f %s_dS %.6f %s_dD %.6f %s_lastchange %ld",c[y],stays,c[y],longest,c[y],tt[0]/(double)T,c[y],tt[1]/(double)T,c[y],tt[2]/(double)T,c[y],sqrt(dW/w0),c[y],sqrt(dS/s0),c[y],sqrt(dD/d0),c[y],last); }
    printf("\n"); return 0;
}
