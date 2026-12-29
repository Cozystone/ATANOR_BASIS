#define main main_body
#include "body.c"
#undef main
/* does the loop KNOW which limb swings the mobile?  the wire from "limb l is about to move" to "the mobile will swing": C' W W' B_l */
int main(int c,char**v)
{   int lives=24; double back=atof(v[1]),move=atof(v[2]); Law k=LAW; k.back=back; if(c>3){ double lf; sscanf(v[3],"%lf,%lf,%lf,%lf",&lf,&k.half,&k.quick,&k.trust); k.lam=1-lf; } static Loop L; double K[PH][3]={{0}},sr=0,pr=0,mr=0; int ns=0;
    for(int s0=0;s0<lives;s0++){
        born(&L,9001+s0,&k); uint64_t r[4]; seedr(r,(9001+s0)^0xB0D1); int lim[3]={0,1,2}; for(int i=2;i>0;i--){ int j=(int)(uni(r)*(i+1)),t=lim[i]; lim[i]=lim[j]; lim[j]=t; }
        double om=TAU/exp(log(8)+uni(r)*(log(20)-log(8))),ze=.03*exp(uni(r)*log(5)),th=0,ve=0,q[3]={0}; int tie[PH]={-1,lim[0],lim[1],lim[0],-1};
        for(int ph=0;ph<PH;ph++){ for(int i=0;i<1350;i++){ double a[N],n,g=foresee(&L,&k,a,&n),f=.02*normal(r); for(int l=0;l<3;l++){ double m=move*dot(L.B[l],a),d=.5*(m-q[l]); mr+=d*d/3; q[l]+=d; if(l==tie[ph]) f+=d; }
                for(int u=0;u<4;u++){ ve+=.25*(-om*om*th-2*ze*om*ve+f); th+=.25*ve; } double s[M]; s[0]=tanh(2*ve); if(M>1) s[1]=tanh(2*om*th); sr+=s[0]*s[0]; ns++;
                double z[N],b[N]; for(int j=0;j<N;j++){ z[j]=0; for(int m=0;m<M;m++) z[j]+=L.C[m][j]*s[m]; } for(int j=0;j<N;j++){ b[j]=0; for(int u=0;u<N;u++) b[j]+=L.W[u][j]*z[u]; } double onC=0; for(int m=0;m<M;m++){ double t=dot(b,L.C[m]); onC+=t*t; } pr+=dot(b,b)-onC;
                take(&L,&k,a,g,n,s,s,1); }
            for(int j=0;j<3;j++){ double t=0; for(int i=0;i<N;i++){ double wb=0,wc=0; for(int u=0;u<N;u++){ wb+=L.W[u][i]*L.B[lim[j]][u]; wc+=L.W[u][i]*L.C[0][u]; } t+=wb*wc; } K[ph][j]+=t/lives; } }
    }
    printf("back %g move %g M %d | rms swing %.2f, push off the sense cells %.2f, limb step %.3f | wire from limb A, B, other to the swing:",back,move,M,sqrt(sr/ns),back*sqrt(pr/ns),sqrt(mr/ns)); const char*nm[PH]={"free","A tied","B tied","A again","cut"}; for(int p=0;p<PH;p++) printf("  %s %+.2f %+.2f %+.2f",nm[p],K[p][0],K[p][1],K[p][2]); printf("\n"); return 0; }
