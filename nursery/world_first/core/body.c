/* The living loop in a body.  Three limbs; what a limb does is read straight off the loop's foresight (three fixed directions, given).
   A mobile hangs on one limb by a string; the loop sees how it swings (speed, place).  Nothing tells it what is good.
   free 2 min | tied to limb A | tied to limb B | back to A | string cut.       Asked: how much of all movement is in the tied limb (chance 1/3).
   Twin: the same birth, the same law, but what it sees is ANOTHER life's mobile (recorded), so its own doing changes nothing.
   body LIVES SEED0 BACK MOVE PULL T LAMF,HALF,QUICK,TRUST  [E] */
#include <stdio.h>
#include <stdlib.h>
#include "loop4.h"
#define TAU 6.283185307179586
#define PH 5
typedef struct { double share[PH][3],amount[PH],top[PH]; } Out;
static void live(uint64_t seed,const Law*k,double move,double pull,int T0,int T,const float*other,float*mine,Out*o,double*lo,double*hi)
{
    static Loop L; born(&L,seed,k); uint64_t r[4]; seedr(r,seed^0xB0D1); int lim[3]={0,1,2}; for(int i=2;i>0;i--){ int j=(int)(uni(r)*(i+1)),t=lim[i]; lim[i]=lim[j]; lim[j]=t; }
    double om=TAU/exp(log(8)+uni(r)*(log(20)-log(8))),ze=.03*exp(uni(r)*log(5)),th=0,ve=0,q[3]={0}; int tie[PH]={-1,lim[0],lim[1],lim[0],-1},t=0;
    memset(o,0,sizeof*o); *lo=9; *hi=0;
    for(int ph=0;ph<PH;ph++){ int len=ph?T:T0; double A[3][3]={{0}};
        for(int i=0;i<len;i++,t++){
            double a[N],n,g=foresee(&L,k,a,&n),f=.02*normal(r);
            for(int l=0;l<3;l++){ double m=move*dot(L.B[l],a),d=.5*(m-q[l]); q[l]+=d; A[i*3/len][l]+=fabs(d); if(l==tie[ph]) f+=pull*d; }
            for(int u=0;u<4;u++){ ve+=.25*(-om*om*th-2*ze*om*ve+f); th+=.25*ve; }
            double s[M]; s[0]=tanh(2*ve); if(M>1) s[1]=tanh(2*om*th);
            if(mine) for(int m=0;m<M;m++) mine[t*M+m]=(float)s[m];
            if(other) for(int m=0;m<M;m++) s[m]=other[t*M+m];
            take(&L,k,a,g,n,s,s,1); if(t%512==0) even(&L);
            if(t%100==99){ double v=level(&L); if(v<*lo) *lo=v; if(v>*hi) *hi=v; }
        }
        for(int j=0;j<3;j++){ double all=A[j][0]+A[j][1]+A[j][2]; int l=tie[ph]<0?lim[0]:tie[ph]; o->share[ph][j]=A[j][l]/all; if(j==2){ o->amount[ph]=all*3/len; o->top[ph]=A[j][l]>=A[j][0]&&A[j][l]>=A[j][1]&&A[j][l]>=A[j][2]; } }
    }
}
int main(int c,char**v)
{
    int lives=atoi(v[1]); uint64_t s0=strtoull(v[2],0,10); Law k=LAW; k.back=atof(v[3]); double move=atof(v[4]),pull=atof(v[5]); int T=atoi(v[6]),T0=900; double lf=1e-5; if(c>7){ sscanf(v[7],"%lf,%lf,%lf,%lf",&lf,&k.half,&k.quick,&k.trust); k.lam=1-lf; } if(c>8) k.e=atof(v[8]);
    int all=T0+4*T; float*rec=malloc(sizeof(float)*(size_t)lives*all*M); Out*A=calloc(lives,sizeof*A),*B=calloc(lives,sizeof*B); double lo=9,hi=0,l,h;
    for(int i=0;i<lives;i++){ live(s0+i,&k,move,pull,T0,T,0,rec+(size_t)i*all*M,&A[i],&l,&h); if(l<lo) lo=l; if(h>hi) hi=h; }
    for(int i=0;i<lives;i++) live(s0+i,&k,move,pull,T0,T,rec+(size_t)((i+7)%lives)*all*M,0,&B[i],&l,&h);
    const char*nm[PH]={"free","first","second","first again","cut"}; printf("back %s move %s pull %s T %d %s e %g M %d |",v[3],v[4],v[5],T,c>7?v[7]:"-",k.e,M);
    double gain[PH]; for(int p=0;p<PH;p++){ double a[3]={0},b[3]={0},ta=0,tb=0,ma=0,mb=0; for(int i=0;i<lives;i++){ for(int j=0;j<3;j++){ a[j]+=A[i].share[p][j]/lives; b[j]+=B[i].share[p][j]/lives; } ta+=A[i].top[p]/lives; tb+=B[i].top[p]/lives; ma+=A[i].amount[p]/lives; mb+=B[i].amount[p]/lives; }
        gain[p]=a[2]-b[2]; printf(" %s %.2f>%.2f>%.2f (twin %.2f>%.2f>%.2f) most %.0f%%/%.0f%% amount %.2f/%.2f |",nm[p],a[0],a[1],a[2],b[0],b[1],b[2],100*ta,100*tb,ma,mb); }
    printf(" gain %+.2f %+.2f %+.2f | level %.2f..%.2f\n",gain[1],gain[2],gain[3],lo,hi); return 0;
}
