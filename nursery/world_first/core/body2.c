/* The living loop plugged into a body that has its own spontaneous rhythm.
   Body (given, as spinal rhythm is): three limbs, each a little loop of two cells, one shared level:  y <- tanh(R y + drive) ; R <- R (1 + eps(1 - |y|^2/(6 e)))
   Living loop (loop4.h, 64 cells): feels the six limb cells and the swing of the mobile, foretells all of it, learns all the time.
   The way back: the swing that came runs back along the loop's OWN wires, to the limb whose movement foretold it:  drive = back * (wire from limb cell to swing) * swing.
   So: no reward, no separate table of causes; what drives the limb is what the loop has learnt to foretell.
   Story: free 2 min | string on limb A | on B | on A again | cut.   Twin: sees another life's mobile (recorded).
   body2 LIVES SEED0 BACK T LAMF,HALF,QUICK,TRUST [NIGHT_HOURS] [E6] */
#include <stdio.h>
#include <stdlib.h>
#define M 7
#define L_ 1
#include "loop4.h"
#define TAU 6.283185307179586
#define PH 5
typedef struct { double share[PH][3],amount[PH],wire[PH][3]; int top[PH]; double lo,hi; } Out;
static double E6=.04,WIND=.02,FIDGET=1e-3,BIG=.5,JIT=0; static int WAY=0;
static void live(uint64_t seed,const Law*k,double back,int T0,int T,const float*other,float*mine,Out*o)
{
    static Loop L; born(&L,seed,k); uint64_t r[4]; seedr(r,seed^0xB0D1); int lim[3]={0,1,2}; for(int i=2;i>0;i--){ int j=(int)(uni(r)*(i+1)),t=lim[i]; lim[i]=lim[j]; lim[j]=t; }
    double R[6][6]={{0}},y[6],q[3]={0}; for(int l=0;l<3;l++){ double h=TAU/exp(log(8)+uni(r)*(log(20)-log(8))),z=1.1; R[2*l][2*l]=R[2*l+1][2*l+1]=z*cos(h); R[2*l][2*l+1]=-z*sin(h); R[2*l+1][2*l]=z*sin(h); } for(int i=0;i<6;i++){ y[i]=.3*normal(r); for(int j=0;j<6;j++) R[i][j]+=.02*normal(r); }
    double om=TAU/exp(log(8)+uni(r)*(log(20)-log(8))),ze=.03*exp(uni(r)*log(5)),th=0,ve=0,s[M]={0}; int tie[PH]={-1,lim[0],lim[1],lim[0],-1},t=0;
    memset(o,0,sizeof*o); o->lo=9;
    for(int ph=0;ph<PH;ph++){ int len=ph?T:T0; double A[3][3]={{0}};
        for(int i=0;i<len;i++,t++){
            /* the way back: along the loop's own wires, from the swing to the six felt limb cells */
            double d6[6]={0}; if(back>0){ double w[N]; for(int j=0;j<N;j++){ w[j]=0; for(int u=0;u<N;u++) w[j]+=L.C[6][u]*(WAY?L.S[u][j]:L.W[u][j]); } for(int c=0;c<6;c++) d6[c]=back*dot(w,L.C[c])*s[6]; }
            double a6[6],n6=0; for(int c=0;c<6;c++){ double u=d6[c]; for(int j=0;j<6;j++) u+=R[c][j]*y[j]; a6[c]=tanh(u)+FIDGET*normal(r); n6+=a6[c]*a6[c]; }
            if(JIT>0) for(int l=0;l<3;l++){ double h=JIT*normal(r),p=a6[2*l],b=a6[2*l+1]; a6[2*l]=cos(h)*p-sin(h)*b; a6[2*l+1]=sin(h)*p+cos(h)*b; }
            double up=.01*(1-n6/6/E6); if(up<-.1) up=-.1; for(int c=0;c<6;c++) for(int j=0;j<6;j++) R[c][j]*=1+up;
            double f=WIND*normal(r); for(int l=0;l<3;l++){ double d=.5*(y[2*l]-q[l]); q[l]+=d; A[i*3/len][l]+=fabs(d); if(l==tie[ph]) f+=d; }
            memcpy(y,a6,sizeof y);
            for(int u=0;u<4;u++){ ve+=.25*(-om*om*th-2*ze*om*ve+f); th+=.25*ve; }
            s[6]=tanh(2*ve); if(mine) mine[t]=(float)s[6]; if(other) s[6]=other[t]; for(int c=0;c<6;c++) s[c]=y[c]/sqrt(E6)*BIG;
            double a[N],n,g=foresee(&L,k,a,&n); take(&L,k,a,g,n,s,0,1); if(t%512==0) even(&L);
            if(t%100==99){ double v=level(&L); if(v<o->lo) o->lo=v; if(v>o->hi) o->hi=v; }
        }
        for(int j=0;j<3;j++){ double all=A[j][0]+A[j][1]+A[j][2]; int l=tie[ph]<0?lim[0]:tie[ph]; o->share[ph][j]=A[j][l]/all; if(j==2){ o->amount[ph]=all*3/len; o->top[ph]=A[j][l]>=A[j][0]&&A[j][l]>=A[j][1]&&A[j][l]>=A[j][2]; } }
        for(int j=0;j<3;j++){ double z=0; for(int c=0;c<2;c++){ double w=0; for(int u=0;u<N;u++) for(int v=0;v<N;v++) w+=L.C[6][u]*L.W[u][v]*L.C[2*lim[j]+c][v]; z+=w*w; } o->wire[ph][j]=sqrt(z); }
    }
}
int main(int c,char**v)
{
    int lives=atoi(v[1]); uint64_t s0=strtoull(v[2],0,10); Law k=LAW; double back=atof(v[3]); int T=atoi(v[4]),T0=900; double lf=1e-5; if(c>5){ sscanf(v[5],"%lf,%lf,%lf,%lf",&lf,&k.half,&k.quick,&k.trust); k.lam=1-lf; } if(c>6) E6=atof(v[6]); if(c>7) WIND=atof(v[7]); if(c>8) FIDGET=atof(v[8]); if(c>9) BIG=atof(v[9]); if(c>10) WAY=atoi(v[10]); if(c>11) JIT=atof(v[11]);
    int all=T0+4*T; float*rec=malloc(sizeof(float)*(size_t)lives*all); Out*A=calloc(lives,sizeof*A),*B=calloc(lives,sizeof*B); double lo=9,hi=0;
    for(int i=0;i<lives;i++){ live(s0+i,&k,back,T0,T,0,rec+(size_t)i*all,&A[i]); if(A[i].lo<lo) lo=A[i].lo; if(A[i].hi>hi) hi=A[i].hi; }
    for(int i=0;i<lives;i++) live(s0+i,&k,back,T0,T,rec+(size_t)((i+7)%lives)*all,0,&B[i]);
    const char*nm[PH]={"free","first","second","first again","cut"}; printf("back %s T %d law %s e6 %g wind %g fidget %g big %g way %d jitter %g |",v[3],T,c>5?v[5]:"-",E6,WIND,FIDGET,BIG,WAY,JIT);
    double gain[PH]; for(int p=0;p<PH;p++){ double a[3]={0},b[3]={0},ta=0,tb=0,ma=0,mb=0; for(int i=0;i<lives;i++){ for(int j=0;j<3;j++){ a[j]+=A[i].share[p][j]/lives; b[j]+=B[i].share[p][j]/lives; } ta+=A[i].top[p]/(double)lives; tb+=B[i].top[p]/(double)lives; ma+=A[i].amount[p]/lives; mb+=B[i].amount[p]/lives; }
        gain[p]=a[2]-b[2]; printf(" %s %.2f>%.2f>%.2f (twin %.2f) most %.0f%%/%.0f%% amount %.2f/%.2f |",nm[p],a[0],a[1],a[2],b[2],100*ta,100*tb,ma,mb); }
    printf(" wires A,B,other:"); for(int p=1;p<4;p++){ double w[3]={0}; for(int i=0;i<lives;i++) for(int j=0;j<3;j++) w[j]+=A[i].wire[p][j]/lives; printf(" %.2f %.2f %.2f;",w[0],w[1],w[2]); }
    printf(" gain %+.2f %+.2f %+.2f | level %.2f..%.2f\n",gain[1],gain[2],gain[3],lo,hi); return 0;
}
