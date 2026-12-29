/* The real PC's four senses, as recorded by the two test copies (out/real_2/everything), heard again by loops with different laws.
   pc FILE SEEDS FORGET HOW PARAMS : mean wrongness over the second half of the record, against "as just now" and "nothing". */
#include <stdio.h>
#include <stdlib.h>
#include "loopq.h"
typedef struct { uint64_t look; double v[M]; uint64_t sum; } Word;
int main(int c,char**v)
{
    FILE*f=fopen(v[1],"rb"); static Word w[2000000]; size_t n=fread(w,sizeof(Word),2000000,f); fclose(f); int seeds=atoi(v[2]); if(getenv("SPREAD")) SPREAD=atoi(getenv("SPREAD")); if(getenv("RATE")) RATE=atof(getenv("RATE")); Law k=LAW; k.lam=1-atof(v[3]); k.how=atoi(v[4]); if(c>5){ sscanf(v[5],"%lf,%lf,%lf,%lf,%lf",&k.lamf,&k.half,&k.quick,&k.sleep,&k.trust); k.lamf=1-k.lamf; }
    double W=0,S=0,O=0,G=0; long K=0,GK=0; double lo=9,hi=0; static Loop L; static double z[2000000][M];
    double me[M]={0},de[M]; for(int m=0;m<M;m++) de[m]=1; for(size_t i=0;i<n;i++) for(int m=0;m<M;m++){ double g=i<500?1/(i+1.):2e-3; me[m]+=g*(w[i].v[m]-me[m]); double d=w[i].v[m]-me[m]; de[m]+=g*(d*d-de[m]); double y=d/sqrt(de[m]+1e-12); if(y>3) y=3; if(y<-3) y=-3; z[i][m]=.5*y; }
    for(int s=1;s<=seeds;s++){ born(&L,s,&k); uint64_t t=w[0].look; for(size_t i=0;i<n;i++){ while(t<w[i].look){ look(&L,&k,0,1,0); t++; double l=level(&L); if(i>n/2){ if(l<lo) lo=l; if(l>hi) hi=l; } } double said[M],e=look(&L,&k,z[i],1,said); t++; if(L.n%1024==0||i%1024==0) even(&L);
        if(i>n/2&&i>0&&w[i].look==w[i-1].look+1){ W+=e; double a=0,b=0; for(int m=0;m<M;m++){ a+=(z[i][m]-z[i-1][m])*(z[i][m]-z[i-1][m]); b+=z[i][m]*z[i][m]; } S+=a/M/k.e; O+=b/M/k.e; K++; } } }
    printf("%-8s how %s %-26s | wrong %.3f  as just now %.3f  nothing %.3f | level %.2f..%.2f | %ld looks | trust %.2g counts %.3f R %.2g spread %d\n",v[3],v[4],c>5?v[5]:"",W/K,S/K,O/K,lo,hi,K/seeds,L.T>0?L.T:k.trust,L.hb,L.R,SPREAD); return 0;
}
