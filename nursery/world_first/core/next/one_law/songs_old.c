/* songs_old HOURS SEED : the year's law (loop5.h, untouched : two speeds, sureness, trust, governor) hears the same songs as keep.c (songs=1), a new one every three minutes ; how much of the next look's sound does it miss, in the first and the last 30 s of a song */
#define M 4
#include <stdio.h>
#include <stdlib.h>
#include "../../loop5.h"
static double tone[3],cs[3][M],sn[3][M]; static uint64_t sr[4];
static void sing(long t,double*s){ if(t%1364==0){ double p=0; for(int j=0;j<3;j++){ tone[j]=6.283185307179586*exp(log(1/24.)+uni(sr)*(log(1/5.)-log(1/24.))); for(int m=0;m<M;m++){ cs[j][m]=normal(sr); sn[j][m]=normal(sr); p+=cs[j][m]*cs[j][m]+sn[j][m]*sn[j][m]; } } p=1/sqrt(p/2); for(int j=0;j<3;j++) for(int m=0;m<M;m++){ cs[j][m]*=p; sn[j][m]*=p; } }
    for(int m=0;m<M;m++) s[m]=0; for(int j=0;j<3;j++){ double a=cos(tone[j]*t),b=sin(tone[j]*t); for(int m=0;m<M;m++) s[m]+=cs[j][m]*a+sn[j][m]*b; } }
int main(int c,char**v){ static Loop b; Law k=LAW; uint64_t seed=strtoull(v[2],0,10); born(&b,seed,&k); seedr(sr,seed^0x50F6); const long END=(long)(atof(v[1])*3600/.132); double te=0,ts=0,ue=0,us=0;
    for(long t=0;t<END;t++){ double p[N],n,s[M],g=foresee(&b,&k,p,&n); sing(t,s); double e2=0,s2=0; for(int m=0;m<M;m++){ const double f=dot(b.C[m],p); e2+=(s[m]-f)*(s[m]-f); s2+=s[m]*s[m]; } const long u=t%1364; if(u>=1137){ te+=e2; ts+=s2; } if(u<227){ ue+=e2; us+=s2; } take(&b,&k,p,g,n,s,15,1); if(b.n%512==0) even(&b); }
    printf("%llu song_error_first_30s %.3f song_error_last_30s %.3f\n",(unsigned long long)seed,ue/us,te/ts); return 0; }
