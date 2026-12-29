/* An independent walk of every state of the smallest whole-number core (written separately from tiny2.py, no shared code).
   For each of the 18,974,736 states: run on until it has been going for LIMIT looks, then follow one whole ring and judge it.  Prints how many states end in a healthy ring and the longest way there. */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
enum { X=4, M=5, S=2, E=7, Q=2, R=16, NX=2*X+1, NM=2*M+1 };
typedef struct { signed char x[2], w[4]; unsigned char r; } St;                       /* w = w00 w01 w10 w11 */
static int lim(int a,int m){ return a>m?m:a<-m?-m:a; }
static int near_(int a){ return a>=0?(a+1)/2:-((-a+1)/2); }                            /* a/2 rounded, halves away from zero (S = 2) */
static St step(St s)
{   int p=lim(near_(s.w[0]*s.x[0]+s.w[1]*s.x[1]),X),q=lim(near_(s.w[2]*s.x[0]+s.w[3]*s.x[1]),X); if(!p&&!q) p=1;
    int g0=p*s.w[0]+q*s.w[2],g1=p*s.w[1]+q*s.w[3]; int D[4]={E*s.w[0]-p*g0,E*s.w[1]-p*g1,E*s.w[2]-q*g0,E*s.w[3]-q*g1};
    for(int i=0;i<4;i++) if(D[i]) s.w[i]=lim(s.w[i]+(D[i]>0?1:-1),M);
    if(s.r%Q==0){ int k=s.r/Q,up=k<4?1:-1; static const int who[4]={0,1,3,2},sg[4]={1,1,1,-1}; int j=who[k%4]; s.w[j]=lim(s.w[j]+up*sg[k%4],M); }
    s.r=(s.r+1)%R; s.x[0]=p; s.x[1]=q; return s; }
static int same(St a,St b){ return !memcmp(a.x,b.x,2)&&!memcmp(a.w,b.w,4)&&a.r==b.r; }
static long code(St s){ long c=s.x[0]+X; c=c*NX+s.x[1]+X; for(int i=0;i<4;i++) c=c*NM+s.w[i]+M; return c*R+s.r; }
static St make(long c){ St s; s.r=c%R; c/=R; for(int i=3;i>=0;i--){ s.w[i]=c%NM-M; c/=NM; } s.x[1]=c%NX-X; c/=NX; s.x[0]=c-X; return s; }
static int healthy(St s,int*len)
{   St a=s; long e=0,m00=0,m11=0,m01=0,q=0; int n=0; do{ long v=a.x[0]*a.x[0]+a.x[1]*a.x[1]; e+=v; q+=v<=1; m00+=a.x[0]*a.x[0]; m11+=a.x[1]*a.x[1]; m01+=a.x[0]*a.x[1]; a=step(a); n++; if(n>100000) return 0; }while(!same(a,s));
    *len=n; double lev=e/(2.*n)/E, tr=(double)(m00+m11)/n, det=((double)m00*m11-(double)m01*m01)/n/n, d=tr*tr/4-det, r=d>0?d:0, lo=tr/2; { double g=r; for(int i=0;i<60;i++) g=g>0?.5*(g+r/g):0; lo-=g; }
    return lev>.5&&lev<1.6&&(double)q/n<.2&&n>2&&lo>.1*E; }
int main(void)
{   long T=(long)NX*NX*NM*NM*NM*NM*R; unsigned char*on=calloc(T,1); long good=0,bad=0,rings=0; int far=0,lens[64]={0};
    for(long c=0;c<T;c++){ St s=make(c); for(int i=0;i<400;i++) s=step(s); long k=code(s); if(!on[k]){ int n=0; int h=healthy(s,&n); St a=s; for(int i=0;i<n;i++){ on[code(a)]=h?1:2; a=step(a); } if(rings<64) lens[rings]=n; rings++; if(!n){ puts("no ring within 400 looks"); return 1; } } if(on[k]==1) good++; else bad++; }
    for(long c=0;c<T;c++){ St s=make(c); int i=0; while(!on[code(s)]){ s=step(s); i++; } if(i>far) far=i; }
    printf("states %ld, ending in a healthy ring %ld, not %ld, rings %ld (lengths",T,good,bad,rings); for(int i=0;i<rings&&i<64;i++) printf(" %d",lens[i]); printf("), longest way there %d looks = %.0f s\n",far,far*.132); return 0; }
