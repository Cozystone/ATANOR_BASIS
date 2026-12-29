/* room HOURS SEED [CUT LEARN THR] : the ring alone in a room where the toys answer with more than an echo.  The being is not changed by one letter.
   Under each of the four bells sits a musical box.  Struck hard (that limb swings beyond THR) it plays its own tune for 20 s, always from its beginning, then it must rest for a minute.  Nobody ever sings: whatever is heard was set going by its own hand.
   So the gear that was missing (the inside changes) can turn here only by way of the hand: foretell, strike, live through, change, foretell otherwise, strike otherwise.
   one line a birth: boxes heard, share of the time it plays itself, how far the wires moved, how well it goes on when a box stops, how well it knows each box at the end from a cue of 2.6 s. */
#ifndef RING
#define RING "ring.h"
#endif
#include RING
#define K 4
#define PLAY 152
#ifndef REST
#define REST 455
#endif
static Law k; static Hand w; static World W0; static Being b,G; static double h[M],o[M],f[M],a[L],s[M];
static double like(double X,double Y,double Z){ return X/sqrt(Y*Z+1e-300); }
/* a cue of n looks from place t0, then 23 looks (3 s) of its own hand, on a copy, nothing learnt */
static double knows(const Being*b0,const Tune*q,double t0,int n){ G=*b0; double X=0,Y=0,Z=0,u[M]; for(int t=0;t<n;t++){ sing(q,t0+t,u); look(&G,&k,&w,&W0,u,OK,0,h,o,f,a); } int g=0; for(int i=0;i<600&&g<23;i++) if(look(&G,&k,&w,&W0,0,OK,0,h,o,f,a)){ sing(q,t0+n+g,u); for(int m=0;m<M;m++){ X+=h[m]*u[m]; Y+=h[m]*h[m]; Z+=u[m]*u[m]; } g++; } return g<23?0:like(X,Y,Z); }
int main(int argc,char**v)
{
    double hours=atof(v[1]); uint64_t seed=strtoull(v[2],0,10); int cut=argc>3?atoi(v[3]):0,learn=argc>4?atoi(v[4]):1; double thr=argc>5?atof(v[5]):1.; uint64_t fid=argc>6?strtoull(v[6],0,10):0; k=LAW; w=HAND;
    ring_born(&b,seed,&k); if(fid) seedr(b.r,fid); uint64_t r[4]; seedr(r,seed^0xABC); bells(&W0,r); Tune box[K],never=fresh(r); for(int i=0;i<K;i++) box[i]=fresh(r); int limb[K],n=0; for(int l=0;l<L;l++){ double e=0; for(int m=0;m<M;m++) e+=W0.B[m][l]*W0.B[m][l]; if(e>0&&n<K) limb[n++]=l; }
    for(int i=0;i<910;i++) look(&b,&k,&w,&W0,0,OK,1,h,o,f,a);                                         /* the crib: two minutes with bells only */
    static double W1[N][N],S1[N][N]; memcpy(W1,b.l.W,sizeof W1); memcpy(S1,b.l.S,sizeof S1); double moved=0,x0[N]; static double Wp[N][N]; memcpy(Wp,b.l.W,sizeof Wp);
    int on=-1,at=0,rest[K]={0},count[K]={0},late[2][K]={{0}},last=-1,same=0,turns=0; long T=(long)(hours*3600/.132),mine=0,travel0=0; double path=0,X=0,Y=0,Z=0,go=0; int gn=0,g=99; long changes=0; char tail[64]=""; int tl=0;
    for(long t=0;t<T;t++){
        double u[M]={0}; if(on>=0){ sing(&box[on],at,u); at++; } memcpy(x0,b.l.x,sizeof x0);
        int y=look(&b,&k,&w,&W0,on>=0?u:0,cut,learn,h,o,f,a); mine+=on<0;
        double d=0; for(int j=0;j<N;j++) d+=(b.l.x[j]-x0[j])*(b.l.x[j]-x0[j]); path+=sqrt(d); if(d==0) travel0++;
        if(on<0&&last>=0&&g<23&&y){ sing(&box[last],PLAY+g,s); for(int m=0;m<M;m++){ X+=h[m]*s[m]; Y+=h[m]*h[m]; Z+=s[m]*s[m]; } if(++g==8){ go+=like(X,Y,Z); gn++; } }
        for(int i=0;i<K;i++) if(rest[i]) rest[i]--;
        if(on>=0&&at>=PLAY){ last=on; rest[on]=REST; on=-1; g=0; X=Y=Z=0; }
        else if(on<0){ int best=-1; double top=thr; for(int i=0;i<K;i++) if(!rest[i]&&fabs(a[limb[i]])>top){ top=fabs(a[limb[i]]); best=i; } if(best>=0){ on=best; at=0; count[best]++; if(t>=T/2) late[t>=T*3/4][best]++; if(turns&&best==last) same++; turns++; if(tl<40){ tail[tl++]='A'+best; } else { memmove(tail,tail+1,39); tail[39]='A'+best; } } }
        if(t%512==0) even(&b.l);
        if(t%64==63){ double z=0; for(int i=0;i<N*N;i++) z+=(b.l.W[0][i]-Wp[0][i])*(b.l.W[0][i]-Wp[0][i]); changes+=z>0; memcpy(Wp,b.l.W,sizeof Wp); }
    }
    double dW=0,dS=0,nW=0; for(int i=0;i<N*N;i++){ dW+=pow(b.l.W[0][i]-W1[0][i],2); dS+=pow(b.l.S[0][i]-S1[0][i],2); nW+=W1[0][i]*W1[0][i]; }
    printf("%llu plays %d A %d B %d C %d D %d same %.2f own %.3f inside %.4f wires %.4f slow %.4f changing %.2f goeson %.3f",(unsigned long long)seed,turns,count[0],count[1],count[2],count[3],turns>1?same/(double)(turns-1):0,mine/(double)T,path/T,sqrt(dW/nW),sqrt(dS/nW),changes/(T/64.),gn?go/gn:0);
    for(int i=0;i<K;i++) printf(" know%c %.3f",'A'+i,knows(&b,&box[i],20,20)); printf(" third"); for(int i=0;i<K;i++) printf(" %d",late[0][i]); printf(" fourth"); for(int i=0;i<K;i++) printf(" %d",late[1][i]); printf(" never %.3f last %s\n",knows(&b,&never,20,20),tail[0]?tail:"-"); return 0;
}
