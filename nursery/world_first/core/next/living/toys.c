/* toys MINUTES SEED K KN MODE [KEEP H0 THR] : the being alone among K toys, nobody else in the room.  KN of them always sing their own tune, the others hiss (every look new).
   A toy at rest is set going by a hard knock (a limb beyond THR) ; which toy comes to hand is by lot (a box of toys).  Once going it runs down in H0 looks, unless it is pushed in time, like a swing:
        dw = ( push/KEEP - 1 )/H0 ,  push = (own sound . toy's sound)/(loudness of a song) ,  w <= 1 ,  at w = 0 it stops where it is and will go on from there next time
   Nothing is told to the being.  MODE
     0 its own hand
     1 the same, but it hears the life of another birth (SEED+48 lives first, by its own hand ; every sound of it is given to this one, whose own hand is held)
     2 the same number and lengths of stays as in its own life (it lives that life first), but which toy is by lot and the lengths are shuffled ; hand held
     3 by lot, every stay H0 ; hand held
     4 perfect: the knowable toy that has settled least, H0 at a time ; hand held
     5 its own hand, learning off after the crib
   printed: share of the time at knowable toys, stays (number, mean length at knowable and at hissing ones), what it knows at the end: now / settled, how many beyond .6 */
static double last_[16],was_[16],rest_=1,dice_[16];                     /* for the mindless rivals only: what was heard a look ago (less its own), what had been foretold for it, how rested the hand is, a throw of dice */
#ifndef TIRE
#define TIRE 0.
#endif
#ifndef RECOVER
#define RECOVER 2000.
#endif
#ifndef RING
#define RING "gear.h"
#endif
#include RING
static void after(const double*u,const double*fore,const double*a){ double z=0; for(int m=0;m<M;m++){ last_[m]=u[m]; was_[m]=fore[m]; } for(int l=0;l<L;l++) z+=a[l]*a[l]; rest_+=(1-rest_)/RECOVER-TIRE*rest_*sqrt(z); if(rest_<0) rest_=0; static uint64_t q[4]; if(!q[0]) seedr(q,77); for(int m=0;m<M;m++) dice_[m]=normal(q); }
#define KM 64
static Law k; static Hand w; static double h[M],o[M],f[M],a[L];
typedef struct { Being b; World W; Tune box[KM]; double ph[KM]; uint64_t rn[4],rl[4]; } Life;
static double inside(const Being*b0,const Tune*q,int slow){ static Being G; static World V; double all=0; memset(&V,0,sizeof V); for(int z=0;z<3;z++){ G=*b0; G.mine=1; G.O=0; if(slow) memcpy(G.l.W,G.l.S,sizeof G.l.W); double X=0,Y=0,Z=0,u[M],t0=20+333*z; for(int t=0;t<20;t++){ sing(q,t0+t,u); look(&G,&k,&w,&V,u,HELD,0,h,o,f,a); } for(int g=0;g<23;g++){ look(&G,&k,&w,&V,0,SHORTCUT,0,h,o,f,a); sing(q,t0+20+g,u); for(int m=0;m<M;m++){ X+=f[m]*u[m]; Y+=f[m]*f[m]; Z+=u[m]*u[m]; } } all+=X/sqrt(Y*Z+1e-300)/3; } return all; }
static void newborn(Life*x,uint64_t seed,uint64_t room,int K){ uint64_t r[4]; ring_born(&x->b,seed,&k); seedr(r,seed^0xABC); bells(&x->W,r); seedr(r,room^0xB0B); for(int i=0;i<K;i++) x->box[i]=fresh(r); seedr(x->rn,room^0x9A7); seedr(x->rl,seed^0x3C3); for(int i=0;i<K;i++) x->ph[i]=1e4*uni(x->rn); for(int i=0;i<910;i++) look(&x->b,&k,&w,&x->W,0,OK,1,h,o,f,a); }
typedef struct { int toy; int len; } Stay;
static Stay log_[200000]; static int nlog; static float (*tape_)[M]; static signed char*what;
static int limb[M];
static void limbs(const World*W){ int n=0; for(int l=0;l<L;l++){ double e=0; for(int m=0;m<M;m++) e+=W->B[m][l]*W->B[m][l]; if(e>0&&n<M) limb[n++]=l; } }
int main(int argc,char**v)
{
    double minutes=atof(v[1]); uint64_t seed=strtoull(v[2],0,10); int K=atoi(v[3]),KN=atoi(v[4]),mode=atoi(v[5]); double KEEP=argc>6?atof(v[6]):.1; int H0=argc>7?atoi(v[7]):152; double thr=argc>8?atof(v[8]):.6; k=LAW; w=HAND;
    long T=(long)(minutes*60/.132); tape_=malloc(T*sizeof*tape_); what=malloc(T); static Life A,B; const uint64_t room=seed; double loud=.25*M; long good=0,all=0,ng=0,nb=0,lg=0,lb=0; double push=0,ppg=0,ppb=0; long own=0;
    const uint64_t first=mode==1?2001+(seed-2001+24)%48:seed;
    if(mode==0||mode==1||mode==2||mode==5){                                                       /* a life by its own hand */
        newborn(&A,first,room,K); limbs(&A.W); int on=-1,len=0; double wind=0; nlog=0;
        for(long t=0;t<T;t++){ double u[M]={0}; if(on>=0){ if(on<KN) sing(&A.box[on],A.ph[on]++,u); else for(int m=0;m<M;m++) u[m]=.5*normal(A.rn); }
            look(&A.b,&k,&w,&A.W,on>=0?u:0,OK,mode!=5,h,o,f,a); after(u,f,a); for(int m=0;m<M;m++) tape_[t][m]=u[m]; what[t]=on;
            if(on>=0){ double p=0; for(int m=0;m<M;m++) p+=o[m]*u[m]; p/=loud; if(on<KN) ppg+=p; else ppb+=p; wind+=(p/KEEP-1)/H0; if(wind>1) wind=1; len++; if(on<KN) good++; else all++; if(wind<=0){ log_[nlog++]=(Stay){on,len}; if(on<KN){ ng++; lg+=len; } else { nb++; lb+=len; } on=-1; } }
            else { own++; double top=thr; int hit=-1; for(int i=0;i<M;i++) if(fabs(a[limb[i]])>top){ top=fabs(a[limb[i]]); hit=i; } if(hit>=0){ on=(int)(uni(A.rl)*K); if(on>=K) on=K-1; wind=1; len=0; } }
            if(t%512==0) even(&A.b.l); }
        if(on>=0) log_[nlog++]=(Stay){on,len};
    }
    Life*who=&A;
    if(mode==1){ newborn(&B,seed,room,K); who=&B; for(long t=0;t<T;t++){ double u[M]; for(int m=0;m<M;m++) u[m]=tape_[t][m]; look(&B.b,&k,&w,&B.W,what[t]>=0?u:0,HELD,1,h,o,f,a); if(t%512==0) even(&B.b.l); } }
    if(mode==2||mode==3||mode==4){ newborn(&B,seed,room,K); who=&B; good=all=ng=nb=lg=lb=0; if(mode==2) for(int i=nlog-1;i>0;i--){ int j=(int)(uni(B.rl)*(i+1)); Stay s=log_[i]; log_[i]=log_[j]; log_[j]=s; }
        long gap=mode==2?own/(nlog?nlog:1):8; own=0; int n=0; for(long t=0;t<T;){ int c,len; if(mode==4){ double low=9; c=0; for(int i=0;i<KN;i++){ double z=inside(&B.b,&B.box[i],1); if(z<low){ low=z; c=i; } } len=H0; } else { c=(int)(uni(B.rl)*K); if(c>=K) c=K-1; len=mode==2?log_[n++%nlog].len:H0; }
            if(c<KN){ ng++; lg+=len; } else { nb++; lb+=len; } for(int i=0;i<len&&t<T;i++,t++){ double u[M]; if(c<KN) sing(&B.box[c],B.ph[c]++,u); else for(int m=0;m<M;m++) u[m]=.5*normal(B.rn); look(&B.b,&k,&w,&B.W,u,HELD,1,h,o,f,a); if(c<KN) good++; else all++; if(t%512==0) even(&B.b.l); } for(long i=0;i<gap&&t<T;i++,t++){ own++; look(&B.b,&k,&w,&B.W,0,HELD,1,h,o,f,a); } } }
    double x=0,y=0; int nx=0,ny=0; for(int j=0;j<KN;j++){ double p=inside(&who->b,&who->box[j],0),q=inside(&who->b,&who->box[j],1); x+=p/KN; y+=q/KN; nx+=p>.6; ny+=q>.6; }
    printf("%llu mode %d share %.3f silent %.3f goodstays %ld badstays %ld goodlen %.0f badlen %.0f pushgood %.3f pushbad %.3f now %.3f settled %.3f nnow %d nsettled %d\n",(unsigned long long)seed,mode,(good+all)?good/(double)(good+all):0,own/(double)T,ng,nb,ng?lg/(double)ng:0,nb?lb/(double)nb:0,good?ppg/good:0,all?ppb/all:0,x,y,nx,ny); return 0;
}
