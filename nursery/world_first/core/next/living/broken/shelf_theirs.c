/* shelf SEED MINUTES NEW OLD HISS [KEEP H0 THR NURSERY SHARED DUST TRICK]
   One being, one body, one past ; then the same being (a copy) lives the same number of minutes in several ways, and is asked what it knows at the end.
   THE SHELF   NEW+OLD toys that always sing their own tune, HISS toys that never sing anything twice (white noise, as loud).  Two births share a shelf (2001 with 2002, ...).
   THE PAST    crib (two minutes with its own bells), then NURSERY minutes with its own OLD toys, by lot, hand held.  Which toys are the old ones differs between the two births of a pair: SHARED of them are the same, the rest not.
   THE TOY     at rest until a limb moves beyond THR ; then one toy off the shelf, by lot, goes.  It is a swing with dry friction: dw = ( push/KEEP - 1 )/H0 , push = (own sound . toy's sound)/(loudness of a song), w<=1 ; at w=0 it stops and will go on from there next time.
   Nobody tells the being anything.
   ways: own (its hand) ; replay (hears its own life again, hand held) ; other (hears the life its partner chose, hand held) ; shuffled (its own stays, order and toys by lot) ; lottery, turn (H0 each) ; perfect (the new toy that has settled least, looked up on a copy) ; same (one new toy) ; off (own hand, learning off) ; held (own hand held)
   DUST : noise laid over the tunes, as a share of a song's size.  TRICK=1 : the hissing toys sing instead, a brand-new tune at every 152 looks */
static double last_[16],was_[16],rest_=1,dice_[16],qwas_[16]; static double unsettled_(int m,double q){ double r=last_[m]-qwas_[m]; qwas_[m]=q; return r; }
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
#define KM 64
#ifndef LATE
#define LATE 0
#endif
#ifndef SALT
#define SALT 0ull                                                                                 /* another salt = other tunes, other hiss, other lots for the same births */
#endif
#ifdef FASTEST
static Tune fresh2(uint64_t*r){ Tune q=fresh(r); uint64_t z[4]; seedr(z,draw(r)); for(int j=0;j<3;j++) q.f[j]=TAU*exp(log(1./SLOWEST)+uni(z)*(log(1./FASTEST)-log(1./SLOWEST))); return q; }
#define fresh fresh2
#endif
#ifndef SMOOTH
#define SMOOTH .9
#endif
static Law k; static Hand w; static double h[M],o[M],f[M],a[L]; static double KEEP=.1,THR=.1,DUST=0; static int H0=152,K,KN,NEW,OLD,TRICK=0; static uint64_t dq[4];
static void after(const double*u,const double*fore,const double*a){ double z=0; for(int m=0;m<M;m++){ last_[m]=u[m]; was_[m]=fore[m]; } for(int l=0;l<L;l++) z+=a[l]*a[l]; rest_+=(1-rest_)/RECOVER-TIRE*rest_*sqrt(z); if(rest_<0) rest_=0; for(int m=0;m<M;m++) dice_[m]=normal(dq); }
typedef struct { Being b; World W; Tune box[KM]; double ph[KM]; int old[KM]; uint64_t rn[4],rl[4]; Tune now; int nowleft; double surf[M]; } Life;
static double inside(const Being*b0,const Tune*q,int slow){ static Being G; static World V; double all=0; memset(&V,0,sizeof V); double h[M],o[M],f[M],a[L]; for(int z=0;z<3;z++){ G=*b0; G.mine=1; G.O=0; if(slow) memcpy(G.l.W,G.l.S,sizeof G.l.W); double X=0,Y=0,Z=0,u[M],t0=20+333*z; for(int t=0;t<20;t++){ sing(q,t0+t,u); look(&G,&k,&w,&V,u,HELD,0,h,o,f,a); } for(int g=0;g<23;g++){ look(&G,&k,&w,&V,0,SHORTCUT,0,h,o,f,a); sing(q,t0+20+g,u); for(int m=0;m<M;m++){ X+=f[m]*u[m]; Y+=f[m]*f[m]; Z+=u[m]*u[m]; } } all+=X/sqrt(Y*Z+1e-300)/3; } return all; }
static void play(Life*x,int c,double*u){ if(c<KN){ sing(&x->box[c],x->ph[c]++,u); if(DUST>0) for(int m=0;m<M;m++) u[m]+=.5*DUST*normal(x->rn); } else if(TRICK==2||TRICK==3&&(c-KN)%4!=0&&(c-KN)%4!=3){ const double SM=TRICK==3?((c-KN)%4==1?.7:.9):SMOOTH; for(int m=0;m<M;m++){ x->surf[m]=SM*x->surf[m]+sqrt(1-SM*SM)*.5*normal(x->rn); u[m]=x->surf[m]; } } else if(TRICK==1||TRICK==3&&(c-KN)%4==3){ if(x->nowleft--<=0){ x->now=fresh(x->rn); x->nowleft=151; } sing(&x->now,x->ph[c]++,u); } else for(int m=0;m<M;m++) u[m]=.5*normal(x->rn); }
static int lot(uint64_t*r,int n){ int c=(int)(uni(r)*n); return c<n?c:n-1; }
static int nolearn_=0;
static void grow(Life*x,uint64_t seed,int first,int shared,double nursery)
{
    const uint64_t shelf=2001+((seed-2001)/2)*2; uint64_t r[4]; ring_born(&x->b,seed,&k); seedr(r,seed^0xABC); bells(&x->W,r); x->W.late=LATE; seedr(r,shelf^0xB0B^SALT); for(int i=0;i<KN;i++) x->box[i]=fresh(r); seedr(x->rn,seed^0x9A7^SALT); seedr(x->rl,seed^0x3C3^SALT); for(int i=0;i<K;i++) x->ph[i]=1e4*uni(x->rn); x->nowleft=0;
    /* the shelf is mixed anyhow: toys 0..KN-1 are drawn alike, so 'old' may be a run of numbers: the first birth has 0..OLD-1, the second has SHARED of them and the next ones */
    for(int i=0;i<KN;i++) x->old[i]=0; for(int i=0;i<OLD;i++) x->old[(first?i:OLD-shared+i)%KN]=1;
    for(int i=0;i<910;i++) look(&x->b,&k,&w,&x->W,0,OK,1,h,o,f,a);
    int list[KM],n=0; for(int i=0;i<KN;i++) if(x->old[i]) list[n++]=i; long T=(long)(nursery*60/.132); int c=0; for(long t=0;t<T&&n;t++){ double u[M]; if(t%152==0) c=list[lot(x->rl,n)]; play(x,c,u); look(&x->b,&k,&w,&x->W,u,HELD,!nolearn_,h,o,f,a); if(t%512==0) even(&x->b.l); }
    for(int i=0;i<30;i++) look(&x->b,&k,&w,&x->W,0,HELD,!nolearn_,h,o,f,a);
}
typedef struct { int toy,len; } Stay; typedef struct { Stay s[100000]; int n; float (*u)[M]; signed char*what; long T; } Log;
typedef struct { long tn,to,th,quiet; int sn,so,sh; long ln,lo,lh; double pn,po,ph; } Sum;
static int limb[M]; static void limbs(const World*W){ int n=0; for(int l=0;l<L;l++){ double e=0; for(int m=0;m<M;m++) e+=W->B[m][l]*W->B[m][l]; if(e>0&&n<M) limb[n++]=l; } }
static void put(Sum*z,const Life*x,int c,double p){ if(c>=KN){ z->th++; z->ph+=p; } else if(x->old[c]){ z->to++; z->po+=p; } else { z->tn++; z->pn+=p; } }
static void stop(Sum*z,const Life*x,int c,int len){ if(c>=KN){ z->sh++; z->lh+=len; } else if(x->old[c]){ z->so++; z->lo+=len; } else { z->sn++; z->ln+=len; } }
/* a life by its own hand */
static void own(Life*x,long T,int learn,int cut,Log*g,Sum*z,long long offat)
{
    limbs(&x->W); int on=-1,len=0; double wind=0; if(g){ g->n=0; g->T=T; } rest_=1; memset(last_,0,sizeof last_); memset(was_,0,sizeof was_);
    for(long t=0;t<T;t++){ double u[M]={0}; if(on>=0) play(x,on,u); look(&x->b,&k,&w,&x->W,on>=0?u:0,cut,learn&&t<offat,h,o,f,a); after(u,f,a); if(g){ for(int m=0;m<M;m++) g->u[t][m]=u[m]; g->what[t]=on; }
        if(on>=0){ double p=0; for(int m=0;m<M;m++) p+=o[m]*u[m]; p/=.25*M; put(z,x,on,p); wind+=(p/KEEP-1)/H0; if(wind>1) wind=1; len++; if(wind<=0){ stop(z,x,on,len); if(g) g->s[g->n++]=(Stay){on,len}; on=-1; } }
        else { z->quiet++; double top=THR; int hit=-1; for(int i=0;i<M;i++) if(fabs(a[limb[i]])>top){ top=fabs(a[limb[i]]); hit=i; } if(hit>=0){ on=lot(x->rl,K); wind=1; len=0; } }
        if(t%512==0) even(&x->b.l); }
    if(on>=0){ stop(z,x,on,len); if(g) g->s[g->n++]=(Stay){on,len}; }
}
static double W00[N*N];
static void report(uint64_t seed,const char*way,const Life*x,const Sum*z,long T,const double*S0)
{
    double nw=0,ns=0,ow=0,os=0; int kn=0,ko=0; double dS=0,dW=0,d0=0; for(int j=0;j<KN;j++){ double p=inside(&x->b,&x->box[j],0),q=inside(&x->b,&x->box[j],1); if(x->old[j]){ ow+=p/OLD; os+=q/OLD; ko+=q>.6; } else { nw+=p/NEW; ns+=q/NEW; kn+=q>.6; } }
    for(int i=0;i<N*N;i++){ dS+=pow(x->b.l.S[0][i]-S0[i],2); dW+=pow(x->b.l.W[0][i]-W00[i],2); d0+=S0[i]*S0[i]; }
    printf("%llu way %s tnew %.3f told %.3f thiss %.3f quiet %.3f lnew %.0f lold %.0f lhiss %.0f pnew %.3f pold %.3f phiss %.3f nownew %.3f setnew %.3f nownold %.3f setold %.3f knew %d kold %d dS %.9f dW %.9f\n",(unsigned long long)seed,way,z->tn/(double)T,z->to/(double)T,z->th/(double)T,z->quiet/(double)T,z->sn?z->ln/(double)z->sn:0,z->so?z->lo/(double)z->so:0,z->sh?z->lh/(double)z->sh:0,z->tn?z->pn/z->tn:0,z->to?z->po/z->to:0,z->th?z->ph/z->th:0,nw,ns,ow,os,kn,ko,sqrt(dS/d0),sqrt(dW/d0));
}
static void hear(Life*x,const Log*g,Sum*z){ for(long t=0;t<g->T;t++){ double u[M]; for(int m=0;m<M;m++) u[m]=g->u[t][m]; if(g->what[t]>=0) put(z,x,g->what[t],0); else z->quiet++; look(&x->b,&k,&w,&x->W,g->what[t]>=0?u:0,HELD,1,h,o,f,a); if(t%512==0) even(&x->b.l); } for(int i=0;i<g->n;i++) stop(z,x,g->s[i].toy,g->s[i].len); }
int main(int argc,char**v)
{
    uint64_t seed=strtoull(v[1],0,10); double minutes=atof(v[2]); NEW=atoi(v[3]); OLD=atoi(v[4]); int HISS=atoi(v[5]); KN=NEW+OLD; K=KN+HISS; if(argc>6) KEEP=atof(v[6]); if(argc>7) H0=atoi(v[7]); if(argc>8) THR=atof(v[8]); double nursery=argc>9?atof(v[9]):30; int shared=argc>10?atoi(v[10]):0; if(argc>11) DUST=atof(v[11]); if(argc>12) TRICK=atoi(v[12]); const char*only=argc>13?v[13]:0; k=LAW; w=HAND; seedr(dq,77);
    const long T=(long)(minutes*60/.132); static Life A0,B0,X; static Log ga,gb; ga.u=malloc(T*sizeof*ga.u); gb.u=malloc(T*sizeof*gb.u); ga.what=malloc(T); gb.what=malloc(T);
    const int first=(seed-2001)%2==0; const uint64_t mate=first?seed+1:seed-1; grow(&A0,seed,first,shared,nursery); static double S0[N*N]; memcpy(S0,A0.b.l.S,sizeof S0); memcpy(W00,A0.b.l.W,sizeof W00);
#define WAY(x) (!only||strstr(only,x))
    { Sum z={0}; if(WAY("start")) report(seed,"start",&A0,&z,1,S0); }
    { Sum z={0}; X=A0; own(&X,T,1,OK,&ga,&z,1LL<<60); report(seed,"own",&X,&z,T,S0); }
    if(WAY("swapped")){ Sum z={0}; static Life C0; grow(&C0,seed,!first,shared,nursery); memcpy(C0.old,A0.old,sizeof C0.old); own(&C0,T,1,OK,0,&z,1LL<<60); report(seed,"swapped",&C0,&z,T,S0); }
    if(WAY("replay")){ Sum z={0}; X=A0; hear(&X,&ga,&z); report(seed,"replay",&X,&z,T,S0); }
    if(WAY("other")){ Sum z={0}; grow(&B0,mate,!first,shared,nursery); own(&B0,T,1,OK,&gb,&z,1LL<<60); Sum y={0}; X=A0; hear(&X,&gb,&y); report(seed,"other",&X,&y,T,S0); }
    if(WAY("off")){ Sum z={0}; X=A0; own(&X,T,0,OK,0,&z,1LL<<60); report(seed,"off",&X,&z,T,S0); }
    if(WAY("never")){ Sum z={0}; static Life C0; nolearn_=1; grow(&C0,seed,first,shared,nursery); nolearn_=0; own(&C0,T,0,OK,0,&z,1LL<<60); report(seed,"never",&C0,&z,T,S0); }
    if(WAY("held")){ Sum z={0}; X=A0; own(&X,T,1,HELD,0,&z,1LL<<60); report(seed,"held",&X,&z,T,S0); }
    const char*ways[]={"shuffled","lottery","turn","perfect","same"}; for(int y=0;y<5;y++) if(WAY(ways[y])){ Sum z={0}; X=A0; uint64_t rl[4]; seedr(rl,seed^0x777^SALT); int n=0,c=0,first_new=0; while(X.old[first_new]) first_new++; Stay s[2]; static Stay mix[100000]; if(y==0){ memcpy(mix,ga.s,ga.n*sizeof*mix); for(int i=ga.n-1;i>0;i--){ int j=lot(rl,i+1); Stay q=mix[i]; mix[i]=mix[j]; mix[j]=q; } }
        for(long t=0;t<T;){ int len=H0; if(y==0){ c=lot(rl,K); len=ga.n?mix[n%ga.n].len:H0; } else if(y==1) c=lot(rl,K); else if(y==2) c=n%K; else if(y==4) c=first_new; else { double low=9; for(int j=0;j<KN;j++) if(!X.old[j]){ double q=inside(&X.b,&X.box[j],1); if(q<low){ low=q; c=j; } } } n++; int i=0; for(;i<len&&t<T;i++,t++){ double u[M]; play(&X,c,u); put(&z,&X,c,0); look(&X.b,&k,&w,&X.W,u,HELD,1,h,o,f,a); if(t%512==0) even(&X.b.l); } stop(&z,&X,c,i); }
        report(seed,ways[y],&X,&z,T,S0); }
    return 0;
}
