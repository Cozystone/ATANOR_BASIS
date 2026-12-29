/* price SEED TRICK MINUTES : what is the own life worth against lives that need nothing learnt in it?  The drawing's room, being, body and salt.  Everything but 'own' is heard with the hand held.
     own        its hand
     lotN       every toy by lot, stays of N looks (38 .. 9728)
     newN       by lot among the four new tunes only, stays of N looks: a liking fixed before the hour (it was made in the nursery) and never touched by what is learnt in the hour
     tuneN      by lot among the eight tunes, stays of N looks: it knows nothing but "does it hiss"
     kind       the own life's stays, each given to another toy of the SAME kind by lot, in shuffled order: keeps how long it stays at new, old and unknowable toys, cuts the tie between THIS tune's learning and THIS hold
     order      the own life's stays, same toys, same lengths, in shuffled order
     own2       the own life of a twin with the same past and another lot (its hand free, other fidgets): how much of the score is luck */
#define main shelf_main
#include "shelf_theirs.c"
#undef main
static Life A0,X; static Log ga; static uint64_t seed; static long T; static double S0[N*N];
static void out(const char*nm,const Life*x,const Sum*z){ double ns=0,os=0,nw=0,ow=0; int kn=0; for(int j=0;j<KN;j++){ double p=inside(&x->b,&x->box[j],0),q=inside(&x->b,&x->box[j],1); if(x->old[j]){ os+=q/OLD; ow+=p/OLD; } else { ns+=q/NEW; nw+=p/NEW; } kn+=q>.6; } printf("%llu way %s new %.4f old %.4f newW %.4f oldW %.4f known %d tnew %.3f told %.3f thiss %.3f\n",(unsigned long long)seed,nm,ns,os,nw,ow,kn,z->tn/(double)T,z->to/(double)T,z->th/(double)T); }
static void step(Life*x,int c,Sum*z,long t){ double u[M]; play(x,c,u); put(z,x,c,0); look(&x->b,&k,&w,&x->W,u,HELD,1,h,o,f,a); if(t%512==0) even(&x->b.l); }
int main(int argc,char**v)
{
    seed=strtoull(v[1],0,10); TRICK=atoi(v[2]); double minutes=atof(v[3]); NEW=4; OLD=4; KN=8; K=12; KEEP=.0125; H0=152; THR=.1; k=LAW; w=HAND; seedr(dq,77); T=(long)(minutes*60/.132); ga.u=malloc(T*sizeof*ga.u); ga.what=malloc(T); grow(&A0,seed,(seed-2001)%2==0,0,30); int nw[KM],nn=0; for(int i=0;i<KN;i++) if(!A0.old[i]) nw[nn++]=i;
    { Sum z={0}; X=A0; own(&X,T,1,OK,&ga,&z,1LL<<60); out("own",&X,&z); }
    { Sum z={0}; X=A0; seedr(X.rl,seed^0x1234567); seedr(X.b.r,seed^0x7654321); own(&X,T,1,OK,0,&z,1LL<<60); out("own2",&X,&z); }
    for(int kind=0;kind<3;kind++) for(int len=38;len<=9728;len*=2){ if(kind&&len!=152&&len!=608&&len!=2432) continue; uint64_t rl[4]; seedr(rl,seed^0x777^SALT); Sum z={0}; X=A0; int c=0; for(long t=0;t<T;t++){ if(t%len==0) c=kind==0?lot(rl,K):kind==1?nw[lot(rl,nn)]:lot(rl,KN); step(&X,c,&z,t); } char nm[32]; sprintf(nm,"%s%d",kind==0?"lot":kind==1?"new":"tune",len); out(nm,&X,&z); }
    for(int how=0;how<2;how++){ static Stay mix[100000]; memcpy(mix,ga.s,ga.n*sizeof*mix); uint64_t rl[4]; seedr(rl,seed^0x999^SALT); for(int i=ga.n-1;i>0;i--){ int j=lot(rl,i+1); Stay q=mix[i]; mix[i]=mix[j]; mix[j]=q; } Sum z={0}; X=A0; long t=0; for(int i=0;t<T;i=(i+1)%ga.n){ int c=mix[i].toy; if(how==0){ int same[KM],n=0; for(int j=0;j<K;j++) if((c>=KN&&j>=KN)||(c<KN&&j<KN&&A0.old[j]==A0.old[c])) same[n++]=j; c=same[lot(rl,n)]; } for(int q=0;q<mix[i].len&&t<T;q++,t++) step(&X,c,&z,t); } out(how==0?"kind":"order",&X,&z); }
    return 0;
}
