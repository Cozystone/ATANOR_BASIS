/* own SEED MINUTES NEWBELLS [name=value] : a silent room without toys: nothing can sound but the being's own strokes.  Does the inside learn them as if somebody else had sung?
   The old ring: the inside learns only after the hand has been still for 8 looks, so no own sound can reach the slow wires, whatever the teeth are.  The drawing strikes while it learns and takes its own stroke off by the teeth.
   counted: looks in which the slow wires changed because of learning ; change of the slow and quick wires ; what is still known of the nursery's tunes ; longest unbroken stretch in "somebody else's turn" (minutes)
   heavy= uneven= late= : a body the teeth do not fit, from the start of the time counted ; LATE and the nursery as in the drawing */
#define main shelf_main
#include "shelf_theirs.c"
#undef main
int main(int argc,char**v)
{
    uint64_t seed=strtoull(v[1],0,10); double minutes=atof(v[2]); int nb=atoi(v[3]); TRICK=0; NEW=4; OLD=4; KN=8; K=12; KEEP=.0125; H0=152; THR=.1; k=LAW; w=HAND; seedr(dq,77); static Life X,A0; grow(&X,seed,(seed-2001)%2==0,0,30);
    for(int i=4;i<argc;i++){ char*e=strchr(v[i],'='); if(!e) continue; double z=atof(e+1); *e=0; if(!strcmp(v[i],"heavy")) X.W.heavy=z; else if(!strcmp(v[i],"uneven")) X.W.uneven=z; else if(!strcmp(v[i],"late")) X.W.late=(int)z; }
    if(nb){ World W; uint64_t r[4]; seedr(r,seed^0xBE77); bells(&W,r); W.late=X.W.late; W.heavy=X.W.heavy; W.uneven=X.W.uneven; X.W=W; } A0=X; static double S0[N*N];
    const long T=(long)(minutes*60/.132); long learnt=0,run=0,top=0,other=0; double loudest=0;
    for(long t=0;t<T;t++){ memcpy(S0,X.b.l.S[0],sizeof S0); const long n0=X.b.l.n; const int mine=X.b.mine; look(&X.b,&k,&w,&X.W,0,OK,1,h,o,f,a); if(!mine&&memcmp(S0,X.b.l.S[0],sizeof S0)) learnt++; if(!mine){ other++; if(++run>top) top=run; } else run=0; if(t%512==0) even(&X.b.l); (void)n0; }
    double dS=0,dW=0,s2=0,w2=0; for(int i=0;i<N*N;i++){ dS+=pow(X.b.l.S[0][i]-A0.b.l.S[0][i],2); dW+=pow(X.b.l.W[0][i]-A0.b.l.W[0][i],2); s2+=pow(A0.b.l.S[0][i],2); w2+=pow(A0.b.l.W[0][i],2); }
    double os0=0,os=0,ow0=0,ow=0; for(int j=0;j<KN;j++) if(X.old[j]){ os0+=inside(&A0.b,&A0.box[j],1)/OLD; os+=inside(&X.b,&X.box[j],1)/OLD; ow0+=inside(&A0.b,&A0.box[j],0)/OLD; ow+=inside(&X.b,&X.box[j],0)/OLD; }
    printf("%llu way %d learnt %ld share %.5f other %.4f run %.3f dS %.6f dW %.6f old0 %.4f old %.4f oldW0 %.4f oldW %.4f\n",(unsigned long long)seed,nb,learnt,learnt/(double)T,other/(double)T,top*.132/60,sqrt(dS/s2),sqrt(dW/w2),os0,os,ow0,ow); (void)loudest;
    return 0;
}
