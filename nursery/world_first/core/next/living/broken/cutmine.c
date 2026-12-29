/* cutmine SEED TRICK BEFOREmin AFTERmin [name=value] : the two deciding cuts, built again.  The being lives BEFORE minutes on the shelf with its own hand, then the same being (same dice, same toys) goes on four ways for AFTER minutes:
     on    nothing changed ;  off   learning switched off (no wire, no tooth changes) ;  held  hand cut from the world ;  heldlot  hand cut, but toys go on by lottery (exposure without a hand: do the wires go on changing?)
     dice  as `on`, but with other lots for the toys (how different are two lives that differ by nothing but luck?)
   hiss= tick= as in sick.c : sound in the room that no hand made.
   printed: share of the time at new, old, unknowable toys, quiet ; stays ; longest hold ; is the last hold unbroken to the end, and since when ; change of W and S between the cut and the end, and in the last third ; share of the looks in which the toy that plays is the same as in `on` */
#define main shelf_main
#include "shelf_theirs.c"
#undef main
static uint64_t rt[4]; static double tick=0,hiss=0;
static Life A0,X; static short same[4000000];
int main(int argc,char**v)
{
    uint64_t seed=strtoull(v[1],0,10); TRICK=atoi(v[2]); double before=atof(v[3]),after=atof(v[4]); for(int i=5;i<argc;i++){ char*e=strchr(v[i],'='); if(!e) continue; double z=atof(e+1); *e=0; if(!strcmp(v[i],"hiss")) hiss=z; else if(!strcmp(v[i],"tick")) tick=z; }
    NEW=4; OLD=4; KN=8; K=12; KEEP=.0125; H0=152; THR=.1; k=LAW; w=HAND; seedr(dq,77); grow(&A0,seed,(seed-2001)%2==0,0,30); limbs(&A0.W); A0.W.hiss=hiss; seedr(rt,seed^0x71C);
    const long T0=(long)(before*60/.132),T=(long)(after*60/.132); int on=-1; double wind=0; long len=0;
#define STEP(B,cut,learn,own) { double u[M]={0},s[M]={0}; if(on>=0) play(&B,on,u); for(int m=0;m<M;m++) s[m]=u[m]; if(tick>0&&t%4==0) for(int m=0;m<M;m++) s[m]+=.5*tick*normal(rt); look(&B.b,&k,&w,&B.W,on>=0||tick>0?s:0,cut,learn,h,o,f,a); \
        if(on>=0){ if(own){ double p=0; for(int m=0;m<M;m++) p+=o[m]*u[m]; p/=.25*M; wind+=(p/KEEP-1)/H0; if(wind>1) wind=1; len++; if(wind<=0) on=-1; } } \
        else if(own){ double top=THR; int hit=-1; for(int i=0;i<M;i++) if(fabs(a[limb[i]])>top){ top=fabs(a[limb[i]]); hit=i; } if(hit>=0){ on=lot(B.rl,K); wind=1; len=0; stays++; } } if(learn&&t%512==0) even(&B.b.l); }
    long stays=0; for(long t=0;t<T0;t++) STEP(A0,OK,1,1)
    const int on0=on; const double wind0=wind; const long len0=len; uint64_t rt0[4]; memcpy(rt0,rt,sizeof rt); const char*nm[]={"on","off","held","heldlot","dice"};
    for(int y=0;y<5;y++){ X=A0; on=on0; wind=wind0; len=len0; memcpy(rt,rt0,sizeof rt); stays=0; if(y==4) seedr(X.rl,seed^0xD1CE); uint64_t rl[4]; seedr(rl,seed^0x777^SALT); long tt[4]={0},longest=0,eq=0,first=-1,lastch=0; static Loop mid; const long T2=T*2/3;
        for(long t=0;t<T;t++){ static double W0[N*N]; if(y==2) memcpy(W0,X.b.l.W[0],sizeof W0); if(y==3&&t%H0==0) on=lot(rl,K); if(t==T2) mid=X.b.l; const int was=on; STEP(X,y==2||y==3?HELD:OK,y!=1,y!=3) tt[was<0?3:was>=KN?2:X.old[was]?1:0]++; if(len>longest) longest=len; if(y==0) same[t]=was; else if(same[t]==was) eq++; else if(first<0) first=t; if(y==2&&memcmp(W0,X.b.l.W[0],sizeof W0)) lastch=t+1; }
        double dW=0,dS=0,W2=0,S2=0,eW=0; for(int i=0;i<N*N;i++){ dW+=pow(X.b.l.W[0][i]-A0.b.l.W[0][i],2); dS+=pow(X.b.l.S[0][i]-A0.b.l.S[0][i],2); eW+=pow(X.b.l.W[0][i]-mid.W[0][i],2); W2+=pow(A0.b.l.W[0][i],2); S2+=pow(A0.b.l.S[0][i],2); }
        printf("%llu way %s tnew %.4f told %.4f thiss %.4f quiet %.4f stays %ld longest %.4f lasthold %.4f same %.4f first %.4f dW %.6f dS %.6f late_dW %.6f lastch %ld\n",(unsigned long long)seed,nm[y],tt[0]/(double)T,tt[1]/(double)T,tt[2]/(double)T,tt[3]/(double)T,stays,longest/(double)T,on>=0?len/(double)T:0,eq/(double)T,first<0?1:first/(double)T,sqrt(dW/W2),sqrt(dS/S2),sqrt(eW/W2),lastch); }
    return 0;
}
