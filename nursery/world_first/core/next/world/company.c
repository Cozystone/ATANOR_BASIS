/* company HOURS BEING WORLD HOW HAND S G DULL R [LEARN] [CUT] [AT] : the unchanged ring among S walkers ; the walk (walk.c) with one law and no number in it.
   All walkers go their ways day and night.  By light (DAY looks) the being hears the one it is with and nobody else ; in the dark (NIGHT looks) nobody is heard.
   THE LAW OF THE ROOM (CHOICE 1) : at dawn it is with the one with whom its hand went along most in the dark,   i = argmax sum_night (hand . place_i),  if that is more than nothing.
        A still hand : every sum is 0 : it is with nobody and hears nothing.
   (CHOICE 0) : still with the same one if sum(hand . place) > KEEP sum(place . place), else with anybody by lot, if the hand moved.   (walk.c)
   (CHOICE 2) : still with the same one if in the dark its hand was nearer to him than a hand lying still : sum |hand - place|^2 < sum |place|^2, else with anybody by lot, if the hand moved.
   G walkers have R gaits of their own (1,2,3,4,6,8 tones over again) and go through them day after day ; DULL walkers have one gait for ever ; the others never go the same way twice, and change at dusk.
   HOW   0 the law of the room ; 1 somebody by lot ; 2 in turn ; 3 perfect knowledge: those with R gaits, in turn ; 4 always the same one, by lot, for life ; 8 perfect knowledge: always with the first with R gaits
         5 copied: the sounds another being heard among these walkers ; 6 copied by number from another being among other walkers
   HAND  0 its own ; 1 a hand striking anything ; 2 an echo: plays again the last NIGHT looks it heard ; 3 the hand of a twin that hears the same and never learns ; 4 a mindless fitter: a straight-line fit to this day's sound, run on
   AT    (hours) from there on LEARN / CUT hold ; before that the life is whole.  AT < 0 : at -AT hours all walkers it could know go away and new ones of the same kind come */
#ifndef RING
#define RING "ringc_rival.h"
#endif
#include "lamp.h"
#ifndef CHOICE
#define CHOICE 1
#endif
#ifndef KEEP
#define KEEP .35
#endif
#define SM 64
#define RM 24
#ifndef ROAD
#define ROAD 0                                    /* 1 : a walker gets as far on his road as the hand went along with him: road += work together / his own work of a night ; every whole number is the next gait
                                                     2 : a song has an end : a walker goes on to his next gait whenever he has been heard for a day ; after the last one he cannot be had for HOME days */
#endif
#ifndef HOME
#define HOME 0                                    /* more than 0 (with ROAD) : at the end of his road he is home and stays there so many days ; a dull walker's road is one gait long */
#endif
#ifndef ONLY
#define ONLY 0                                    /* 1 : only the one it was with that day gets on by its hand ; 0 : everybody the hand happens to go along with */
#endif
#ifndef PAST
#define PAST 0                                    /* more than 0 : before this life it heard one half of the gaits of the rich walkers, by lot, each so many times ; every being another half */
#endif
typedef struct { Way q[RM]; int kind,off,home,hi; Way now; double C,Q,E,road; } Walker;                          /* kind 2 = R gaits, 1 = dull, 0 = never the same */
static Law k; static Hand w; static World W0; static Walker wk[SM]; static uint64_t rn[4]; static double h[M],o[M],f[M],a[L];
static const int JJ[6]={1,2,3,4,6,8};
#ifdef BODIES                                    /* bodies differ : a birth hears with ears 0,1 or with ears 2,3 ; every walker sounds in one of the two pairs */
static void body(uint64_t being){ uint64_t r[4]; seedr(r,being^0xEA2); int hi=uni(r)<.5; for(int m=0;m<M;m++) EARS[m]=(m>=M/2)==hi; }
static void band(Way*q,int hi){ double p=0,z=0; for(int j=0;j<q->J;j++) for(int m=0;m<M;m++){ p+=q->c[j][m]*q->c[j][m]+q->s[j][m]*q->s[j][m]; if((m>=M/2)!=hi) q->c[j][m]=q->s[j][m]=0; z+=q->c[j][m]*q->c[j][m]+q->s[j][m]*q->s[j][m]; } z=sqrt(p/z); for(int j=0;j<q->J;j++) for(int m=0;m<M;m++){ q->c[j][m]*=z; q->s[j][m]*=z; } }
#define HEARS(i) (EARS[wk[i].hi*(M/2)]>0)
#else
static void body(uint64_t being){}
#define band(q,hi)
#define HEARS(i) 1
#endif
static void walkers(uint64_t ws,int S,int G,int U,int R)
{
    uint64_t r[4]; seedr(r,ws^0xABC); bells(&W0,r); if(getenv("HISS")) W0.hiss=atof(getenv("HISS")); seedr(rn,ws^0x9A7); int kind[SM]; for(int i=0;i<S;i++) kind[i]=i<G?2:i<G+U?1:0; for(int i=S-1;i>0;i--){ int j=(int)(uni(r)*(i+1)); int t=kind[i]; kind[i]=kind[j]; kind[j]=t; }
    int nth[3]={0,0,0}; for(int i=0;i<S;i++){ wk[i].hi=nth[kind[i]]++&1; wk[i].kind=kind[i]; wk[i].road=0; wk[i].home=0; wk[i].off=(int)(uni(r)*R); for(int j=0;j<R;j++) wk[i].q[j]=way(r,JJ[j%6]); if(kind[i]==1){ int j=(int)(uni(r)*6); wk[i].q[0]=way(r,JJ[j]); } for(int j=0;j<R;j++) band(&wk[i].q[j],wk[i].hi); }
}
static void newcomers(uint64_t ws,int S,int R){ uint64_t r[4]; seedr(r,ws^0x77E); for(int i=0;i<S;i++) if(wk[i].kind){ for(int j=0;j<R;j++) wk[i].q[j]=way(r,JJ[j%6]); if(wk[i].kind==1) wk[i].q[0]=way(r,JJ[(int)(uni(r)*6)]); } }
/* the mindless fitter: s(t) = sum of A_l s(t-l), l = 1..p, least squares on n looks of sound ; then run on */
static void fit(const double*s,int n,int p,double*A){ int d=M*p; static double G[M*16][M*16+M]; double tr=0; for(int i=0;i<d;i++) for(int j=0;j<d+M;j++) G[i][j]=0; for(int t=p;t<n;t++) for(int i=0;i<d;i++){ double u=s[(t-1-i/M)*M+i%M]; for(int j=0;j<d;j++) G[i][j]+=u*s[(t-1-j/M)*M+j%M]; for(int m=0;m<M;m++) G[i][d+m]+=u*s[t*M+m]; } for(int i=0;i<d;i++) tr+=G[i][i]; for(int i=0;i<d;i++) G[i][i]+=1e-9*tr+1e-12;
    for(int i=0;i<d;i++){ int q=i; for(int j=i+1;j<d;j++) if(fabs(G[j][i])>fabs(G[q][i])) q=j; if(q!=i) for(int j=0;j<d+M;j++){ double t=G[i][j]; G[i][j]=G[q][j]; G[q][j]=t; } double v=1/G[i][i]; for(int j=i;j<d+M;j++) G[i][j]*=v; for(int e=0;e<d;e++) if(e!=i&&G[e][i]!=0){ double z=G[e][i]; for(int j=i;j<d+M;j++) G[e][j]-=z*G[i][j]; } } for(int m=0;m<M;m++) for(int j=0;j<d;j++) A[m*d+j]=G[j][d+m]; }
static void run_on(const double*A,int p,double*past,double*s){ int d=M*p; double z=0; for(int m=0;m<M;m++){ s[m]=0; for(int j=0;j<d;j++) s[m]+=A[m*d+j]*past[j]; z+=s[m]*s[m]; } if(z>4) for(int m=0;m<M;m++) s[m]*=2/sqrt(z); memmove(past+M,past,(d-M)*sizeof(double)); memcpy(past,s,M*sizeof(double)); }
typedef struct { int*up; Way*x; } Rec; static double Wm[N][N];
typedef struct { long days,by[3],late[3],lates,silent,kept[3],aft[3],afts,aftkept,arrive[3]; int whom,change; double moved; } Count;
static double eras[64]; static int nera; static int asked(const Being*b,int S,int R);
static Being z; static double A4[M*M*8],past[M*8],tape[M*512];
static Count live(Being*b,long T,int how,int hand,int S,int G,int R,int learn,int cut,double at,uint64_t ws,Rec*rec,const Rec*play,uint64_t lot,FILE*log)
{
    Count c; memset(&c,0,sizeof c); c.whom=-1; uint64_t rl[4]; seedr(rl,lot); int up=-1,turn=0,mine=(int)(uni(rl)*S); int good[SM],g=0; for(int i=0;i<S;i++) if(wk[i].kind==2&&HEARS(i)) good[g++]=i; G=g; const int P=DAY+NIGHT; long D=T/P,from=(long)(fabs(at)*3600/.132/P); if(hand==3) z=*b;
    for(int i=0;i<S;i++) wk[i].now=wk[i].kind==2?wk[i].q[wk[i].off]:wk[i].kind?wk[i].q[0]:way(rn,JJ[(int)(uni(rn)*6)]);
    for(long d=0;d<D;d++){
        const int whole=at!=0&&d<from,ln=whole?1:learn,cu=whole?0:cut; if(at<0&&d==from) newcomers(ws,S,R); if(getenv("ERA")){ static long era=0; if(!era) era=(long)(atof(getenv("ERA"))*3600/.132/P); if(d&&d%era==0&&nera<64&&!rec){ eras[nera++]=asked(b,S,R); } if(d&&d%era==0) newcomers(ws*1000+d/era,S,R); }
        /* dusk: those who never go the same way twice change ; the hand and the dark */
        for(int i=0;i<S;i++){ if(!wk[i].kind){ wk[i].now=way(rn,JJ[(int)(uni(rn)*6)]); band(&wk[i].now,wk[i].hi); } wk[i].C=wk[i].Q=wk[i].E=0; } double H=0; int heardone=up>=0;
        WISHON=hand==0?0:hand==1?1:2; if(hand==4&&heardone){ fit(tape,DAY,8,A4); for(int l=0;l<8;l++) for(int m=0;m<M;m++) past[l*M+m]=tape[(DAY-1-l)*M+m]; }
        for(int j=0;j<NIGHT;j++){ long t=d*P+j; if(hand==2) for(int m=0;m<M;m++) WISH[m]=heardone?tape[(DAY-NIGHT+j)*M+m]:.3*normal(rn); else if(hand==3){ double q1[M],q2[M],q3[M]; look(&z,&k,&w,&W0,0,SHORTCUT,0,q1,q2,WISH,q3); } else if(hand==4){ if(heardone) run_on(A4,8,past,WISH); else for(int m=0;m<M;m++) WISH[m]=.3*normal(rn); }
            look(b,&k,&w,&W0,0,cu,ln,h,o,f,a); if(t%512==0) even(&b->l); for(int m=0;m<M;m++) H+=o[m]*o[m];
            for(int i=0;i<S;i++){ double s[M]; go(&wk[i].now,t,s); for(int m=0;m<M;m++){ wk[i].C+=o[m]*s[m]; wk[i].Q+=s[m]*s[m]; wk[i].E+=(o[m]-s[m])*(o[m]-s[m]); } } }
        /* dawn */
        if(ROAD) for(int i=0;i<S;i++) if(wk[i].home>0){ if(--wk[i].home==0) wk[i].road=0; wk[i].C=0; } else if(wk[i].kind&&(ROAD==2?i==up:wk[i].C>0&&(!ONLY||i==up))){ wk[i].road+=ROAD==2?1:wk[i].C<wk[i].Q?wk[i].C/wk[i].Q:1; if(HOME>0&&wk[i].road>=(wk[i].kind==2?R:1)){ wk[i].home=HOME; wk[i].C=0; if(i==up) c.arrive[wk[i].kind]++; } }
        int was=up,moved=H>.01*NIGHT;
#if CHOICE==1
        { up=-1; double top=0; for(int i=0;i<S;i++) if(wk[i].C>top){ top=wk[i].C; up=i; } (void)moved; }
#elif CHOICE==2
        if(!(up>=0&&wk[up].E<wk[up].Q)) up=moved?(int)(uni(rl)*S):-1;
#else
        if(!(up>=0&&wk[up].C>KEEP*wk[up].Q)) up=moved?(int)(uni(rl)*S):-1;
#endif
        if(up>=S) up=S-1; if(was>=0&&up==was) c.kept[wk[was].kind]++;
        if(how==1) up=(int)(uni(rl)*S); else if(how==2) up=(turn++)%S; else if(how==3) up=good[d%G]; else if(how==4) up=mine; else if(how==8) up=good[0]; else if(how==5||how==6) up=play->up[d]; if(up>=S) up=S-1;
        for(int i=0;i<S;i++) if(wk[i].kind) wk[i].now=wk[i].kind==2?wk[i].q[((ROAD?(long)wk[i].road:d)+wk[i].off)%R]:wk[i].q[0]; Way now; memset(&now,0,sizeof now); if(up>=0) now=wk[up].now; if(how==5&&up>=0) now=play->x[d]; if(rec){ rec->up[d]=up; rec->x[d]=now; }
        if(log) fprintf(log,"%ld %d %d %.2f\n",d,up,up<0?-1:wk[up].kind,was>=0?wk[was].C/wk[was].Q:0); c.days++; if(up>=0) c.by[wk[up].kind]++; else c.silent++; if(d>=D*3/4){ c.lates++; if(up>=0) c.late[wk[up].kind]++; } if(at!=0&&d>=from+1){ c.afts++; if(up>=0) c.aft[wk[up].kind]++; c.aftkept+=was>=0&&up==was; if(d==from+1) memcpy(Wm,b->l.W,sizeof Wm); } c.whom=up; c.change+=up!=was;
        for(int j=NIGHT;j<P;j++){ long t=d*P+j; double u[M]={0}; if(up>=0) go(&now,t,u); look(b,&k,&w,&W0,up>=0?u:0,cu,ln,h,o,f,a); if(t%512==0) even(&b->l); for(int m=0;m<M;m++) tape[(j-NIGHT)*M+m]=h[m]; if(hand==3){ double q1[M],q2[M],q3[M]; look(&z,&k,&w,&W0,up>=0?u:0,HELD,0,q1,q2,0,q3); } }
    }
    if(at!=0){ for(int i=0;i<N*N;i++) c.moved+=pow(b->l.W[0][i]-Wm[0][i],2); c.moved=sqrt(c.moved); } WISHON=0; return c;
}
/* the questions, on a copy, nothing learnt.  known : a cue of CU looks, then 23 looks in fancy.   walks : 40 looks of the way, then the dark : does its own hand go along (more than half of the work) */
static double ask(const Being*b0,const Way*q,int cue){ static Being G; G=*b0; double X=0,Y=0,Z=0,u[M]; for(int t=0;t<cue;t++){ go(q,40-cue+t,u); look(&G,&k,&w,&W0,u,HELD,0,h,o,f,a); } for(int g=0;g<23;g++){ look(&G,&k,&w,&W0,0,SHORTCUT,0,h,o,f,a); go(q,40+g,u); for(int m=0;m<M;m++){ X+=f[m]*u[m]; Y+=f[m]*f[m]; Z+=u[m]*u[m]; } } return X/sqrt(Y*Z+1e-300); }
static int asked(const Being*b,int S,int R){ int n=0,wish=WISHON; WISHON=0; for(int i=0;i<S;i++) if(wk[i].kind==2) for(int j=0;j<R;j++) n+=ask(b,&wk[i].q[j],20)>.6; WISHON=wish; return n; }
static double walks(const Being*b0,const Way*q){ static Being G; G=*b0; double C=0,Q=0,u[M]; for(int t=0;t<40;t++){ go(q,t,u); look(&G,&k,&w,&W0,u,0,0,h,o,f,a); } for(int t=40;t<40+NIGHT;t++){ look(&G,&k,&w,&W0,0,0,0,h,o,f,a); go(q,t,u); for(int m=0;m<M;m++){ C+=o[m]*u[m]; Q+=u[m]*u[m]; } } return C/Q; }
static double fitter(const Way*q,int cue){ double best=-1; for(int p=1;p<=4&&2*p<=cue;p++){ double s[M*64],B[M*M*4],pa[M*4],X=0,Y=0,Z=0,u[M],v[M]; for(int t=0;t<cue;t++) go(q,40-cue+t,s+t*M); fit(s,cue,p,B); for(int l=0;l<p;l++) for(int m=0;m<M;m++) pa[l*M+m]=s[(cue-1-l)*M+m]; for(int g=0;g<23;g++){ run_on(B,p,pa,v); go(q,40+g,u); for(int m=0;m<M;m++){ X+=v[m]*u[m]; Y+=v[m]*v[m]; Z+=u[m]*u[m]; } } double y=X/sqrt(Y*Z+1e-300); if(y>best) best=y; } return best; }
/* what it heard before: half of the gaits of the rich walkers, by lot */
static void past_life(Being*b,uint64_t who,int S,int R){ uint64_t r[4]; seedr(r,who^0x9A57); int id[SM*RM],n=0; for(int i=0;i<S;i++) if(wk[i].kind==2) for(int j=0;j<R;j++) id[n++]=i*RM+j; for(int i=n-1;i>0;i--){ int j=(int)(uni(r)*(i+1)); int t=id[i]; id[i]=id[j]; id[j]=t; } n/=2; long t0=-1000000; for(int e=0;e<PAST;e++) for(int i=0;i<n;i++){ const Way*q=&wk[id[i]/RM].q[id[i]%RM]; for(int j=0;j<DAY+NIGHT;j++){ double u[M]; go(q,t0+j,u); look(b,&k,&w,&W0,j<DAY?u:0,OK,1,h,o,f,a); if(j==0) even(&b->l); } t0+=DAY+NIGHT; } }
int main(int argc,char**v)
{
    if(argc<10){ puts("company HOURS BEING WORLD HOW HAND S G DULL R [LEARN] [CUT] [AT]"); return 1; }
    double hours=atof(v[1]); uint64_t being=strtoull(v[2],0,10),world=strtoull(v[3],0,10); int how=atoi(v[4]),hand=atoi(v[5]),S=atoi(v[6]),G=atoi(v[7]),U=atoi(v[8]),R=atoi(v[9]),learn=argc>10?atoi(v[10]):1,cut=argc>11?atoi(v[11]):0; double at=argc>12?atof(v[12]):0; k=LAW; w=HAND; long T=(long)(hours*3600/.132); static Being b,d; Rec rr={0,0};
    uint64_t other=being+1>2048?2001:being+1,oworld=world+1>2048?2001:world+1; long D=T/(DAY+NIGHT);
    if(how==5||how==6){ rr.up=malloc(D*sizeof*rr.up); rr.x=malloc(D*sizeof(Way)); body(other); ring_born(&d,other,&k); walkers(how==6?oworld:world,S,G,U,R); for(int i=0;i<910;i++) look(&d,&k,&w,&W0,0,OK,1,h,o,f,a); if(PAST) past_life(&d,other,S,R); live(&d,T,0,0,S,G,R,1,0,at<0?at:0,how==6?oworld:world,&rr,0,other^0x3C3,0); }
    body(being); ring_born(&b,being,&k); walkers(world,S,G,U,R); for(int i=0;i<910;i++) look(&b,&k,&w,&W0,0,OK,1,h,o,f,a); if(PAST) past_life(&b,being,S,R);
    static double Wb[N][N]; memcpy(Wb,b.l.W,sizeof Wb); FILE*log=getenv("LOG")?fopen(getenv("LOG"),"w"):0; if(getenv("BEFORE")){ T=0; } Count c=live(&b,T,how,hand,S,G,R,learn,cut,at,world,0,rr.up?&rr:0,being^0x3C3,log); if(log) fclose(log); double W1=0; for(int i=0;i<N*N;i++) W1+=pow(b.l.W[0][i]-Wb[0][i],2);
    double in=0,in6=0,go_=0; int ni=0,n6=0,nw=0,kn=0,f20=0,f6=0,dk=0,dn=0; for(int i=0;i<S;i++) if(wk[i].kind==2) for(int j=0;j<R;j++){ const Way*q=&wk[i].q[j]; double y=ask(&b,q,20),y6=ask(&b,q,6),x=walks(&b,q); in+=y; ni+=y>.6; in6+=y6; n6+=y6>.6; go_+=x; nw+=x>.5; kn++; f20+=fitter(q,20)>.6; f6+=fitter(q,6)>.6; } else if(wk[i].kind==1){ dn++; dk+=ask(&b,&wk[i].q[0],20)>.6; }
    double days=c.days,la=c.lates; printf("%llu plays %ld known %d of %d inside %.3f known6 %d walks %d walked %.3f fit20 %d fit6 %d dullknown %d | rich %.3f dull %.3f laterich %.3f latedull %.3f keptrich %.3f keptbad %.3f silent %.3f change %.3f moved %.4f | afterrich %.3f afterdull %.3f keptafter %.3f movedafter %.6f arrived %ld\n",(unsigned long long)being,c.days,ni,kn,in/kn,n6,nw,go_/kn,f20,f6,dk,
        c.by[2]/days,c.by[1]/days,c.late[2]/la,c.late[1]/la,c.by[2]?c.kept[2]/(double)c.by[2]:0,c.by[0]?c.kept[0]/(double)c.by[0]:0,c.silent/days,c.change/days,sqrt(W1),c.afts?c.aft[2]/(double)c.afts:0,c.afts?c.aft[1]/(double)c.afts:0,c.afts?c.aftkept/(double)c.afts:0,c.moved,c.arrive[2]); if(nera){ printf("ERAS %llu",(unsigned long long)being); for(int e=0;e<nera;e++) printf(" %.0f",eras[e]); printf(" %d\n",ni); } return 0;
}
