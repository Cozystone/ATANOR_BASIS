/* wakes HOURS BIRTH HOW [LEARN] [HELD] [AT]      THE DRAWING, in one short program.  The being is gear/ring.h (the ring before the cut, seven when-then lines), included as it is, not a letter changed.
   THE ROOM.  Eight walkers go their ways without end, each a place s_i(t) in the four-dimensional place in which the hand's bells sound.
     1  Light (152 looks) and dark (60 looks) follow each other.  By light one walker is awake and heard ; in the dark all sleep-walk on, unheard.
     2  WHAT THE HAND HAS WORKED ON WAKES :   awake tomorrow = argmax_i  sum_dark o . s_i ,  if that is more than nothing.      (o = where the hand is ; hand . place = the work done on him)
     3  A SONG HAS AN END :  a walker with R verses goes on to the next verse each day he is awake ; after the last he cannot be had for one day.
     4  (BODIES=1) No two bodies are alike :  a birth hears with one pair of its ears, a walker sounds in one pair.
   Who lives there : 2 with six verses of their own (1,2,3,4,6,8 tones), 2 with one verse, 4 who never go the same way twice (they change at dusk).  All under the same law ; the being is told nothing.
   BY FORM   hand still : every sum is 0, nobody wakes, nothing is heard, no wire changes.   The only sound there is, is the one its hand has woken : it can learn nothing else.
             a look of learning : f(x) -> f(x) + share (heard - f(x)), share >= .05 : the hand's next deed in that state moves toward what was heard by what was not yet known ; without learning it does not move.
   HOW   0 its own hand ; 1 as many days, awake by lot ; 2 in turn ; 3 by one who knows (those with six verses that this body can hear, in turn) ; 4 always the same one, by lot
         5 the very sounds that another birth woke in this wood ; 6 the numbers that another birth woke in another wood.      LEARN 0 / HELD 1 from hour AT on. */
#ifndef RING
#define RING "../../gear/ring.h"
#endif
#include RING
#ifndef BODIES
#define BODIES 0
#endif
#ifndef UNEVEN
#define UNEVEN 0        /* 0 : all equally loud.  2 : each walker's loudness by lot between a half and twice */
#endif
#ifndef DULL
#define DULL 2
#endif
#ifndef STRANGERS
#define STRANGERS 4
#endif
enum { DAY=152, NIGHT=60, RICH=2, S=RICH+DULL+STRANGERS, R=6 };
typedef struct { int J; double f[8],c[8][M],s[8][M]; } Way;
typedef struct { Way q[R],now; int kind,off,hi,sung,over; double work,loud; } Walker;                      /* kind 2 = six verses, 1 = one verse, 0 = never the same way twice */
static const int JJ[6]={1,2,3,4,6,8}; static Law k; static Hand w; static World W0; static Walker wk[S]; static uint64_t rn[4]; static double B[M][L],ear[M],h[M],o[M],f[M],a[L];
static Way way(uint64_t*r,int J){ Way q; memset(&q,0,sizeof q); q.J=J; double p=0; for(int j=0;j<J;j++){ q.f[j]=TAU*exp(log(1/24.)+uni(r)*(log(1/5.)-log(1/24.))); for(int m=0;m<M;m++){ q.c[j][m]=normal(r); q.s[j][m]=normal(r); p+=q.c[j][m]*q.c[j][m]+q.s[j][m]*q.s[j][m]; } } p=sqrt(2/p); for(int j=0;j<J;j++) for(int m=0;m<M;m++){ q.c[j][m]*=p; q.s[j][m]*=p; } return q; }
static void band(Way*q,int hi){ if(!BODIES) return; double p=0,z=0; for(int j=0;j<q->J;j++) for(int m=0;m<M;m++){ double y=q->c[j][m]*q->c[j][m]+q->s[j][m]*q->s[j][m]; p+=y; if((m>=M/2)!=hi) q->c[j][m]=q->s[j][m]=0; else z+=y; } z=sqrt(p/z); for(int j=0;j<q->J;j++) for(int m=0;m<M;m++){ q->c[j][m]*=z; q->s[j][m]*=z; } }
static void place(const Way*q,double t,double*s){ for(int m=0;m<M;m++) s[m]=0; for(int j=0;j<q->J;j++){ double x=cos(q->f[j]*t),y=sin(q->f[j]*t); for(int m=0;m<M;m++) s[m]+=q->c[j][m]*x+q->s[j][m]*y; } }
static void loud(Way*q,double g){ if(g==1) return; for(int j=0;j<q->J;j++) for(int m=0;m<M;m++){ q->c[j][m]*=g; q->s[j][m]*=g; } }
static Way stranger(int i){ Way q=way(rn,JJ[(int)(uni(rn)*6)]); band(&q,wk[i].hi); loud(&q,wk[i].loud); return q; }
static void wood(uint64_t ws)
{
    uint64_t r[4]; seedr(r,ws^0xABC); bells(&W0,r); memcpy(B,W0.B,sizeof B); for(int m=0;m<M;m++) if(!ear[m]) for(int l=0;l<L;l++) W0.B[m][l]=0; seedr(rn,ws^0x9A7);
    int kind[S],nth[3]={0,0,0}; for(int i=0;i<S;i++) kind[i]=i<RICH?2:i<RICH+DULL; for(int i=S-1;i>0;i--){ int j=(int)(uni(r)*(i+1)),t=kind[i]; kind[i]=kind[j]; kind[j]=t; } memset(wk,0,sizeof wk);
    for(int i=0;i<S;i++){ Walker*p=wk+i; p->kind=kind[i]; p->hi=nth[kind[i]]++&1; p->off=(int)(uni(r)*R); for(int j=0;j<R;j++) p->q[j]=way(r,JJ[j]); if(p->kind==1){ int j=(int)(uni(r)*6); p->q[0]=way(r,JJ[j]); } for(int j=0;j<R;j++) band(&p->q[j],p->hi); p->loud=UNEVEN?exp((uni(r)*2-1)*log((double)UNEVEN)):1; for(int j=0;j<R;j++) loud(&p->q[j],p->loud); }
}
static void body(uint64_t birth){ uint64_t r[4]; seedr(r,birth^0xEA2); int hi=uni(r)<.5; for(int m=0;m<M;m++) ear[m]=!BODIES||(m>=M/2)==hi; }
static void hear(Being*b,const double*s,int cut,int learn){ double u[M]; if(s) for(int m=0;m<M;m++) u[m]=s[m]*ear[m]; look(b,&k,&w,&W0,s?u:0,cut,learn,h,o,f,a); }
typedef struct { int up; Way now; } Day; typedef struct { double rich,dull,kept,silent,late,moved; } Tale;
static Tale live(Being*b,long D,int how,int learn,int held,long at,Day*write,const Day*read,uint64_t lot)
{
    Tale c={0}; uint64_t rl[4]; seedr(rl,lot); int up=-1,turn=0,same=(int)(uni(rl)*S),good[RICH],g=0; static double Wm[N][N]; for(int i=0;i<S;i++){ wk[i].now=wk[i].kind==2?wk[i].q[wk[i].off]:wk[i].kind?wk[i].q[0]:stranger(i); if(wk[i].kind==2&&ear[wk[i].hi*(M/2)]) good[g++]=i; }
    for(long d=0;d<D;d++){ const int ln=d<at||learn,cu=d<at||!held?OK:HELD; const int P=DAY+NIGHT;
        /* the dark : the hand does what the inside foretells ; the room sums the work done on every sleeper */
        for(int i=0;i<S;i++) wk[i].work=0;
        for(long t=d*P;t<d*P+NIGHT;t++){ for(int i=0;i<S;i++) if(!wk[i].kind&&uni(rn)<.05) wk[i].now=stranger(i); hear(b,0,cu,ln); if(t%512==0) even(&b->l); for(int m=0;m<M;m++){ o[m]=0; for(int l=0;l<L;l++) o[m]+=B[m][l]*a[l]; } for(int i=0;i<S;i++){ double s[M]; place(&wk[i].now,t,s); for(int m=0;m<M;m++) wk[i].work+=o[m]*s[m]; } }
        /* dawn */
        for(int i=0;i<S;i++){ Walker*p=wk+i; if(p->over>0){ if(--p->over==0) p->sung=0; p->work=0; } else if(p->kind&&i==up&&++p->sung>=(p->kind==2?R:1)){ p->over=1; p->work=0; } }
        const int was=up; up=-1; double top=0; for(int i=0;i<S;i++) if(wk[i].work>top){ top=wk[i].work; up=i; }
        if(how==1) up=(int)(uni(rl)*S); else if(how==2) up=(turn++)%S; else if(how==3) up=good[d%g]; else if(how==4) up=same; else if(how>=5) up=read[d].up;
        for(int i=0;i<S;i++) if(wk[i].kind) wk[i].now=wk[i].q[wk[i].kind==2?(wk[i].sung+wk[i].off)%R:0]; Way now; memset(&now,0,sizeof now); if(up>=0) now=how==5?read[d].now:wk[up].now; if(write){ write[d].up=up; write[d].now=now; }
        c.silent+=up<0; if(up>=0){ c.rich+=wk[up].kind==2; c.dull+=wk[up].kind==1; c.kept+=up==was; if(d>=D*3/4) c.late+=(wk[up].kind==2)/(double)(D-D*3/4); } if(d==at+1) memcpy(Wm,b->l.W,sizeof Wm);
        /* the light : it hears the one who is awake, and nobody else */
        for(long t=d*P+NIGHT;t<(d+1)*P;t++){ double s[M]; for(int i=0;i<S;i++) if(!wk[i].kind&&uni(rn)<.05){ wk[i].now=stranger(i); if(i==up) now=wk[i].now; } if(up>=0) place(&now,t,s); hear(b,up>=0?s:0,cu,ln); if(t%512==0) even(&b->l); }
    }
    if(at+1<D) for(int i=0;i<N*N;i++) c.moved+=pow(b->l.W[0][i]-Wm[0][i],2); c.moved=sqrt(c.moved); c.rich/=D; c.dull/=D; c.kept/=D; c.silent/=D; return c;
}
/* what is asked, on a copy that learns nothing.  knows : hears 20 looks of a verse, goes on 23 looks in fancy, likeness to the true way more than .6.   hand : hears 40 looks, then in the dark its own hand does more than half of the work */
static int knows(const Being*b0,const Way*q){ static Being G; G=*b0; double X=0,Y=0,Z=0,s[M]; for(int t=20;t<40;t++){ place(q,t,s); hear(&G,s,HELD,0); } for(int t=40;t<63;t++){ hear(&G,0,SHORTCUT,0); place(q,t,s); for(int m=0;m<M;m++){ X+=f[m]*s[m]; Y+=f[m]*f[m]; Z+=s[m]*s[m]; } } return X>.6*sqrt(Y*Z); }
static int hand(const Being*b0,const Way*q){ static Being G; G=*b0; double C=0,Q=0,s[M]; for(int t=0;t<40;t++){ place(q,t,s); hear(&G,s,OK,0); } for(int t=40;t<40+NIGHT;t++){ hear(&G,0,OK,0); place(q,t,s); for(int m=0;m<M;m++){ double y=0; for(int l=0;l<L;l++) y+=B[m][l]*a[l]; C+=y*s[m]; Q+=s[m]*s[m]; } } return C>.5*Q; }
int main(int argc,char**v)
{
    if(argc<4){ puts("wakes HOURS BIRTH HOW [LEARN] [HELD] [AT]"); return 1; } k=LAW; w=HAND; const uint64_t birth=strtoull(v[2],0,10),other=birth+1>2048?2001:birth+1; const int how=atoi(v[3]),learn=argc>4?atoi(v[4]):1,held=argc>5?atoi(v[5]):0; const long D=(long)(atof(v[1])*3600/.132)/(DAY+NIGHT),at=argc>6?(long)(atof(v[6])*3600/.132/(DAY+NIGHT)):0;
    static Being b; Day*tape=0; if(how>=5){ tape=malloc(D*sizeof*tape); body(other); ring_born(&b,other,&k); wood(how==5?birth:other); for(int i=0;i<910;i++) hear(&b,0,OK,1); live(&b,D,0,1,0,D,tape,0,other^0x3C3); }
    body(birth); ring_born(&b,birth,&k); wood(birth); for(int i=0;i<910;i++) hear(&b,0,OK,1);                 /* two minutes alone with its hand first */
    const Tale c=live(&b,D,how,learn,held,at,0,tape,birth^0x3C3); int n=0,e=0,m=0; for(int i=0;i<S;i++) if(wk[i].kind==2) for(int j=0;j<R;j++){ n+=knows(&b,&wk[i].q[j]); e+=hand(&b,&wk[i].q[j]); m++; }
    printf("%llu days %ld known %d hand %d of %d | with those of six verses %.3f of one %.3f late %.3f same again %.3f silent %.3f | wires moved after %.6f\n",(unsigned long long)birth,D,n,e,m,c.rich,c.dull,c.late,c.kept,c.silent,c.moved); return 0;
}
