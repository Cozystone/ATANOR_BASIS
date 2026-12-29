/* brk.c : an attacker's own build of the room of "what it has worked on wakes", written from the WORDS of the drawing, not from wakes.c.  The being is gear/ring.h, not a letter changed.
   Every clause of the room is a switch, so that one clause can be changed and all others kept.          usage : brk key=value ...      (keys and defaults: LIST below)
   how   0 the room's dawn law (whose hand does the night's work: hand=) ; 1 lottery over all ; 2 in turn ; 3 one who knows (the rich ones in turn) ; 4 always the same one, by lot
         5 strict copy: the very sounds that the birth `giver` places further on woke in this same room ; 7 a doorkeeper, no hand and no being: he who was heard yesterday stays if his way did not break off in the night, else a lottery ; 8 a sticky lottery that looks at nothing: with chance stick= the same one again if he is there, else by lot
   hand  0 its own ; 1 a goldfish: a twin whose inside wires are put back to birth every dawn, so that it can know nothing but the day just gone ; 2 a piano with the pedal down: fixed wires, never any learning ; 3 a straight-line fit of the day just gone ; 5 its own, but playing from the slow wires alone (only to see whether that would mend anything)
   sch   strangers change  0 at dusk (as drawn) 1 at dawn 2 at any look of the 212, by lot 3 at dawn after a day heard, the very law of the rich, 9 no clock (with wand= : a new way at any look, by lot, so many times in a hundred looks)            rch  the rich one heard goes on to his next verse  0 at dawn (as drawn) 1 at dusk 2 at any look of the 212, by lot 3 at any look of the light only
   dstay days a dull one is heard before his song is over (drawn: 1)   send  the same for a stranger, 0 = never over   sstay  days a stranger keeps one way (drawn: 1)     away  days away (drawn in words: 1 ; wakes.c does 2)
   drift every dusk everybody's pace changes a little (sd)   pause  at dusk everybody rests up to so many looks     hiss, tick, every, late, heavy, uneven : the room's noise and its answers      feel 1 = the room feels the hand's sound, not its movement
   learn / held : what holds from hour `at` on     swap : at that hour all walkers go and others of the same kinds come     era : ask every so many hours      quietat, quiet : from that hour on so many hours with nobody there */
#ifndef RING
#define RING "../../../gear/ring.h"
#endif
#include RING
#define LIST X(hours,2) X(birth,2001) X(how,0) X(hand,0) X(rich,2) X(dull,2) X(strange,4) X(day,152) X(night,60) X(sch,0) X(rch,0) X(dstay,1) X(send,0) X(sstay,1) X(away,1) X(drift,0) X(pause,0) \
  X(hiss,0) X(tick,0) X(every,4) X(tickat,0) X(late,0) X(heavy,0) X(uneven,0) X(feel,0) X(learn,1) X(held,0) X(at,-1) X(swap,-1) X(era,0) X(quietat,-1) X(quiet,0) X(giver,1) X(cmp,0) X(crib,910) X(rstay,6) X(tickoff,-1) X(craft,0) X(visit,0) X(wand,0) X(foreign,0) X(size,0) X(stick,.8)
#define X(n,d) static double p_##n=d;
LIST
#undef X
enum { RV=6, SM=40, JM=8 };
typedef struct { int J; double f[JM],c[JM][M],s[JM][M]; } Song;
typedef struct { Song v[RV],now; int kind,stay,sung,gone,k,broke,when; double tau,rate,work,miss,self,big; } Walker;          /* kind 2 rich, 1 dull, 0 stranger ; k = the verse he stands at */
static const int JJ[RV]={1,2,3,4,6,8}; static Law k; static Hand w; static World W0,W1; static Walker wk[SM]; static double B[M][L]; static int S; static uint64_t rs[4],rl[4],rn[4];
static double h[M],o[M],f[M],a[L];
static Song song(uint64_t*r,int J){ Song q; memset(&q,0,sizeof q); q.J=J; double z=0; for(int j=0;j<J;j++){ q.f[j]=TAU*exp(log(1/24.)+uni(r)*(log(1/5.)-log(1/24.))); for(int m=0;m<M;m++){ q.c[j][m]=normal(r); q.s[j][m]=normal(r); z+=q.c[j][m]*q.c[j][m]+q.s[j][m]*q.s[j][m]; } } z=sqrt(2/z); for(int j=0;j<J;j++) for(int m=0;m<M;m++){ q.c[j][m]*=z; q.s[j][m]*=z; } return q; }
static void place(const Song*q,double t,double*s){ for(int m=0;m<M;m++) s[m]=0; for(int j=0;j<q->J;j++){ const double x=cos(q->f[j]*t),y=sin(q->f[j]*t); for(int m=0;m<M;m++) s[m]+=q->c[j][m]*x+q->s[j][m]*y; } }
static Song stranger(void){ return song(rs,JJ[(int)(uni(rs)*RV)]); }
static void people(uint64_t seed){ uint64_t r[4]; seedr(r,seed^0x1DEA5); int kind[SM]; for(int i=0;i<S;i++) kind[i]=i<p_rich?2:i<p_rich+p_dull; for(int i=S-1;i>0;i--){ int j=(int)(uni(r)*(i+1)),t=kind[i]; kind[i]=kind[j]; kind[j]=t; }
    for(int i=0;i<S;i++){ Walker*p=wk+i; const double tau=p->tau; memset(p,0,sizeof*p); p->tau=tau; p->rate=1; p->big=1; p->kind=kind[i]; if(p->kind==2){ for(int j=0;j<RV;j++) p->v[j]=song(r,JJ[j]); p->k=(int)(uni(r)*RV); p->stay=(int)p_rstay; } else if(p->kind==1){ p->v[0]=song(r,JJ[(int)(uni(r)*RV)]); p->stay=(int)p_dstay; } else p->stay=(int)p_send; p->now=p->kind?p->v[p->k]:stranger(); } }
static void room(uint64_t seed){ uint64_t r[4]; seedr(r,seed^0xBE115); bells(&W0,r); memcpy(B,W0.B,sizeof B); W0.hiss=p_hiss; W0.late=(int)p_late; W0.heavy=p_heavy; W0.uneven=p_uneven; W1=W0; seedr(W1.r,seed^0x99); seedr(rs,seed^0x57A); S=(int)(p_rich+p_dull+p_strange); memset(wk,0,sizeof wk); people(seed); if(p_size>0){ uint64_t q[4]; seedr(q,seed^0xB16); for(int i=0;i<S;i++) wk[i].big=exp(p_size*normal(q)); } }
/* a straight-line fit s(t) = sum over the last 8 looks, least squares on one day */
enum { PA=8, DA=M*PA };
static void fit(const double*s,int n,double*A){ static double G[DA][DA+M]; double tr=0; memset(G,0,sizeof G); for(int t=PA;t<n;t++) for(int i=0;i<DA;i++){ const double u=s[(t-1-i/M)*M+i%M]; for(int j=0;j<DA;j++) G[i][j]+=u*s[(t-1-j/M)*M+j%M]; for(int m=0;m<M;m++) G[i][DA+m]+=u*s[t*M+m]; } for(int i=0;i<DA;i++) tr+=G[i][i]; for(int i=0;i<DA;i++) G[i][i]+=1e-9*tr+1e-12;
    for(int i=0;i<DA;i++){ int q=i; for(int j=i+1;j<DA;j++) if(fabs(G[j][i])>fabs(G[q][i])) q=j; if(q!=i) for(int j=0;j<DA+M;j++){ const double t=G[i][j]; G[i][j]=G[q][j]; G[q][j]=t; } const double z=1/G[i][i]; for(int j=0;j<DA+M;j++) G[i][j]*=z; for(int e=0;e<DA;e++) if(e!=i){ const double y=G[e][i]; for(int j=0;j<DA+M;j++) G[e][j]-=y*G[i][j]; } } for(int m=0;m<M;m++) for(int j=0;j<DA;j++) A[m*DA+j]=G[j][DA+m]; }
static void go_on(const double*A,double*past,double*s){ double z=0; for(int m=0;m<M;m++){ s[m]=0; for(int j=0;j<DA;j++) s[m]+=A[m*DA+j]*past[j]; z+=s[m]*s[m]; } if(z>4) for(int m=0;m<M;m++) s[m]*=2/sqrt(z); memmove(past+M,past,(DA-M)*sizeof(double)); memcpy(past,s,M*sizeof(double)); }
/* wires that were never learnt : eight free swings for every ear, spread evenly over the band, read together.  Nothing in it ever changes. */
static void piano(Loop*q){ memset(q->W,0,sizeof q->W); memset(q->C,0,sizeof q->C); for(int m=0;m<M;m++) for(int j=0;j<8;j++){ const double z=TAU*(1/24.+(1/5.-1/24.)*j/7.); const int i=m*16+2*j; q->W[i][i]=cos(z); q->W[i][i+1]=-sin(z); q->W[i+1][i]=sin(z); q->W[i+1][i+1]=cos(z); q->C[m][i]=1/sqrt(8); } memcpy(q->S,q->W,sizeof q->S); memset(q->x,0,sizeof q->x); }
/* the two questions of the drawing, put on a copy that learns nothing */
static double inside(const Being*b0,const Song*q){ static Being G; G=*b0; World Z=W0; Z.hiss=0; double x=0,y=0,z=0,s[M]; for(int t=20;t<40;t++){ place(q,t,s); look(&G,&k,&w,&Z,s,HELD,0,h,o,f,a); } for(int t=40;t<63;t++){ look(&G,&k,&w,&Z,0,SHORTCUT,0,h,o,f,a); place(q,t,s); for(int m=0;m<M;m++){ x+=f[m]*s[m]; y+=f[m]*f[m]; z+=s[m]*s[m]; } } return x/sqrt(y*z+1e-300); }
static double byhand(const Being*b0,const Song*q){ static Being G; G=*b0; World Z=W0; Z.hiss=0; double x=0,z=0,s[M]; for(int t=0;t<40;t++){ place(q,t,s); look(&G,&k,&w,&Z,s,OK,0,h,o,f,a); } for(int t=40;t<100;t++){ look(&G,&k,&w,&Z,0,OK,0,h,o,f,a); place(q,t,s); for(int m=0;m<M;m++){ double y=0; for(int l=0;l<L;l++) y+=B[m][l]*a[l]; x+=y*s[m]; z+=s[m]*s[m]; } } return x/z; }
static void ask(const Being*b,int*n,int*e){ *n=*e=0; if(p_foreign){ uint64_t r[4]; seedr(r,(uint64_t)p_birth^0xF0E1); for(int i=0;i<2;i++) for(int j=0;j<RV;j++){ const Song q=song(r,JJ[j]); *n+=inside(b,&q)>.6; *e+=byhand(b,&q)>.5; } return; } for(int i=0;i<S;i++) if(wk[i].kind==2) for(int j=0;j<RV;j++){ *n+=inside(b,&wk[i].v[j])>.6; *e+=byhand(b,&wk[i].v[j])>.5; } }
typedef struct { long days,kind[3],silent,rich,richkept,could,sea,searich,strangekept,strange,near,picks,gold,line,stay,nearstay; double chance,share,moved,steps,seadull,chancedull; } Tale;      /* could : nights after which a rich one could have been kept ; sea : dawns at which it went to somebody else, searich : a rich one, chance : what a lottery among the others would give */
static double norm(const double*q,int n){ double z=0; for(int i=0;i<n;i++) z+=q[i]*q[i]; return sqrt(z); }
static int bitten(const Walker*p){ return p->gone>0; }
/* a life.  wr / rd : the sounds of the days, to be copied */
static Tale live(Being*b,Being*g,const Being*born_,long D,int how,int hand,double*wr,const double*rd,const char*tag)
{
    Tale c; memset(&c,0,sizeof c); const int DAY=(int)p_day,NIGHT=(int)p_night,P=DAY+NIGHT; int up=-1,turn=0; const int same=(int)(uni(rl)*S); static double Wm[N][N],tape[4096*M],A3[M*DA],past[DA]; double ears[M],z=0; for(int m=0;m<M;m++){ ears[m]=normal(rn); z+=ears[m]*ears[m]; } for(int m=0;m<M;m++) ears[m]*=p_tick/sqrt(z);
    const double H=3600/.132/P; const long at=p_at<0?-1:(long)(p_at*H),sw=p_swap<0?-1:(long)(p_swap*H),er=(long)(p_era*H),qa=p_quietat<0?-1:(long)(p_quietat*H),ta=(long)(p_tickat*H),tz=p_tickoff<0?2000000000L:(long)(p_tickoff*H); int heard=0; long T=0; Tale old; memset(&old,0,sizeof old);
    static Being F; F=*b;                                                                                                            /* the goldfish that only looks on (cmp) */
    for(long d=0;d<D;d++){
        const int late=at>=0&&d>=at,ln=late||p_at<0?(int)p_learn:1,cu=(late||p_at<0)&&p_held?HELD:OK; if(d==sw) { people((uint64_t)p_birth*31+7); up=-1; }
        if(d==qa){ const long Q=(long)(p_quiet*3600/.132); double st=0,tr=0,lv=0; for(long t=0;t<Q;t++){ double x0[N]; memcpy(x0,b->l.x,sizeof x0); look(b,&k,&w,&W0,0,cu,ln,h,o,f,a); if(t%512==0) even(&b->l); if(t>=Q-455){ double y=0,u=0; for(int j=0;j<N;j++) y+=(b->l.x[j]-x0[j])*(b->l.x[j]-x0[j]); tr+=sqrt(y); for(int m=0;m<M;m++){ double v=0; for(int l=0;l<L;l++) v+=B[m][l]*a[l]; u+=v*v; } st+=u; lv+=dot(b->l.x,b->l.x); } } printf("QUIET %.0f stroke %.4f travel %.4f inside %.4f idle %d\n",p_birth,sqrt(st/455),tr/455,sqrt(lv/455),sqrt(st/455)<.1&&tr/455>.5); int n,e; ask(b,&n,&e); printf("AFTERQUIET %.0f known %d hand %d\n",p_birth,n,e); }
        /* dusk */
        for(int i=0;i<S;i++){ Walker*p=wk+i; p->broke=0; p->work=p->miss=p->self=0; p->when=(int)(uni(rs)*P); if(p_rch==3&&p->kind==2) p->when=NIGHT+(int)(uni(rs)*DAY); if(!p->kind&&p_sch==0&&d%(long)p_sstay==0){ p->now=stranger(); p->broke=1; } if(p->kind==2&&p_rch==1&&i==up){ p->k=(p->k+1)%RV; p->now=p->v[p->k]; p->broke=1; } if(p_drift>0) p->rate=1+p_drift*normal(rs); if(p_pause>0) p->tau+=(int)(uni(rs)*(p_pause+1)); }
        double wf[SM]={0},wl[SM]={0}; if((hand==3||p_cmp)&&heard){ fit(tape,DAY,A3); for(int l=0;l<PA;l++) for(int m=0;m<M;m++) past[l*M+m]=tape[(DAY-1-l)*M+m]; }
        if(hand==5){ *g=*b; memcpy(g->l.W,g->l.S,sizeof g->l.W); }                                              /* a mend that was only looked at : the night's hand plays from the slow wires alone */
        /* the dark */
        for(int j=0;j<NIGHT;j++,T++){ double tk[M],oc[M],of[M]={0},ol[M]={0}; const int tick=p_tick>0&&d>=ta&&d<tz; for(int m=0;m<M;m++) tk[m]=tick&&T%(long)p_every==0?ears[m]:0;
            if(p_wand>0) for(int i=0;i<S;i++) if(!wk[i].kind&&uni(rs)<p_wand){ wk[i].now=stranger(); wk[i].broke=1; }
            for(int i=0;i<S;i++) if(wk[i].when==j){ if(!wk[i].kind&&p_sch==2){ wk[i].now=stranger(); wk[i].broke=1; } if(wk[i].kind==2&&p_rch==2&&i==up){ wk[i].k=(wk[i].k+1)%RV; wk[i].now=wk[i].v[wk[i].k]; wk[i].broke=1; } }
            c.steps+=look(b,&k,&w,&W0,tick?tk:0,cu,ln,h,o,f,a); if(T%512==0) even(&b->l); for(int m=0;m<M;m++){ oc[m]=0; if(p_feel) oc[m]=o[m]; else for(int l=0;l<L;l++) oc[m]+=B[m][l]*a[l]; }
            if(hand==1||hand==2||hand==5){ double hh[M],oo[M],ff[M],aa[L]; look(g,&k,&w,&W1,tick?tk:0,cu,hand==1?ln:0,hh,oo,ff,aa); if(T%512==0) even(&g->l); for(int m=0;m<M;m++){ oc[m]=0; if(p_feel) oc[m]=oo[m]; else for(int l=0;l<L;l++) oc[m]+=B[m][l]*aa[l]; } }
            if(hand==3||p_cmp){ if(heard) go_on(A3,past,ol); else for(int m=0;m<M;m++) ol[m]=.03*normal(rn); if(hand==3) memcpy(oc,ol,sizeof oc); }
            if(p_cmp){ double hh[M],oo[M],ff[M],aa[L]; look(&F,&k,&w,&W1,0,cu,ln,hh,oo,ff,aa); for(int m=0;m<M;m++) for(int l=0;l<L;l++) of[m]+=B[m][l]*aa[l]; }
            for(int i=0;i<S;i++){ double s[M]; place(&wk[i].now,wk[i].tau,s); wk[i].tau+=wk[i].rate; for(int m=0;m<M;m++){ wk[i].work+=oc[m]*s[m]; wk[i].miss+=(oc[m]-s[m])*(oc[m]-s[m]); wk[i].self+=s[m]*s[m]; wf[i]+=of[m]*s[m]; wl[i]+=ol[m]*s[m]; } } }
        /* dawn */
        for(int i=0;i<S;i++) wk[i].work*=wk[i].big;
        const int was=up; int ended=0; if(was>=0){ Walker*p=wk+was; p->sung++; if(p->stay>0&&p->sung>=p->stay){ ended=1; p->gone=(int)p_away; if(!p->gone) p->sung=0; } if(p->kind==2){ c.rich++; c.share+=p->work/p->self/p->big; } }
        int out[SM],free_[SM],n=0; for(int i=0;i<S;i++){ out[i]=bitten(wk+i); if(out[i]&&--wk[i].gone==0) wk[i].sung=0; if(!out[i]) free_[n++]=i; }
        up=-1; double top=0; int near=-1,gf=-1,li=-1; double low=1e300,tf=0,tl=0; for(int i=0;i<S;i++) if(!out[i]){ if(wk[i].work>top){ top=wk[i].work; up=i; } if(wk[i].miss<low){ low=wk[i].miss; near=i; } if(wf[i]>tf){ tf=wf[i]; gf=i; } if(wl[i]>tl){ tl=wl[i]; li=i; } }
        if(how==0&&up>=0){ c.picks++; c.near+=near==up; if(up==was){ c.stay++; c.nearstay+=near==up; } c.gold+=gf==up; c.line+=li==up; }
        if(how==1) up=(int)(uni(rl)*S); else if(how==2) up=(turn++)%S; else if(how==3){ int g_=0,q=(int)(d%(long)p_rich); for(int i=0;i<S;i++) if(wk[i].kind==2&&g_++==q) up=i; } else if(how==4) up=same; else if(how==7) up=was>=0&&!out[was]&&!wk[was].broke?was:n?free_[(int)(uni(rl)*n)]:-1; else if(how==8) up=was>=0&&!out[was]&&uni(rl)<p_stick?was:n?free_[(int)(uni(rl)*n)]:-1;
        int guest=0; if(p_visit>0&&uni(rn)<p_visit){ guest=1; up=-1; for(int i=0;i<S&&up<0;i++){ int j=(int)(uni(rl)*S); if(!out[j]) up=j; } }
        if(was>=0&&!ended){ if(wk[was].kind==2){ c.could++; c.richkept+=up==was; } if(!wk[was].kind){ c.strange++; c.strangekept+=up==was; } } if(up>=0&&up!=was&&!guest){ int y=0,x=0,u=0; for(int i=0;i<n;i++) if(free_[i]!=was){ y++; x+=wk[free_[i]].kind==2; u+=wk[free_[i]].kind==1; } c.sea++; c.searich+=wk[up].kind==2; c.seadull+=wk[up].kind==1; c.chance+=y?x/(double)y:0; c.chancedull+=y?u/(double)y:0; }
        for(int i=0;i<S;i++){ Walker*p=wk+i; if(p->kind==2&&p_rch==0&&i==was){ p->k=(p->k+1)%RV; p->now=p->v[p->k]; } if(!p->kind&&((p_sch==1&&d%(long)p_sstay==0)||(p_sch==3&&i==was))) p->now=stranger(); }
        c.days++; if(up>=0) c.kind[wk[up].kind]++; else c.silent++; if(at>=0&&d==at+1) memcpy(Wm,b->l.W,sizeof Wm);
        if(hand==1){ memcpy(g->l.W,born_->l.W,sizeof g->l.W); memcpy(g->l.S,born_->l.S,sizeof g->l.S); memcpy(g->l.P,born_->l.P,sizeof g->l.P); } if(p_cmp){ memcpy(F.l.W,born_->l.W,sizeof F.l.W); memcpy(F.l.S,born_->l.S,sizeof F.l.S); memcpy(F.l.P,born_->l.P,sizeof F.l.P); }
        /* the light */
        heard=up>=0; for(int j=0;j<DAY;j++,T++){ double s[M]={0}; const int tick=p_tick>0&&d>=ta&&d<tz;
            if(p_wand>0) for(int i=0;i<S;i++) if(!wk[i].kind&&uni(rs)<p_wand) wk[i].now=stranger();
            for(int i=0;i<S;i++) if(wk[i].when==NIGHT+j){ if(!wk[i].kind&&p_sch==2) wk[i].now=stranger(); if(wk[i].kind==2&&(p_rch==2||p_rch==3)&&i==up){ wk[i].k=(wk[i].k+1)%RV; wk[i].now=wk[i].v[wk[i].k]; } }
            if(up>=0) place(&wk[up].now,wk[up].tau,s); if(rd) memcpy(s,rd+(d*DAY+j)*M,sizeof s); if(wr) memcpy(wr+(d*DAY+j)*M,s,sizeof s); for(int i=0;i<S;i++) wk[i].tau+=wk[i].rate; if(tick&&T%(long)p_every==0) for(int m=0;m<M;m++) s[m]+=ears[m];
            const double*u=up>=0||rd||tick?s:0; c.steps+=look(b,&k,&w,&W0,u,cu,ln,h,o,f,a); if(T%512==0) even(&b->l); memcpy(tape+j*M,h,sizeof h); double hh[M],oo[M],ff[M],aa[L]; if(hand==1||hand==2){ look(g,&k,&w,&W1,u,cu,hand==1?ln:0,hh,oo,ff,aa); if(T%512==0) even(&g->l); } if(p_cmp) look(&F,&k,&w,&W1,u,cu,ln,hh,oo,ff,aa); }
        if(er>0&&(d+1)%er==0){ int n1,e1; ask(b,&n1,&e1); const double dd=c.days-old.days; printf("ERA %s %.0f hour %.1f known %d hand %d rich %.3f dull %.3f strange %.3f silent %.3f kept %.3f wires %.3f slow %.3f table %.3f level %.4f steps %.3f\n",tag,p_birth,(d+1)/H,n1,e1,(c.kind[2]-old.kind[2])/dd,(c.kind[1]-old.kind[1])/dd,(c.kind[0]-old.kind[0])/dd,(c.silent-old.silent)/dd,(c.richkept-old.richkept)/(1e-9+c.could-old.could),norm(b->l.W[0],N*N),norm(b->l.S[0],N*N),norm(b->D[0],M*LT),dot(b->l.x,b->l.x)/N,(c.steps-old.steps)/dd/P); fflush(stdout); old=c; }
    }
    if(at>=0&&at+1<D){ for(int i=0;i<N*N;i++) c.moved+=pow(b->l.W[0][i]-Wm[0][i],2); c.moved=sqrt(c.moved); } return c;
}
int main(int argc,char**v)
{
    for(int i=1;i<argc;i++){ char*e=strchr(v[i],'='); int ok=0; if(e){ *e=0;
#define X(n,d) if(!strcmp(v[i],#n)){ p_##n=atof(e+1); ok=1; }
        LIST
#undef X
        } if(!ok){ fprintf(stderr,"no such key: %s\n",v[i]); return 1; } }
    k=LAW; w=HAND; const uint64_t birth=(uint64_t)p_birth; const int how=(int)p_how,hand=(int)p_hand; const long D=(long)(p_hours*3600/.132/(p_day+p_night)); static Being b,g,z; double*snd=0;
    if(how==5){ uint64_t other=birth+(uint64_t)p_giver; while(other>2048) other-=48; snd=malloc(sizeof(double)*D*(long)p_day*M); ring_born(&b,other,&k); room(birth); seedr(rl,other^0x3C3); seedr(rn,other^0x11); for(int i=0;i<p_crib;i++) look(&b,&k,&w,&W0,0,OK,1,h,o,f,a); live(&b,&g,&z,D,0,0,snd,0,"giver"); }
    ring_born(&b,birth,&k); room(birth); seedr(rl,birth^0x3C3); seedr(rn,birth^0x11); if(hand==2){ ring_born(&g,birth,&k); piano(&g.l); World keep=W0; for(int i=0;i<p_crib;i++) look(&g,&k,&w,&W1,0,OK,1,h,o,f,a); W0=keep; }
    for(int i=0;i<p_crib;i++) look(&b,&k,&w,&W0,0,OK,1,h,o,f,a); if(p_craft>0){ const double e0=p_era; p_era=0; room(birth^0x5A5A00); live(&b,&g,&z,(long)(p_craft*3600/.132/(p_day+p_night)),0,0,0,0,"craft"); p_era=e0; room(birth); for(int i=0;i<p_crib;i++) look(&b,&k,&w,&W0,0,OK,1,h,o,f,a); } z=b; if(hand==1) g=b; static double Wb[N][N]; memcpy(Wb,b.l.W,sizeof Wb);
    const Tale c=live(&b,&g,&z,D,how,hand,0,snd,"life"); int n,e; ask(&b,&n,&e); double mv=0; for(int i=0;i<N*N;i++) mv+=pow(b.l.W[0][i]-Wb[0][i],2);
    printf("%llu days %ld known %d hand %d of %d rich %.4f dull %.4f strange %.4f silent %.4f share %.4f kept %.4f found %.4f chance %.4f founddull %.4f chancedull %.4f held_stranger %.4f near %.4f nearstay %.4f gold %.4f line %.4f moved %.6f movedafter %.6f steps %.4f\n",(unsigned long long)birth,c.days,n,e,(int)p_rich*RV,c.kind[2]/(double)c.days,c.kind[1]/(double)c.days,c.kind[0]/(double)c.days,c.silent/(double)c.days,
        c.rich?c.share/c.rich:-1,c.could?c.richkept/(double)c.could:-1,c.sea?c.searich/(double)c.sea:-1,c.sea?c.chance/c.sea:-1,c.sea?c.seadull/c.sea:-1,c.sea?c.chancedull/c.sea:-1,c.strange?c.strangekept/(double)c.strange:-1,c.picks?c.near/(double)c.picks:-1,c.stay?c.nearstay/(double)c.stay:-1,c.picks?c.gold/(double)c.picks:-1,c.picks?c.line/(double)c.picks:-1,sqrt(mv),c.moved,c.steps/(c.days*(p_day+p_night))); return 0;
}
