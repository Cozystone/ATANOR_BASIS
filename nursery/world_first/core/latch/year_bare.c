/* ringyear DAYS SEED MODE : the same life as in year7.c (16 h awake: 3 min of a tune, 1 min of quiet; half the tunes are five familiar ones, half brand new; 8 h asleep), same law, same exam.
   MODE 0 = the old loop: in the quiet it goes round by itself (and its level keeper and its fading go on working).  MODE 2 = the same, but nothing in its wires changes in the quiet.  MODE 3 = the old loop, but at the seam (somebody begins to sing) it must first notice that it is somebody else, as the ring does, before it learns.  MODE 1 = the ring: in the quiet it can only go on through hand, world and ear.  MODE 4 = the ring, its hand tied in every quiet minute of its life (a judge asked for it: how much of what it keeps is due to its playing?).  Asleep all are the same.
   At day 100 the ring that has lived them is cut in its own turn (hand, strike, toy, ear) and the travel of its inside is printed (watcher ga: do not tell of one birth what was seen in another). */
#ifndef RING
#define RING "ring.h"
#endif
#include RING
static Law k; static Hand w; static World W0; static double h[M],o[M],f[M],a[L];
static void dream(Being*b,int learn){ double p[N],n,g=foresee(&b->l,&k,p,&n); take(&b->l,&k,p,g,n,0,0,learn); }
#ifdef SECOND
static void anew(Being*b){ b->mine=1; b->O=0; b->wait=-1; b->still=0; }
#else
static void anew(Being*b){ b->mine=1; b->O=0; b->due=-1; }
#endif
/* MODE 5 (12-29, 18:00): the old loop by itself, as in year7.c : every look of a song goes straight into loop5.h, no hand, no turn, no catch anywhere, also not in the cue of the exam */
static int bare=0; static void listen(Being*b,const double*s,int learn){ double p[N],n,g=foresee(&b->l,&k,p,&n); for(int m=0;m<M;m++) f[m]=dot(b->l.C[m],p); take(&b->l,&k,p,g,n,s,(1u<<M)-1,learn); }
static Being E;
/* 12 s of the tune, then 6 s of its own: in fancy (fan) and through the hand (han) */
static double same,sameT[2]; /* in fancy, over the very looks in which the hand played */
static double wall;           /* the hand counted by the wall clock: every look counts, also the one lost when the singer stops (asked for by watcher ga, 12-29 16:57, before any unseen birth was run) */
static void exam(const Being*b,const Tune*q,uint64_t*r,double*wrong,double*fan,double*han)
{   E=*b; double s[M],X=0,Y=0,Z=0,U=0,V=0,t0=1e4*uni(r); *wrong=0; for(int t=0;t<92;t++){ sing(q,t0+t,s); if(bare) listen(&E,s,0); else look(&E,&k,&w,&W0,s,OK,0,h,o,f,a); if(t>=15&&t<46){ double y=0; for(int m=0;m<M;m++) y+=(s[m]-f[m])*(s[m]-f[m]); *wrong+=y/M/k.e/31; } } static Being G; G=E;
    static double fa[46][M]; for(int t=92;t<138;t++){ look(&E,&k,&w,&W0,0,SHORTCUT,0,h,o,f,a); memcpy(fa[t-92],f,sizeof f); sing(q,t0+t,s); for(int m=0;m<M;m++){ X+=f[m]*s[m]; Y+=f[m]*f[m]; Z+=s[m]*s[m]; } } *fan=X/sqrt(Y*Z+1e-300); X=Y=Z=0;
    { static Being H; H=G; static World keep; keep=W0; for(int t=92;t<138;t++){ look(&H,&k,&w,&W0,0,OK,0,h,o,f,a); sing(q,t0+t,s); for(int m=0;m<M;m++){ X+=h[m]*s[m]; Y+=h[m]*h[m]; Z+=s[m]*s[m]; } } W0=keep; wall=X/sqrt(Y*Z+1e-300); X=Y=Z=0; }
    int g=0; for(int i=0;i<2000&&g<46;i++){ const int turn=G.mine; if(!look(&G,&k,&w,&W0,0,OK,0,h,o,f,a)) continue; sing(q,t0+92+g,s); if(turn) for(int m=0;m<M;m++){ X+=h[m]*s[m]; Y+=h[m]*h[m]; Z+=s[m]*s[m]; U+=fa[g][m]*s[m]; V+=fa[g][m]*fa[g][m]; } g++; } *han=g<46?0:X/sqrt(Y*Z+1e-300); same=U/sqrt(V*Z+1e-300); }
int main(int argc,char**v)
{
    double days=atof(v[1]); uint64_t seed=strtoull(v[2],0,10); int mode=atoi(v[3]),mode0learn=1,seam=0,tied=0; if(mode==4){ mode=1; tied=1; } if(mode==2){ mode=0; mode0learn=0; } if(mode==3){ mode=0; seam=1; } if(mode==5){ mode=0; bare=1; } k=LAW; w=HAND; static Being b,Q; ring_born(&b,seed,&k); uint64_t r[4],z[4],y[4]; seedr(r,seed^0xABCDEF); seedr(z,seed^0x123456); seedr(y,seed^0xABC); bells(&W0,y);
    const int64_t day=(int64_t)(86400/.132),end=(int64_t)(days*day); double marks[]={.6,1,2.6,3,9.6,10,29.6,30,99.6,100}; int mk=0,n=0; Tune known[5],last; for(int i=0;i<5;i++) known[i]=fresh(r); last=known[0]; double s[M],lo=9,hi=0; int64_t t=0,pass=0,quiet=0; double loud=0;
    for(int i=0;i<910;i++) look(&b,&k,&w,&W0,0,OK,1,h,o,f,a);                                         /* the crib: two minutes to cut its teeth (both modes) */
    while(t<end){
        if(t%day<day*2/3){ int j=n<5?n:(int)(uni(r)*10); n++; if(j>=5) last=fresh(r); const Tune*q=j<5?&known[j]:&last; double t0=1e4*uni(r);
            if(seam) anew(&b); for(int i=0;i<1400;i++){ sing(q,t0+i,s); if(bare) listen(&b,s,1); else look(&b,&k,&w,&W0,s,OK,1,h,o,f,a); } even(&b.l);
            for(int i=0;i<400;i++){ if(mode){ pass+=look(&b,&k,&w,&W0,0,tied?HELD:OK,1,h,o,f,a); quiet++; for(int m=0;m<M;m++) loud+=o[m]*o[m]; } else dream(&b,mode0learn); } t+=1800; }
        else { for(int i=0;i<1800;i++) dream(&b,1); t+=1800; }
        double m=level(&b.l); if(!(m<1e6)){ printf("BROKE seed %llu day %.2f\n",(unsigned long long)seed,t/(double)day); return 0; } if(m<lo) lo=m; if(m>hi) hi=m;
        if(mk<10&&t>=marks[mk]*day){ double fs=0,gs=0,fw=0,ff=0,fh=0,nw=0,nf=0,nh=0,c1,c2,c3,got=0,gf=0,gh=0,wk=0,wn=0; for(int i=0;i<5;i++){ exam(&b,&known[i],z,&c1,&c2,&c3); wk+=wall/5; fw+=c1/5; ff+=c2/5; fh+=c3/5; fs+=same/5; }
            for(int i=0;i<8;i++){ Tune q=fresh(z); exam(&b,&q,z,&c1,&c2,&c3); nw+=c1/8; nf+=c2/8; nh+=c3/8; Q=b; double t0=1e4*uni(z); for(int u=0;u<1400;u++){ sing(&q,t0+u,s); if(bare) listen(&Q,s,1); else look(&Q,&k,&w,&W0,s,OK,1,h,o,f,a); } exam(&Q,&q,z,&c1,&c2,&c3); gf+=c2/8; gh+=c3/8; wn+=wall/8; gs+=same/8; } (void)got;
            printf("mode %d seed %llu day %g | familiar fancy %.3f hand %.3f | new fancy %.3f hand %.3f | never fancy %.3f hand %.3f | level %.2f %.2f | quiet passed %.3f loud %.2f | fancysame %.3f %.3f\n",seam?3:tied?4:mode0learn?mode:2,(unsigned long long)seed,marks[mk],ff,fh,gf,gh,nf,nh,lo,hi,quiet?pass/(double)quiet:0,quiet?sqrt(loud/quiet):0,fs,gs); printf("wall seed %llu day %g familiar %.3f new %.3f\n",(unsigned long long)seed,marks[mk],wk,wn); fflush(stdout);
            if(mode==1&&!tied&&marks[mk]==100){ const int cs[]={OK,HELD,TEETH,DUMB,EAR}; static World keep; keep=W0; printf("cuts seed %llu day 100",(unsigned long long)seed); for(int c=0;c<5;c++){ E=b; anew(&E); W0=keep; for(int i=0;i<150;i++) look(&E,&k,&w,&W0,0,OK,1,h,o,f,a); double path=0,x0[N]; int ps=0; for(int i=0;i<455;i++){ memcpy(x0,E.l.x,sizeof x0); ps+=look(&E,&k,&w,&W0,0,cs[c],1,h,o,f,a); double d=0; for(int j=0;j<N;j++) d+=(E.l.x[j]-x0[j])*(E.l.x[j]-x0[j]); path+=sqrt(d); } printf(" %s %.6f %d",c==0?"free":c==1?"held":c==2?"strikeout":c==3?"toyaway":"earstop",path,ps); } W0=keep; printf("\n"); }
            mk++; lo=9; hi=0; pass=quiet=0; loud=0; }
    }
    return 0;
}
