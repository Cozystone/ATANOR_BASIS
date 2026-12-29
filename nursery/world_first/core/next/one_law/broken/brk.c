/* brk HOURS SEED WHO [key=value ...] : the drawing in its own room, and in rooms that differ from it in ONE thing each.  Written new, nothing taken from shaft.c but the numbers of the drawing.
   The box : n places after the first, each with its own note (loudness 1) and its own right limb of six.  Waits T ticks for a hard stroke (> thr, only the hardest counts).  Right : the next note.  Not in time : it falls back with its first note.
   WHO strikes : own | off (its own hand, learning off from birth) | lot | perfect | twin (the strokes of another birth in the very same box) | copy (the strokes of another birth in a box of its own)
                | listen (the box is played by another birth, this one's limbs are still and it only hears)
                | list (a mindless list : at this note one limb for the whole visit, the next limb at the next visit ; the limb that was followed by another note than the first is kept, and crossed out when it fails.  It knows only what it hears and which limb it moved)
   One thing changed :
     late=1,2..   the note sounds so many ticks after the right stroke (nothing else sounds, no falling back meanwhile)   lates=share of the answers that come late (1 = all)
     mute=1       the box falls back without a sound
     strict=1     a wrong hard stroke makes the box fall back at once (with its first note)
     rattle=1     one limb of the six (by birth) has a sound of its own whenever it is struck hard and is not the right one ; rattle=2 : only while the box rests ; rattle=6 all limbs, each its own (the author's thud)
     tick=P       a clock in the room knocks every P ticks (loudness knock=1)
     soft=k       k of the places have a soft note (loudness .4, below the bar .5)
     hiss=h       hiss on every ear
     gone=share   from this share of the life on the box is taken out of the room
     hold=share   from this share on the hand is held          off=share learning off from this share on          change=share new right limbs from this share on
     swap=share   from this share on another box               back=share the first box again
     songs=h      before the box, h hours in which somebody else sings and nothing answers
     slices=k     mean depth of the rounds in k parts of the life
     ask=1        questions at the end, on copies, learning off : notes, limbs, depth by its own hand (middle of 25 rounds)                                                              */
#include "law.h"
#define TOP 200
typedef struct { int n,T,late,mute,strict,rattle,tick,limb0; double thr,hiss,knock,lates; int right[TOP+1],at,timer,pend; long clock; double note[TOP+1][E],own[LIMBS][E],bang[E]; Rng r; } Box;
static int SOFT=0;
static void unit(double*v,Rng*r){ double q=0; for(int m=0;m<E;m++){ v[m]=gauss(r); q+=v[m]*v[m]; } for(int m=0;m<E;m++) v[m]/=sqrt(q); }
static void box_born(Box*w,uint64_t seed,uint64_t room){ Rng r=rng(seed,1000+room); for(int i=0;i<=TOP;i++){ unit(w->note[i],&r); w->right[i]=(int)(u01(&r)*LIMBS); } for(int l=0;l<LIMBS;l++) unit(w->own[l],&r); unit(w->bang,&r); w->limb0=(int)(u01(&r)*LIMBS); w->r=rng(seed,2000+room); if(SOFT>0){ int k=0; Rng z=rng(seed,3500+room); while(k<SOFT){ int i=1+(int)(u01(&z)*(w->n-1)); double q=0; for(int m=0;m<E;m++) q+=w->note[i][m]*w->note[i][m]; if(q>.5){ for(int m=0;m<E;m++) w->note[i][m]*=.4; k++; } } } w->at=w->timer=0; w->pend=-1; w->clock=0; }
/* 1 the box went on, -1 it fell back, 0 neither ; *hit the limb struck hard, *rat 1 if the rattle sounded, *kn 1 if the clock knocked */
static int box(Box*w,const double*a,double*s,int*hit,int*rat,int*kn)
{
    int h=-1,o=0; double top=w->thr; for(int l=0;l<LIMBS;l++) if(fabs(a[l])>top){ top=fabs(a[l]); h=l; } *hit=h; *rat=*kn=0; for(int m=0;m<E;m++) s[m]=0;
    const int right=h>=0&&w->at<w->n&&h==w->right[w->at]; int go=0;
    if(w->pend>=0){ if(--w->pend<0) go=1; }
    else if(right){ if(w->late>0&&(w->lates>=1||u01(&w->r)<w->lates)) w->pend=w->late-1; else go=1; }
    else if(w->at>0&&(++w->timer>=w->T||(w->strict&&h>=0))){ w->at=w->timer=0; if(!w->mute) memcpy(s,w->note[0],E*sizeof*s); o=-1; }
    if(go){ w->at++; w->timer=0; memcpy(s,w->note[w->at],E*sizeof*s); o=1; }
    else if(h>=0&&!right&&((w->rattle==1&&h==w->limb0)||(w->rattle==2&&h==w->limb0&&w->at==0&&o==0)||w->rattle==6)){ for(int m=0;m<E;m++) s[m]+=w->own[h][m]; *rat=1; }
    if(w->tick>0&&++w->clock%w->tick==0){ for(int m=0;m<E;m++) s[m]+=w->knock*w->bang[m]; *kn=1; }
    if(w->hiss>0) for(int m=0;m<E;m++) s[m]+=w->hiss*gauss(&w->r); return o;
}
static Being b,c,was; static Box W,V,Z;
static double key(int n,char**v,const char*name,double d){ size_t z=strlen(name); for(int i=4;i<n;i++) if(!strncmp(v[i],name,z)&&v[i][z]=='=') d=atof(v[i]+z+1); return d; }
/* the box is played to a copy with the right strokes ; of how many places does it foretell the right next note (nearest of all n, the falling-back note taken out of both), and is the right limb the strongest drive ? */
static void asked(const Being*b0,const Box*w,double*notes,double*limbs)
{
    static Being e; e=*b0; double p[PN+16],a[LIMBS]={0}; const double*z=w->note[0];
    for(int i=0;i<w->n;i++){ tell(&e,p); double t=0,u[E],best=-9; int j0=-1,l0=0; for(int m=0;m<E;m++) t+=EAR(p,m)*z[m]; for(int m=0;m<E;m++) u[m]=EAR(p,m)-t*z[m];
        for(int j=1;j<=w->n;j++){ double g=0,y=0,x=0; for(int m=0;m<E;m++) g+=w->note[j][m]*z[m]; for(int m=0;m<E;m++){ double o=w->note[j][m]-g*z[m]; y+=o*o; x+=o*u[m]; } x/=sqrt(y+1e-300); if(x>best){ best=x; j0=j; } }
        for(int l=1;l<LIMBS;l++) if(fabs(DRIVE(p,l))>fabs(DRIVE(p,l0))) l0=l; *notes+=j0==i+1; *limbs+=l0==w->right[i]; for(int l=0;l<LIMBS;l++) a[l]=l==w->right[i]; live(&e,p,w->note[i+1],a,0); }
}
static double goes(const Being*b0,const Box*w){ static Being e; static Box q; e=*b0; q=*w; int deep[25],r=0,at=0,h,x,y; double p[PN+16],a[LIMBS],s[E]; for(long t=0;t<200000&&r<25;t++){ tell(&e,p); act(&e,p,a); const int o=box(&q,a,s,&h,&x,&y); live(&e,p,s,a,0); if(o>0) at=q.at; if(o<0){ deep[r++]=at; at=0; } }
    if(!r) return 0; for(int i=0;i<r;i++) for(int j=i+1;j<r;j++) if(deep[j]<deep[i]){ int t=deep[i]; deep[i]=deep[j]; deep[j]=t; } return deep[r/2]; }
/* songs=h : before the box, h hours in a room where somebody sings all the time (three tones, loudness about 1, a new tune every 3 minutes) and nothing answers a stroke */
static void songs(Being*q,uint64_t seed,double h){ Rng r=rng(seed,4000); double om[3]={0},c0[3][E],q0[3][E],p[PN+16],a[LIMBS],s[E]; const long END=(long)(h*3600/.132); for(long t=0;t<END;t++){ if(t%1364==0){ double w=0; for(int j=0;j<3;j++){ om[j]=6.283185307179586*exp(log(1/24.)+u01(&r)*(log(1/5.)-log(1/24.))); for(int m=0;m<E;m++){ c0[j][m]=gauss(&r); q0[j][m]=gauss(&r); w+=c0[j][m]*c0[j][m]+q0[j][m]*q0[j][m]; } } w=1/sqrt(w/2); for(int j=0;j<3;j++) for(int m=0;m<E;m++){ c0[j][m]*=w; q0[j][m]*=w; } }
    for(int m=0;m<E;m++) s[m]=0; for(int j=0;j<3;j++){ const double x=cos(om[j]*t),y=sin(om[j]*t); for(int m=0;m<E;m++) s[m]+=c0[j][m]*x+q0[j][m]*y; } tell(q,p); act(q,p,a); live(q,p,s,a,1); } }
int main(int argc,char**v)
{
    const double hours=atof(v[1]); const uint64_t seed=strtoull(v[2],0,10); const char*who=v[3];
    GAIN=key(argc,v,"gain",GAIN); FEEL=key(argc,v,"feel",FEEL); STRONG=key(argc,v,"strong",STRONG); TREMBLE=key(argc,v,"tremble",TREMBLE); BAR=key(argc,v,"bar",BAR); SLOW=key(argc,v,"slow",0); NEAR=key(argc,v,"near",NEAR); STEPS=(int)key(argc,v,"steps",0); LEARNS=(int)key(argc,v,"learns",0); LAG=key(argc,v,"lag",0); 
#if !defined(FROZEN) && !defined(BOOK)
    KEEP=(int)key(argc,v,"keep",1); RESET=(int)key(argc,v,"reset",1);
#endif
   
    memset(&W,0,sizeof W); W.n=(int)key(argc,v,"n",24); W.T=(int)key(argc,v,"T",3); W.thr=key(argc,v,"thr",.6); W.late=(int)key(argc,v,"late",0); W.lates=key(argc,v,"lates",1); W.mute=(int)key(argc,v,"mute",0); W.strict=(int)key(argc,v,"strict",0); W.rattle=(int)key(argc,v,"rattle",0); W.tick=(int)key(argc,v,"tick",0); W.knock=key(argc,v,"knock",1); W.hiss=key(argc,v,"hiss",0); SOFT=(int)key(argc,v,"soft",0);
    const double hold=key(argc,v,"hold",9),off=key(argc,v,"off",9),change=key(argc,v,"change",9),gone=key(argc,v,"gone",9),swap=key(argc,v,"swap",9),back=key(argc,v,"back",9),tickfrom=key(argc,v,"tickfrom",0),tickto=key(argc,v,"tickto",9),free_=key(argc,v,"free",9),mark=key(argc,v,"mark",9); const int K=(int)key(argc,v,"slices",4),room=(int)key(argc,v,"room",0),ask=(int)key(argc,v,"ask",1);
    V=W; const int listen=!strcmp(who,"listen"),twin=listen||!strcmp(who,"twin"),copy=!strcmp(who,"copy"),lot=!strcmp(who,"lot"),perfect=!strcmp(who,"perfect"),list=!strcmp(who,"list"); int kn_[TOP+1],tr_[TOP+1]={0},lk=0,age=0,ll=0; for(int i=0;i<=TOP;i++) kn_[i]=-1; const uint64_t mate=2001+(seed-2001+17)%48; int learn=strcmp(who,"off")!=0,marked=0; double mk=0;
    born(&b,seed); box_born(&W,seed,room); if(twin||copy){ born(&c,mate); box_born(&V,copy?mate:seed,room); } Rng lr=rng(seed,77);
    { const double h=key(argc,v,"songs",0); if(h>0) songs(&b,seed,h); }
    const long END=(long)(hours*3600/.132); static double m1[400],c1[400]; double p[PN+16],p2[PN+16],a[LIMBS],s[E],s2[E]; const int P0=W.tick; int at=0,h,rat,kn,x,y,best=0,held=0,silent=0,changed=0,other=0; long moments=0,hard=0,rats=0,afterheld=0,sil=0,silhit[LIMBS]={0},sounds=0,lasthard=0,lastrat=0,quiet=0,longest=0; double mv=0; double lastdrive=0;
    for(long t=0;t<END;t++){
        if(!marked&&t>=mark*END){ marked=1; was=b; }
        if(!held&&t>=hold*END&&t<free_*END){ held=1; was=b; mv=0; } if(held==1&&t>=free_*END) held=2; if(learn&&t>=off*END) learn=0; if(!changed&&t>=change*END){ changed=1; Rng z=rng(seed,88); for(int i=0;i<W.n;i++) W.right[i]=(W.right[i]+1+(int)(u01(&z)*(LIMBS-1)))%LIMBS; }
        if(!silent&&t>=gone*END) silent=1; if(!other&&t>=swap*END){ other=1; Z=W; box_born(&W,seed,room+500); at=0; } if(other==1&&t>=back*END){ other=2; W=Z; W.at=W.timer=0; at=0; } W.tick=(t>=tickfrom*END&&t<tickto*END)?P0:0;
        tell(&b,p); for(int l=0;l<LIMBS;l++) a[l]=0;
        if(list){ if(lk==0&&kn_[0]<0&&age>0&&age%5==0) tr_[0]=(tr_[0]+1)%LIMBS; if(lk==0&&kn_[0]>=0&&age>200) kn_[0]=-1; ll=kn_[lk]>=0?kn_[lk]:tr_[lk]; a[ll]=1; age++; }
        else if(lot) a[(int)(u01(&lr)*LIMBS)]=1; else if(perfect){ if(W.at<W.n&&W.pend<0) a[W.right[W.at]]=1; } else if(twin||copy){ tell(&c,p2); act(&c,p2,a); box(&V,a,s2,&h,&x,&y); live(&c,p2,s2,a,1); } else act(&b,p,a);
        if(held==1) for(int l=0;l<LIMBS;l++) a[l]=0;
        int o=0; if(silent){ h=-1; double top=W.thr; for(int l=0;l<LIMBS;l++) if(fabs(a[l])>top){ top=fabs(a[l]); h=l; } for(int m=0;m<E;m++) s[m]=0; rat=kn=0; sil++; if(h>=0) silhit[h]++; } else o=box(&W,a,s,&h,&rat,&kn);
        if(listen) for(int l=0;l<LIMBS;l++) a[l]=0;                                              /* listen : the box is played by another birth, this one only hears */
        const int lived=live(&b,p,s,a,learn); moments+=lived; if(lived) quiet=0; else if(++quiet>longest) longest=quiet; hard+=h>=0; rats+=rat; if(t>=.75*END){ lasthard+=h>=0; lastrat+=rat; } if(held==1&&lived) afterheld++;
        if(list&&lived){ int j=-1; for(int i=0;i<=W.n&&j<0;i++){ double q=0; for(int m=0;m<E;m++) q+=(s[m]-W.note[i][m])*(s[m]-W.note[i][m]); if(q<1e-12) j=i; } if(j==0){ if(kn_[lk]>=0&&lk<W.n) kn_[lk]=-1; tr_[lk]=(tr_[lk]+1)%LIMBS; } else if(j>0) kn_[lk]=ll; if(j>=0){ lk=j; age=0; } }
        const int z=(int)(K*(double)t/END); if(o>0){ at=W.at; if(at>best) best=at; } if(o<0){ m1[z]+=at; c1[z]++; at=0; } if(held==1&&t+1>=free_*END) mv=moved(&b,&was);
    }
    if(held==1) mv=moved(&b,&was); if(marked) mk=moved(&b,&was);
    printf("%llu deepest %d moments %ld",(unsigned long long)seed,best,moments); for(int i=0;i<K;i++) printf(" d%d %.2f",i+1,c1[i]?m1[i]/c1[i]:0);
    if(W.rattle) printf(" rattle %.3f rattlelast %.3f",hard?rats/(double)hard:0,lasthard?lastrat/(double)lasthard:0);
    if(held) printf(" heldmoments %ld wiresmoved %.4g",afterheld,mv);
    if(marked) printf(" wiresmovedfree %.4g",mk);
    if(silent){ long mx=0,su=0; for(int l=0;l<LIMBS;l++){ su+=silhit[l]; if(silhit[l]>mx) mx=silhit[l]; } printf(" silhard %.1f silsame %.3f",su*60./(sil*.132),su?mx/(double)su:0); }                /* hard strokes a minute in the silent room, share of the commonest limb */
    if(ask&&!silent&&!list){ /* go on (learning off is NOT needed : questions are asked on copies) until the box has fallen back five times */
        double no=0,li=0,go=0; int ex=0; W.tick=0; for(long t=0;t<400000&&ex<5;t++){ tell(&b,p); for(int l=0;l<LIMBS;l++) a[l]=0; if(lot) a[(int)(u01(&lr)*LIMBS)]=1; else if(perfect){ if(W.at<W.n&&W.pend<0) a[W.right[W.at]]=1; } else if(twin||copy){ tell(&c,p2); act(&c,p2,a); box(&V,a,s2,&h,&x,&y); live(&c,p2,s2,a,0); } else act(&b,p,a); if(held==1) break; const int o=box(&W,a,s,&h,&rat,&kn); if(listen) for(int l=0;l<LIMBS;l++) a[l]=0; live(&b,p,s,a,0); if(o<0){ asked(&b,&W,&no,&li); go+=goes(&b,&W); ex++; } }
        if(ex) printf(" notes %.1f limbs %.1f goes %.1f",no/ex,li/ex,go/ex); }
    printf(" longestquiet_min %.1f\n",longest*.132/60); return 0;
}
