/* lock HOURS SEED WHO [key=value ...] : THE BOX THAT SINGS ON ONLY IF IT IS ANSWERED.
   It has n+1 places.  Each place has its own note (one look long) and its own right limb among six.  At place k it waits T looks for a hard stroke of the right limb ; then the note of place k+1 sounds.
   A wrong stroke is dumb.  If the right one does not come in time the box drops back by itself to its first note, and there it waits for as long as it takes.
   So what lies deep can be heard only by a hand that knows the way there.  Hand held : after at most one last note nothing ever sounds.
   WHO chooses the strokes (always the same law inside, it hears and feels whatever happens) :
     own | perfect | lot (one limb by lot, every look) | turn | same | stay (the last limb that was answered, else by lot) | table (a list : place -> limb that was answered there, else by lot) |
     copy (the strokes of another birth, living its own life in a box of its own) | twin (the strokes of another birth, living in the very same box)
   keys : n T thr tremble strong quick trust lam half learn clock hold(HELD from this share of the life on) off(learning off from this share on) change(new right limbs from this share on) thud(1: a wrong stroke sounds too) hiss echo */
#include "one.h"
#define TOP 64
typedef struct { int n,T,right[TOP+1],at,timer,thud; double note[TOP+1][EARS],wrong[L][EARS],thr,hiss; uint64_t r[4]; } Box;
static void unit(double*v,uint64_t*r){ double q=0; for(int m=0;m<EARS;m++){ v[m]=normal(r); q+=v[m]*v[m]; } for(int m=0;m<EARS;m++) v[m]/=sqrt(q); }
static void box_born(Box*w,uint64_t seed,int n,int T,double thr){ memset(w,0,sizeof*w); w->n=n; w->T=T; w->thr=thr; uint64_t r[4]; seedr(r,seed^0xB0C5); for(int i=0;i<=n;i++){ unit(w->note[i],r); w->right[i]=(int)(uni(r)*L); } for(int l=0;l<L;l++) unit(w->wrong[l],r); seedr(w->r,seed^0x4155); }
/* returns 1 if the box went on, -1 if it dropped back, 0 if nothing happened */
static int box(Box*w,const double*a,double*s,int*hit)
{
    int h=-1,back=0; double top=w->thr; for(int l=0;l<L;l++) if(fabs(a[l])>top){ top=fabs(a[l]); h=l; } *hit=h; for(int m=0;m<EARS;m++) s[m]=0;
    if(w->at<w->n&&h==w->right[w->at]){ w->at++; w->timer=0; memcpy(s,w->note[w->at],EARS*sizeof*s); back=1; }
    else { if(w->thud&&h>=0) memcpy(s,w->wrong[h],EARS*sizeof*s); if(w->at>0&&++w->timer>=w->T){ w->at=w->timer=0; memcpy(s,w->note[0],EARS*sizeof*s); back=-1; } }
    if(w->hiss>0) for(int m=0;m<EARS;m++) s[m]+=w->hiss*normal(w->r); return back;
}
static Law k; static Body w; static One b,c; static Box W,V;
static double key(int n,char**v,const char*name,double d){ size_t z=strlen(name); for(int i=4;i<n;i++) if(!strncmp(v[i],name,z)&&v[i][z]=='=') d=atof(v[i]+z+1); return d; }   /* the last one counts */
/* on a copy, learning off, from the look in which the box has just dropped back in its own life : the box's own way is played to it with right strokes ; after every place k = 0..n-1 : does it foretell the note of k+1 ?  (the note that drops back is taken out of the foretelling and of the notes ; the nearest of all n notes counts) ; is the right limb the one it is about to use ? */
static void knows(const One*b0,const Box*W0,int*notes,int*strict,int*limbs,int*firm)
{
    static One e; e=*b0; double p[N],g,n,f[EARS],d[L],a[L]={0}; const double*z=W0->note[0]; *notes=*strict=*limbs=*firm=0;
    for(int i=0;i<W0->n;i++){
        tell(&e,&k,&w,p,&g,&n,f,d); double t=0,u[EARS],best=-9; int j0=-1; for(int m=0;m<EARS;m++) t+=f[m]*z[m]; for(int m=0;m<EARS;m++) u[m]=f[m]-t*z[m];
        for(int j=1;j<=W0->n;j++){ double q=0,y=0,v=0; for(int m=0;m<EARS;m++) q+=W0->note[j][m]*z[m]; for(int m=0;m<EARS;m++){ double o=W0->note[j][m]-q*z[m]; y+=o*o; v+=o*u[m]; } v/=sqrt(y+1e-300); if(v>best){ best=v; j0=j; } }
        double miss=0; for(int m=0;m<EARS;m++) miss+=(f[m]-W0->note[i+1][m])*(f[m]-W0->note[i+1][m]); *notes+=j0==i+1; *strict+=miss<.25;
        int l0=0; for(int l=1;l<L;l++) if(fabs(d[l])>fabs(d[l0])) l0=l; *limbs+=l0==W0->right[i]; *firm+=l0==W0->right[i]&&fabs(d[l0])>W0->thr;
        for(int l=0;l<L;l++) a[l]=l==W0->right[i]; live(&e,&k,&w,p,g,n,W0->note[i+1],a,0);
    }
}
/* on a copy, learning off, its own hand : how deep does it go, middle of 25 rounds */
static double goes(const One*b0,const Box*W0)
{
    static One e; static Box V0; e=*b0; V0=*W0; int deep[25],r=0,hit; double p[N],g,n,f[EARS],d[L],a[L],s[EARS]; int at=0;
    for(long t=0;t<200000&&r<25;t++){ tell(&e,&k,&w,p,&g,&n,f,d); act(&e,&w,d,0,a); int o=box(&V0,a,s,&hit); live(&e,&k,&w,p,g,n,s,a,0); if(o>0) at=V0.at; if(o<0){ deep[r++]=at; at=0; } }
    if(!r) return 0; for(int i=0;i<r;i++) for(int j=i+1;j<r;j++) if(deep[j]<deep[i]){ int t=deep[i]; deep[i]=deep[j]; deep[j]=t; } return r%2?deep[r/2]:.5*(deep[r/2-1]+deep[r/2]);
}
int main(int argc,char**v)
{
    double hours=atof(v[1]); uint64_t seed=strtoull(v[2],0,10); const char*who=v[3]; k=LAW; w=BODY; k.trust=0;
    #define KEY(x) key(argc,v,#x,x)
    int nn=(int)key(argc,v,"n",24),T=(int)key(argc,v,"T",3),learn0=(int)key(argc,v,"learn",1); double thr=key(argc,v,"thr",.6),hold=key(argc,v,"hold",2),off=key(argc,v,"off",2),change=key(argc,v,"change",2),swing=key(argc,v,"swing",1);
    w.tremble=key(argc,v,"tremble",w.tremble); w.strong=key(argc,v,"strong",w.strong); w.whisper=key(argc,v,"whisper",w.whisper); w.clock=(int)key(argc,v,"clock",0); w.feel=key(argc,v,"feel",w.feel); w.skin=key(argc,v,"skin",0); pure=key(argc,v,"pure",pure); late_limit=(int)key(argc,v,"late",0); plain_birth=(int)key(argc,v,"plain",0); k.spark=key(argc,v,"spark",k.spark); governor=(int)key(argc,v,"governor",governor); rest=key(argc,v,"rest",rest); w.kick=(int)key(argc,v,"kick",w.kick); k.quick=key(argc,v,"quick",k.quick); k.trust=key(argc,v,"trust",k.trust); k.lam=key(argc,v,"lam",k.lam); k.half=key(argc,v,"half",k.half);
    one_born(&b,seed,&k); box_born(&W,seed,nn,T,thr); W.thud=(int)key(argc,v,"thud",0); W.hiss=key(argc,v,"hiss",0);
    const int copy=!strcmp(who,"copy"),twin=!strcmp(who,"twin"); if(copy||twin){ one_born(&c,seed+1000,&k); box_born(&V,copy?seed+1000:seed,nn,T,thr); V.thud=W.thud; }
    uint64_t r[4]; seedr(r,seed^0x10770); int table[TOP+1],last=-1; for(int i=0;i<=TOP;i++) table[i]=-1;
    const long END=(long)(hours*3600/.132); long heard[TOP+1]={0},looks=0,rounds=0; int best=0,at=0,deep4[4]={0}; double p[N],g,n,f[EARS],d[L],a[L],s[EARS],moved=0,mean4[4]={0},cnt4[4]={0}; static double W1[N][N]; double moved0=0; long quiet=0,longest=0,stuck=0; int held=0,learn=learn0,hit=-1; long after=0; static double tr[TOP+1][9]; double nk=0,ns=0,nl=0,nf=0,ng=0; int ex=0;
    for(long t=0;t<END||(!held&&ex<5&&t<END+200000);t++){
        if(!held&&t>=hold*END){ held=1; memcpy(W1,b.l.W,sizeof W1); } if(learn&&t>=off*END) learn=0; if(change<1&&t>=change*END){ change=2; uint64_t z[4]; seedr(z,seed^0xC4A6E); for(int i=0;i<nn;i++) W.right[i]=(W.right[i]+1+(int)(uni(z)*(L-1)))%L; }
        tell(&b,&k,&w,p,&g,&n,f,d); const int k0=W.at;
        if(!strcmp(who,"own")) act(&b,&w,d,held?HELD:0,a);
        else { for(int l=0;l<L;l++) a[l]=0; int l=-1;
            if(!strcmp(who,"shaky")){ double d0[L]={0}; if(k0<nn) d0[W.right[k0]]=swing; act(&b,&w,d0,held?HELD:0,a); } else if(!strcmp(who,"perfect")) l=k0<nn?W.right[k0]:-1; else if(!strcmp(who,"lot")) l=(int)(uni(r)*L); else if(!strcmp(who,"turn")) l=t%L; else if(!strcmp(who,"same")) l=W.right[0]; else if(!strcmp(who,"stay")) l=last>=0?last:(int)(uni(r)*L); else if(!strcmp(who,"table")) l=table[k0]>=0?table[k0]:(int)(uni(r)*L);
            else if(copy||twin){ double p2[N],g2,n2,f2[EARS],d2[L],s2[EARS]; int h2; tell(&c,&k,&w,p2,&g2,&n2,f2,d2); act(&c,&w,d2,0,a); box(&V,a,s2,&h2); live(&c,&k,&w,p2,g2,n2,s2,a,1); }
            if(l>=0) a[l]=swing; if(held) for(int l2=0;l2<L;l2++) a[l2]=0; }
        if(t>=.75*END&&t<END){ double*q=tr[k0]; if(W.timer==0||k0==0&&at==0){ if(k0>0||W.timer==0){ q[0]++; int r0=k0<nn?W.right[k0]:0,bw=-1; for(int l=0;l<L;l++) if(l!=r0&&(bw<0||fabs(d[l])>fabs(d[bw]))) bw=l; q[2]+=fabs(d[r0]); q[3]+=fabs(d[bw]); q[4]+=k0>0&&bw==W.right[k0-1]; for(int m=0;m<EARS;m++){ q[7]+=f[m]*W.note[0][m]; if(k0<nn) q[8]+=f[m]*W.note[k0+1][m]; } } } }
        const int o=box(&W,a,s,&hit); if(t>=.75*END&&t<END){ double*q=tr[k0]; q[6]++; q[5]+=hit>=0&&(k0>=nn||hit!=W.right[k0]); q[1]+=o>0; } if(o>0){ table[k0]=hit; last=hit; } else if(hit>=0) last=-1;
        const int y=live(&b,&k,&w,p,g,n,s,a,t<END?learn:0); if(y) quiet=0; else if(++quiet>longest&&t<END) longest=quiet; if(t<END&&!held&&quiet==2273) stuck++; looks+=y&&t<END; if(held&&y){ after++; for(int i=0;i<N*N;i++) moved0+=fabs(b.l.W[0][i]-W1[0][i]); memcpy(W1,b.l.W,sizeof W1); }
        if(o>0&&t<END){ at=W.at; heard[at]++; if(at>best) best=at; const int q=(int)(4*t/END); if(at>deep4[q]) deep4[q]=at; } if(o<0&&t<END){ const int q=(int)(4*t/END); mean4[q]+=at; cnt4[q]++; rounds++; at=0; }
        if(o<0&&t>=END){ int i1,i2,i3,i4; knows(&b,&W,&i1,&i2,&i3,&i4); nk+=i1/5.; ns+=i2/5.; nl+=i3/5.; nf+=i4/5.; ng+=goes(&b,&W)/5; ex++; }                /* five exams, each from the end of a round of its own life */
    }
    if(held){ for(int i=0;i<N*N;i++) moved+=fabs(b.l.W[0][i]-W1[0][i]); }
    if(key(argc,v,"trace",0)) for(int i=0;i<=nn;i++) if(tr[i][0]) printf("  place %2d visits %5.0f went on %.3f | drive of the right limb %.2f, strongest wrong %.2f (its limb is the right one of the place before in %.2f) | wrong stroke per look %.3f | drive for falling back: foretells the first note %.2f, the next %.2f\n",i,tr[i][0],tr[i][1]/tr[i][0],tr[i][2]/tr[i][0],tr[i][3]/tr[i][0],tr[i][4]/tr[i][0],tr[i][5]/tr[i][6],tr[i][7]/tr[i][0],tr[i][8]/tr[i][0]);
    int three=0; for(int i=1;i<=nn;i++) three+=heard[i]>=3;
    printf("%llu knows %.1f strict %.1f limbs %.1f firm %.1f goes %.1f deepest %d heard3 %d rounds %ld looks %ld",(unsigned long long)seed,nk,ns,nl,nf,ng,best,three,rounds,looks); for(int q=0;q<4;q++) printf(" d%d %.2f",q+1,cnt4[q]?mean4[q]/cnt4[q]:0); if(hold<=1) printf(" looks_after_the_cut %ld wires_moved_in_them %.3g wires_moved_after %g",after,moved0,moved); printf(" longest_quiet_min %.1f quiets_of_5min %ld\n",longest*.132/60,stuck); return 0;
}
