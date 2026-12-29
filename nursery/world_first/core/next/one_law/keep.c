/* shaft HOURS SEED WHO [key=value ...] : the one shaft (shaft.h) in THE BOX THAT SINGS ON ONLY IF IT IS ANSWERED.
   The box has n+1 places (24+1).  Each place has a note of its own, one look long, and a right limb of its own among six.  At place k it waits T looks (3) for a hard stroke (beyond .6) of the right limb ; then the note of place k+1 sounds.
   Only the hardest stroke of a look counts.  A wrong stroke is dumb.  If the right one does not come in time the box drops back by itself with its first note, and there it waits for as long as it takes.
   WHO strikes : own | perfect | shaky (perfect, but with the same trembling limbs) | lot (one limb by lot) | turn | same | stay (the last limb that was answered, else by lot) | table (a list : place -> the limb that was answered there, else by lot)
                 copy (the strokes of another birth that lives in a box of its own) | twin (the strokes of another birth that lives in the very same box) | listen (the same as twin, but it only hears : its own limbs are still)
   keys : n T thr hold(the hand is held from this share of the life on) off(learning off from this share on) change(new right limbs from this share on) thud(1 : wrong strokes sound too) hiss
          swap(from this share on another box) back(from this share on the first box again) then(hours of its own hand, learning, after the life) slices room(another number = other boxes for the same births) + the five constants of the body */
#ifndef LAW
#define LAW "shaft.h"
#endif
#include LAW
#define TOP 64
typedef struct { int n,T,right[TOP+1],at,timer,thud; double note[TOP+1][EARS],wrong[L][EARS],thr,hiss; uint64_t r[4]; } Box;
static void unit(double*v,uint64_t*r){ double q=0; for(int m=0;m<EARS;m++){ v[m]=normal(r); q+=v[m]*v[m]; } for(int m=0;m<EARS;m++) v[m]/=sqrt(q); }
static uint64_t salt=0;                                                                             /* another number here = other boxes for the same births (key room) */
static void box_born(Box*w,uint64_t seed,int n,int T,double thr){ memset(w,0,sizeof*w); w->n=n; w->T=T; w->thr=thr; uint64_t r[4]; seedr(r,seed^0xB0C5^(salt<<32)); for(int i=0;i<=n;i++){ unit(w->note[i],r); w->right[i]=(int)(uni(r)*L); } for(int l=0;l<L;l++) unit(w->wrong[l],r); seedr(w->r,seed^0x4155); }
/* 1 = the box went on, -1 = it dropped back, 0 = nothing */
static int box(Box*w,const double*a,double*s,int*hit)
{
    int h=-1,o=0; double top=w->thr; for(int l=0;l<L;l++) if(fabs(a[l])>top){ top=fabs(a[l]); h=l; } *hit=h; for(int m=0;m<EARS;m++) s[m]=0;
    if(w->at<w->n&&h==w->right[w->at]){ w->at++; w->timer=0; memcpy(s,w->note[w->at],EARS*sizeof*s); o=1; }
    else { if(w->thud&&h>=0) memcpy(s,w->wrong[h],EARS*sizeof*s); if(w->at>0&&++w->timer>=w->T){ w->at=w->timer=0; memcpy(s,w->note[0],EARS*sizeof*s); o=-1; } }
    if(w->hiss>0) for(int m=0;m<EARS;m++) s[m]+=w->hiss*normal(w->r); return o;
}
#ifndef LAWKEYS
#define LAWKEYS
#endif
static Being b,c; static Box W,V,Z;
static double key(int n,char**v,const char*name,double d){ size_t z=strlen(name); for(int i=4;i<n;i++) if(!strncmp(v[i],name,z)&&v[i][z]=='=') d=atof(v[i]+z+1); return d; }
/* Asked on a copy, learning off, right after the box has dropped back in its own life.  The box is played to it with the right strokes ; after every place : is the note it foretells the right one of the n (the falling-back note taken out of both) ?  is the limb it is about to use the right one ? */
static void knows(const Being*b0,const Box*W0,double*q)
{
    static Being e; e=*b0; double p[N],f[EARS],d[L],a[L]={0}; const double*z=W0->note[0]; const double thr=W0->thr;
    for(int i=0;i<W0->n;i++){
        foretell(&e,p,f,d); double t=0,u[EARS],best=-9,miss=0; int j0=-1,l0=0; for(int m=0;m<EARS;m++) t+=f[m]*z[m]; for(int m=0;m<EARS;m++) u[m]=f[m]-t*z[m];
        for(int j=1;j<=W0->n;j++){ double g=0,y=0,v=0; for(int m=0;m<EARS;m++) g+=W0->note[j][m]*z[m]; for(int m=0;m<EARS;m++){ double o=W0->note[j][m]-g*z[m]; y+=o*o; v+=o*u[m]; } v/=sqrt(y+1e-300); if(v>best){ best=v; j0=j; } }
        for(int m=0;m<EARS;m++) miss+=(f[m]-W0->note[i+1][m])*(f[m]-W0->note[i+1][m]); for(int l=1;l<L;l++) if(fabs(d[l])>fabs(d[l0])) l0=l;
        q[0]+=(j0==i+1)/5.; q[1]+=(miss<.25)/5.; q[2]+=(l0==W0->right[i])/5.; q[3]+=(l0==W0->right[i]&&fabs(d[l0])>thr)/5.;
        for(int l=0;l<L;l++) a[l]=l==W0->right[i]; live(&e,p,W0->note[i+1],a,0);
    }
}
/* on a copy, learning off, by its own hand : how deep does it go ?  the first round, and the middle of 25 rounds */
static void goes(const Being*b0,const Box*W0,double*q)
{
    static Being e; static Box V0; e=*b0; V0=*W0; int deep[25],r=0,hit,at=0; double p[N],f[EARS],d[L],a[L],s[EARS];
    for(long t=0;t<200000&&r<25;t++){ foretell(&e,p,f,d); act(&e,d,a); int o=box(&V0,a,s,&hit); live(&e,p,s,a,0); if(o>0) at=V0.at; if(o<0){ deep[r++]=at; at=0; } }
    if(!r) return; q[5]+=deep[0]/5.; for(int i=0;i<r;i++) for(int j=i+1;j<r;j++) if(deep[j]<deep[i]){ int t=deep[i]; deep[i]=deep[j]; deep[j]=t; } q[4]+=(r%2?deep[r/2]:.5*(deep[r/2-1]+deep[r/2]))/5;
}
/* other people's songs : three tones each (as in the year), a new one every three minutes */
static double tone[3],cs[3][EARS],sn[3][EARS]; static long since=0; static uint64_t sr[4]; static double te=0,ts=0,ue=0,us=0;
static void sing(long t,double*s){ if((t-since)%1364==0){ double p=0; for(int j=0;j<3;j++){ tone[j]=6.283185307179586*exp(log(1/24.)+uni(sr)*(log(1/5.)-log(1/24.))); for(int m=0;m<EARS;m++){ cs[j][m]=normal(sr); sn[j][m]=normal(sr); p+=cs[j][m]*cs[j][m]+sn[j][m]*sn[j][m]; } } p=1/sqrt(p/2); for(int j=0;j<3;j++) for(int m=0;m<EARS;m++){ cs[j][m]*=p; sn[j][m]*=p; } }
    for(int m=0;m<EARS;m++) s[m]=0; for(int j=0;j<3;j++){ double a=cos(tone[j]*t),b=sin(tone[j]*t); for(int m=0;m<EARS;m++) s[m]+=cs[j][m]*a+sn[j][m]*b; } }
int main(int argc,char**v)
{
    const double hours=atof(v[1]); const uint64_t seed=strtoull(v[2],0,10); const char*who=v[3];
    B.gain=key(argc,v,"gain",B.gain); B.feel=key(argc,v,"feel",B.feel); B.strong=key(argc,v,"strong",B.strong); B.tremble=key(argc,v,"tremble",B.tremble); B.whisper=key(argc,v,"whisper",B.whisper);
    const int n=(int)key(argc,v,"n",24),T=(int)key(argc,v,"T",3); int learn=(int)key(argc,v,"learn",1); const double thr=key(argc,v,"thr",.6),hold=key(argc,v,"hold",9),off=key(argc,v,"off",9),swap=key(argc,v,"swap",9),back=key(argc,v,"back",9),then=key(argc,v,"then",0); double change=key(argc,v,"change",9);
    const int songs=(int)key(argc,v,"songs",0); seedr(sr,seed^0x50F6); LAWKEYS int S=(int)key(argc,v,"slices",4); if(S>96) S=96;
    salt=(uint64_t)key(argc,v,"room",0); const uint64_t mate=2001+(seed-2001+17)%48;                  /* the other birth, for copy, twin and listen, is a practice birth too */
    born(&b,seed); box_born(&W,seed,n,T,thr); W.thud=(int)key(argc,v,"thud",0); W.hiss=key(argc,v,"hiss",0); Z=W; int other=0;
    const int copy=!strcmp(who,"copy"),twin=!strcmp(who,"twin"),own=!strcmp(who,"own"),shaky=!strcmp(who,"shaky"),listen=!strcmp(who,"listen"); if(copy||twin||listen){ born(&c,mate); box_born(&V,copy?mate:seed,n,T,thr); V.thud=W.thud; }
    uint64_t r[4]; seedr(r,seed^0x10770); int table[TOP+1],last=-1; for(int i=0;i<=TOP;i++) table[i]=-1;
    const long END=(long)(hours*3600/.132); long heard[TOP+1]={0},looks=0,quiet=0,longest=0,after=0; int best=0,at=0,held=0,hit=-1,ex=0; double p[N],f[EARS],d[L],a[L],s[EARS],m1[96]={0},c1[96]={0},q[6]={0},m0=0,m2=0,al=0,ac=0; static double W1[N][N];
    for(long t=0;t<END||(!held&&ex<5&&t<END+200000);t++){
        if(!held&&t>=hold*END){ held=1; memcpy(W1,b.W,sizeof W1); } if(learn&&t>=off*END) learn=0;
        if(change<1&&t>=change*END){ change=9; uint64_t z[4]; seedr(z,seed^0xC4A6E); for(int i=0;i<n;i++) W.right[i]=(W.right[i]+1+(int)(uni(z)*(L-1)))%L; }
        if(!other&&t>=swap*END&&t<back*END){ other=1; Z=W; since=t; salt+=77; box_born(&W,seed,n,T,thr); salt-=77; at=0; } if(other&&t>=back*END){ other=0; W=Z; W.at=W.timer=0; at=0; }
        foretell(&b,p,f,d); const int k0=W.at; int l=-1; for(int i=0;i<L;i++) a[i]=0;
        if(own) act(&b,d,a); else if(shaky){ double d0[L]={0}; if(k0<n) d0[W.right[k0]]=1; act(&b,d0,a); }
        else if(copy||twin||listen){ double p2[N],f2[EARS],d2[L],s2[EARS]; int h2; foretell(&c,p2,f2,d2); act(&c,d2,a); box(&V,a,s2,&h2); live(&c,p2,s2,a,1); }
        else { if(!strcmp(who,"perfect")) l=k0<n?W.right[k0]:-1; else if(!strcmp(who,"lot")) l=(int)(uni(r)*L); else if(!strcmp(who,"turn")) l=t%L; else if(!strcmp(who,"same")) l=W.right[0]; else if(!strcmp(who,"stay")) l=last>=0?last:(int)(uni(r)*L); else if(!strcmp(who,"table")) l=table[k0]>=0?table[k0]:(int)(uni(r)*L); if(l>=0) a[l]=1; }
        if(held) for(int i=0;i<L;i++) a[i]=0;
        int o=0; if(other&&songs){ sing(t,s); hit=-1; { double e2=0,s2=0; for(int m=0;m<EARS;m++){ e2+=(s[m]-f[m])*(s[m]-f[m]); s2+=s[m]*s[m]; } const long u=(t-since)%1364; if(u>=1137){ te+=e2; ts+=s2; } if(u<227){ ue+=e2; us+=s2; } } } else o=box(&W,a,s,&hit); if(listen) for(int i=0;i<L;i++) a[i]=0; const int y=live(&b,p,s,a,t<END?learn:0); if(o>0){ table[k0]=hit; last=hit; } else if(hit>=0) last=-1;
        if(t<END){ looks+=y; if(y) quiet=0; else if(++quiet>longest) longest=quiet; const int z=(int)(S*t/END); if(o>0){ at=W.at; heard[at]++; if(at>best) best=at; } if(o<0){ m1[z]+=at; c1[z]++; at=0; } }
        if(held&&y){ after++; for(int i=0;i<N*N;i++) m0+=fabs(b.W[0][i]-W1[0][i]); memcpy(W1,b.W,sizeof W1); }
        if(o<0&&t>=END){ knows(&b,&W,q); goes(&b,&W,q); ex++; }                                    /* five times asked, each time from the end of a round of its own life */
    }
    if(held) for(int i=0;i<N*N;i++) m2+=fabs(b.W[0][i]-W1[0][i]);
    if(then>0){ const long E2=(long)(then*3600/.132); at=0; for(long t=0;t<E2;t++){ foretell(&b,p,f,d); act(&b,d,a); const int o=box(&W,a,s,&hit); live(&b,p,s,a,1); if(o>0) at=W.at; if(o<0){ al+=at; ac++; at=0; } } }
    int three=0; for(int i=1;i<=n;i++) three+=heard[i]>=3;
    printf("%llu knows %.1f strict %.1f limbs %.1f firm %.1f goes %.1f first %.1f deepest %d heard3 %d looks %ld",(unsigned long long)seed,q[0],q[1],q[2],q[3],q[4],q[5],best,three,looks); for(int i=0;i<S;i++) printf(" d%d %.2f",i+1,c1[i]?m1[i]/c1[i]:0);
    if(hold<=1) printf(" looks_after_the_cut %ld wires_moved_in_them %.3g wires_moved_after %g",after,m0,m2); if(then>0) printf(" alone %.2f",ac?al/ac:0); if(songs) printf(" song_error_first_30s %.3f song_error_last_30s %.3f",ue/us,te/ts); printf(" longest_quiet_min %.1f\n",longest*.132/60); return 0;
}
