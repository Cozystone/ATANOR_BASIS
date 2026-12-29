/* two HOURS SEED WHO [key=value ...] : a room where there IS something to choose : several boxes stand side by side.  The law is not touched.
   At rest the room waits without limit ; every box has its own starting limb ; a hard stroke of it sounds the box's first note.  From there that box goes on only if it is answered (T ticks, right limb) ; else, or at its end, everything falls back with one and the same note.
   K boxes, places n0 n1 ... (default all n=8).  dull=1 : box 0 has one single note and nothing behind it, all the others n places : is the one with something behind it preferred ?
   WHO : own | off | lot | deep (always the last box, right strokes) | even (the box played least, right strokes) | copy (strokes of another birth in a room of its own) | twin (strokes of another birth in the same room)
   printed : share of the starts that went to box 0..K-1 in the last quarter of the life ; places passed ; for every box how many of its limbs and notes are known at the end (asked on a copy) */
#include "law.h"
#define KM 6
#define NM 32
typedef struct { int K,T,n[KM],start[KM],right[KM][NM+1],box,at,timer; double thr,note[KM][NM+1][E],zero[E]; } Room;
static void unit(double*v,Rng*r){ double q=0; for(int m=0;m<E;m++){ v[m]=gauss(r); q+=v[m]*v[m]; } for(int m=0;m<E;m++) v[m]/=sqrt(q); }
static void room_born(Room*w,uint64_t seed,int K,int n,int T,int dull){ memset(w,0,sizeof*w); w->K=K; w->T=T; w->thr=.6; w->box=-1; Rng r=rng(seed,3000); int p[LIMBS]; for(int l=0;l<LIMBS;l++) p[l]=l; for(int l=LIMBS-1;l>0;l--){ int o=(int)(u01(&r)*(l+1)),t=p[l]; p[l]=p[o]; p[o]=t; } unit(w->zero,&r);
    for(int i=0;i<K;i++){ w->start[i]=p[i]; w->n[i]=(dull&&i==0)?1:n; for(int j=0;j<=NM;j++){ unit(w->note[i][j],&r); w->right[i][j]=(int)(u01(&r)*LIMBS); } } }
static int hardest(const Room*w,const double*a){ int h=-1; double top=w->thr; for(int l=0;l<LIMBS;l++) if(fabs(a[l])>top){ top=fabs(a[l]); h=l; } return h; }
/* 2 a box was started, 1 it went on, -1 everything fell back, 0 nothing.  note[i][1] is the first note of box i, right[i][j] leads from its note j to j+1 */
static int room(Room*w,const double*a,double*s){ const int h=hardest(w,a); for(int m=0;m<E;m++) s[m]=0;
    if(w->box<0){ for(int i=0;i<w->K;i++) if(h==w->start[i]){ w->box=i; w->at=1; w->timer=0; memcpy(s,w->note[i][1],E*sizeof*s); return 2; } return 0; }
    if(w->at<w->n[w->box]&&h==w->right[w->box][w->at]){ w->at++; w->timer=0; memcpy(s,w->note[w->box][w->at],E*sizeof*s); return 1; }
    if(++w->timer>=w->T){ w->box=-1; w->at=w->timer=0; memcpy(s,w->zero,E*sizeof*s); return -1; } return 0; }
static Being b,c; static Room W,V;
static double key(int n,char**v,const char*name,double d){ size_t z=strlen(name); for(int i=4;i<n;i++) if(!strncmp(v[i],name,z)&&v[i][z]=='=') d=atof(v[i]+z+1); return d; }
int main(int argc,char**v)
{
    const double hours=atof(v[1]); const uint64_t seed=strtoull(v[2],0,10); const char*who=v[3]; const int K=(int)key(argc,v,"K",2),n=(int)key(argc,v,"n",8),T=(int)key(argc,v,"T",3),dull=(int)key(argc,v,"dull",0);
    GAIN=key(argc,v,"gain",GAIN); STRONG=key(argc,v,"strong",STRONG); TREMBLE=key(argc,v,"tremble",TREMBLE);
    const uint64_t mate=2001+(seed-2001+17)%48; const int copy=!strcmp(who,"copy"),twin=!strcmp(who,"twin"),lot=!strcmp(who,"lot"),deep=!strcmp(who,"deep"),even=!strcmp(who,"even"),learn=strcmp(who,"off")!=0;
    born(&b,seed); room_born(&W,seed,K,n,T,dull); if(copy||twin){ born(&c,mate); room_born(&V,copy?mate:seed,K,n,T,dull); } Rng lr=rng(seed,77);
    const long END=(long)(hours*3600/.132); long st[4][KM]={{0}},pl[KM]={0},passed=0,moments=0,turns=0,same=0; int last=-1; double p[PN+16],p2[PN+16],a[LIMBS],s[E],s2[E]; char tail[33]={0}; int tl=0;
    for(long t=0;t<END||(W.box>=0||t==END)&&t<END+100000;t++){ const int le=learn&&t<END;
        tell(&b,p); for(int l=0;l<LIMBS;l++) a[l]=0;
        if(lot) a[(int)(u01(&lr)*LIMBS)]=1; else if(deep||even){ if(W.box<0){ int i0=K-1; if(even){ i0=0; for(int i=1;i<K;i++) if(pl[i]<pl[i0]) i0=i; } a[W.start[i0]]=1; } else if(W.at<W.n[W.box]) a[W.right[W.box][W.at]]=1; }
        else if(copy||twin){ tell(&c,p2); act(&c,p2,a); room(&V,a,s2); live(&c,p2,s2,a,1); } else act(&b,p,a);
        const int o=room(&W,a,s); moments+=live(&b,p,s,a,le); if(t<END&&o==2){ const int z=(int)(4*(double)t/END); st[z][W.box]++; pl[W.box]++; if(z==3&&last>=0){ turns++; same+=W.box==last; } last=W.box; if(tl<32) tail[tl++]='A'+W.box; else { memmove(tail,tail+1,31); tail[31]='A'+W.box; } } passed+=o>0; }
    printf("%llu moments %ld passed %ld",(unsigned long long)seed,moments,passed);
    for(int z=0;z<4;z+=3){ long su=0,mx=0; for(int i=0;i<K;i++){ su+=st[z][i]; if(st[z][i]>mx) mx=st[z][i]; } printf(" common%d %.3f",z+1,su?mx/(double)su:0); int some=0; for(int i=0;i<K;i++) some+=su&&st[z][i]>=.05*su; printf(" boxes%d %d",z+1,some); }
    long su=0; for(int i=0;i<K;i++) su+=st[3][i]; for(int i=0;i<K;i++) printf(" share%c %.3f",'A'+i,su?st[3][i]/(double)su:0); printf(" again %.3f",turns?same/(double)turns:0);
    /* asked : every box is played to a copy with the right strokes */
    double all=0,alln=0; int tot=0; for(int i=0;i<K;i++){ static Being e; e=b; double li=0,no=0,x[LIMBS];
        for(int j=0;j<W.n[i];j++){ tell(&e,p); const int need=j?W.right[i][j]:W.start[i]; if(j){ int l0=0; for(int l=1;l<LIMBS;l++) if(fabs(DRIVE(p,l))>fabs(DRIVE(p,l0))) l0=l; li+=l0==need; tot++; double t=0,u[E],best=-9; int o0=-1; for(int m=0;m<E;m++) t+=EAR(p,m)*W.zero[m]; for(int m=0;m<E;m++) u[m]=EAR(p,m)-t*W.zero[m];
                for(int q=0;q<K;q++) for(int o=1;o<=W.n[q];o++){ const double*k0=W.note[q][o]; double g=0,y=0,z=0; for(int m=0;m<E;m++) g+=k0[m]*W.zero[m]; for(int m=0;m<E;m++){ double d=k0[m]-g*W.zero[m]; y+=d*d; z+=d*u[m]; } z/=sqrt(y+1e-300); if(z>best){ best=z; o0=q*100+o; } } no+=o0==i*100+j+1; }
            for(int l=0;l<LIMBS;l++) x[l]=l==need; live(&e,p,W.note[i][j+1],x,0); } printf(" limbs%c %.0f",'A'+i,li); all+=li; alln+=no; }
    printf(" limbs %.0f notes %.0f of %d tail %s\n",all,alln,tot,tl?tail:"-"); return 0;
}
