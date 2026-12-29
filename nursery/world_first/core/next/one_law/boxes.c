/* boxes HOURS SEED WHO [key=value ...] : SEVERAL BOXES IN ONE ROOM.  K boxes, each with n places, its own notes, its own right limbs and its own starting limb.  At rest the room waits, without limit, for any starting limb.
   Then that box sings on only if it is answered within T looks ; else, or at its end, the room drops back with one and the same note.  rest = looks a box must rest after it has been played to its end (0 = none).
   WHO : own | lot | perfect (starts the box it has played least, then plays it to its end) | copy (strokes of another birth in a room of its own)
   What is asked : of how many boxes, and how many places in all, does it know what comes ? */
#include "one.h"
#define KM 6
#define NM 24
typedef struct { int K,n,T,rest,start[KM],right[KM][NM+1],at,box,timer,tired[KM]; double note[KM][NM+1][EARS],zero[EARS],thr; } Room;
static void unit(double*v,uint64_t*r){ double q=0; for(int m=0;m<EARS;m++){ v[m]=normal(r); q+=v[m]*v[m]; } for(int m=0;m<EARS;m++) v[m]/=sqrt(q); }
static void room_born(Room*w,uint64_t seed,int K,int n,int T,int rest){ memset(w,0,sizeof*w); w->K=K; w->n=n; w->T=T; w->rest=rest; w->thr=.6; w->box=-1; uint64_t r[4]; seedr(r,seed^0xB0C5); int p[L]; for(int l=0;l<L;l++) p[l]=l; for(int l=L-1;l>0;l--){ int o=(int)(uni(r)*(l+1)),t=p[l]; p[l]=p[o]; p[o]=t; } unit(w->zero,r); for(int i=0;i<K;i++){ w->start[i]=p[i]; for(int j=0;j<=n;j++){ unit(w->note[i][j],r); w->right[i][j]=(int)(uni(r)*L); } } }
/* places of a box : 1..n ; right[i][j] = the limb that leads from place j to j+1 */
static int room(Room*w,const double*a,double*s){ int h=-1; double top=w->thr; for(int l=0;l<L;l++) if(fabs(a[l])>top){ top=fabs(a[l]); h=l; } for(int m=0;m<EARS;m++) s[m]=0; for(int i=0;i<w->K;i++) if(w->tired[i]) w->tired[i]--;
    if(w->box<0){ for(int i=0;i<w->K;i++) if(h==w->start[i]&&!w->tired[i]){ w->box=i; w->at=1; w->timer=0; memcpy(s,w->note[i][1],EARS*sizeof*s); return 1; } return 0; }
    if(w->at<w->n&&h==w->right[w->box][w->at]){ w->at++; w->timer=0; memcpy(s,w->note[w->box][w->at],EARS*sizeof*s); return 1; }
    if(++w->timer>=w->T){ if(w->at==w->n) w->tired[w->box]=w->rest; w->box=-1; w->at=w->timer=0; memcpy(s,w->zero,EARS*sizeof*s); return -1; } return 0; }
static Law k; static Body w; static One b,c; static Room W,V;
static double key(int n,char**v,const char*name,double d){ size_t z=strlen(name); for(int i=4;i<n;i++) if(!strncmp(v[i],name,z)&&v[i][z]=='=') d=atof(v[i]+z+1); return d; }
static void knows(const One*b0,const Room*W0,double*notes,double*limbs){
    for(int i=0;i<W0->K;i++){ static One e; e=*b0; double p[N],g,n,f[EARS],d[L],a[L];
        for(int j=0;j<W0->n;j++){ tell(&e,&k,&w,p,&g,&n,f,d); const int need=j?W0->right[i][j]:W0->start[i]; if(j){ double t=0,u[EARS],best=-9; int o0=-1; for(int m=0;m<EARS;m++) t+=f[m]*W0->zero[m]; for(int m=0;m<EARS;m++) u[m]=f[m]-t*W0->zero[m];
                for(int o=0;o<W0->K*W0->n;o++){ const double*q0=W0->note[o/W0->n][o%W0->n+1]; double q=0,y=0,x=0; for(int m=0;m<EARS;m++) q+=q0[m]*W0->zero[m]; for(int m=0;m<EARS;m++){ double z=q0[m]-q*W0->zero[m]; y+=z*z; x+=z*u[m]; } x/=sqrt(y+1e-300); if(x>best){ best=x; o0=o; } }
                notes[i]+=o0==i*W0->n+j; int l0=0; for(int l=1;l<L;l++) if(fabs(d[l])>fabs(d[l0])) l0=l; limbs[i]+=l0==need; }
            for(int l=0;l<L;l++) a[l]=l==need; live(&e,&k,&w,p,g,n,W0->note[i][j+1],a,0); } } }
int main(int argc,char**v)
{
    double hours=atof(v[1]); uint64_t seed=strtoull(v[2],0,10); const char*who=v[3]; k=LAW; w=BODY; int K=(int)key(argc,v,"K",4),nn=(int)key(argc,v,"n",8),T=(int)key(argc,v,"T",3),rest=(int)key(argc,v,"rest",0),learn=(int)key(argc,v,"learn",1);
    w.tremble=key(argc,v,"tremble",w.tremble); w.strong=key(argc,v,"strong",w.strong); pure=key(argc,v,"pure",pure);
    one_born(&b,seed,&k); room_born(&W,seed,K,nn,T,rest); const int copy=!strcmp(who,"copy"); if(copy){ one_born(&c,seed+1000,&k); room_born(&V,seed+1000,K,nn,T,rest); }
    uint64_t r[4]; seedr(r,seed^0x10770); const long END=(long)(hours*3600/.132); long plays[KM]={0},late[KM]={0},ends[KM]={0}; double p[N],g,n,f[EARS],d[L],a[L],s[EARS],nk[KM]={0},nl[KM]={0}; int ex=0,deep[KM]={0}; long three=0; static long heard[KM][NM+1];
    for(long t=0;t<END||(ex<5&&t<END+200000);t++){
        tell(&b,&k,&w,p,&g,&n,f,d); int l=-1;
        if(!strcmp(who,"own")) act(&b,&w,d,0,a);
        else if(copy){ double p2[N],g2,n2,f2[EARS],d2[L],s2[EARS]; tell(&c,&k,&w,p2,&g2,&n2,f2,d2); act(&c,&w,d2,0,a); room(&V,a,s2); live(&c,&k,&w,p2,g2,n2,s2,a,1); }
        else { for(int i=0;i<L;i++) a[i]=0; if(!strcmp(who,"lot")) l=(int)(uni(r)*L); else if(W.box<0){ int i0=-1; for(int i=0;i<K;i++) if(!W.tired[i]&&(i0<0||plays[i]<plays[i0])) i0=i; if(i0>=0) l=W.start[i0]; } else if(W.at<nn) l=W.right[W.box][W.at]; if(l>=0) a[l]=1; }
        const int box0=W.box,at0=W.at; const int o=room(&W,a,s); live(&b,&k,&w,p,g,n,s,a,t<END?learn:0);
        if(o>0&&t<END){ if(box0<0){ plays[W.box]++; if(t>=END/2) late[W.box]++; } heard[W.box][W.at]++; if(W.at>deep[W.box]) deep[W.box]=W.at; } if(o<0&&t<END&&at0==nn) ends[box0]++;
        if(o<0&&t>=END){ knows(&b,&W,nk,nl); ex++; }
    }
    double kn=0,kl=0,most=0,sum=0,kk=0; int half=0,ended=0; for(int i=0;i<K;i++){ nk[i]/=5; nl[i]/=5; kn+=nk[i]; kl+=nl[i]; half+=nk[i]>=.5*(nn-1); kk+=nl[i]>=.5*(nn-1); sum+=late[i]; if(late[i]>most) most=late[i]; ended+=ends[i]>=3; for(int j=1;j<=nn;j++) three+=heard[i][j]>=3; }
    printf("%llu notes %.1f limbs %.1f of %d heard3 %ld boxes_half_known %d boxes_limbs %g boxes_played_out %d share_of_the_commonest %.2f\n",(unsigned long long)seed,kn,kl,K*(nn-1),three,half,kk,ended,sum?most/sum:0); return 0;
}
