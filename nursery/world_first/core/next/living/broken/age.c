/* age SEED DAYS NEW OLD NOISES TRICK RENEWmin [WAY] : does the choosing live as long as the being?  The drawing's 12-hour life (day.c: every RENEW minutes the tune longest on the shelf goes and a brand-new one comes), lived on for DAYS, nothing else changed.
   WAY 0 own hand ; 1 lottery ; 2 always the newest tune (told) ; 3 in turn
   printed for each stretch of life (first 12 h, then day by day): share of the time at the newest tune, at the other tunes, at the unknowable toys, quiet ; stays ; mean hold at the newest / other tunes / unknowable ; how well a tune has settled after exactly one renewal on the shelf (after1), after two ; what it knows now of all tunes on the shelf (W, allnow ; S, allset), level, teeth */
#define main shelf_main
#include "shelf_theirs.c"
#undef main
static double teeth(const Life*x){ double e=0,z=0; for(int m=0;m<M;m++) for(int t=0;t<LAGS;t++) for(int l=0;l<L;l++){ double b=t==x->W.late?x->W.B[m][l]:0; e+=pow(x->b.D[m][t*L+l]-b,2); z+=b*b; } return sqrt(e/z); }
int main(int argc,char**v)
{
    uint64_t seed=strtoull(v[1],0,10); double days=atof(v[2]); NEW=atoi(v[3]); OLD=atoi(v[4]); int noises=atoi(v[5]); TRICK=atoi(v[6]); double renew=atof(v[7]); int way=argc>8?atoi(v[8]):0; KN=NEW+OLD; K=KN+noises; KEEP=.0125; H0=152; THR=.1; k=LAW; w=HAND; seedr(dq,77); static Life X; grow(&X,seed,1,0,30); limbs(&X.W);
    const long T=(long)(days*86400/.132),R=(long)(renew*60/.132),half=(long)(43200/.132),day=(long)(86400/.132); uint64_t rz[4],rl[4]; seedr(rz,seed^0xD0D0^SALT); seedr(rl,seed^0x777^SALT); int age[KM]; for(int i=0;i<KN;i++) age[i]=i; int stamp=KN,newest=KN-1,on=-1,c=0,n=0,left=0,len=0; double wind=0; long tt[4]={0},span=0,st[3]={0},ln[3]={0},next=half; double a1=0,a2=0; int n1=0,n2=0; double d=.5;
    for(long t=0;t<T;t++){ double u[M]={0};
        if(t&&t%R==0){ for(int i=0;i<KN;i++){ if(age[i]==stamp-1&&stamp-1>=KN){ a1+=inside(&X.b,&X.box[i],1); n1++; } if(age[i]==stamp-2&&stamp-2>=KN){ a2+=inside(&X.b,&X.box[i],1); n2++; } } int old=0; for(int i=0;i<KN;i++) if(age[i]<age[old]) old=i; X.box[old]=fresh(rz); X.ph[old]=1e4*uni(rz); age[old]=stamp++; newest=old; if(on==old&&way==0) on=-1; }
        if(way==0){ if(on>=0) play(&X,on,u); look(&X.b,&k,&w,&X.W,on>=0?u:0,OK,1,h,o,f,a);
            if(on>=0){ const int z=on>=KN?2:on==newest?0:1; double p=0; for(int m=0;m<M;m++) p+=o[m]*u[m]; p/=.25*M; tt[z]++; wind+=(p/KEEP-1)/H0; if(wind>1) wind=1; len++; if(wind<=0){ st[z]++; ln[z]+=len; on=-1; } }
            else { tt[3]++; double top=THR; int hit=-1; for(int i=0;i<M;i++) if(fabs(a[limb[i]])>top){ top=fabs(a[limb[i]]); hit=i; } if(hit>=0){ on=lot(X.rl,K); wind=1; len=0; } } }
        else { if(left--<=0){ c=way==1?lot(rl,K):way==3?n++%K:newest; left=H0-1; } if(way==2) c=newest; play(&X,c,u); look(&X.b,&k,&w,&X.W,u,HELD,1,h,o,f,a); tt[c>=KN?2:c==newest?0:1]++; }
        if(t%512==0) even(&X.b.l); span++;
        if(t+1==next||t+1==T){ double nw=0,ns=0; for(int j=0;j<KN;j++){ nw+=inside(&X.b,&X.box[j],0)/KN; ns+=inside(&X.b,&X.box[j],1)/KN; }
            printf("%llu way d%.1f newest %.4f others %.4f noise %.4f quiet %.4f holdnewest %.1f holdother %.1f holdnoise %.1f after1 %.4f after2 %.4f allnow %.4f allset %.4f level %.3f teeth %.4f\n",(unsigned long long)seed,d,tt[0]/(double)span,tt[1]/(double)span,tt[2]/(double)span,tt[3]/(double)span,st[0]?ln[0]/(double)st[0]:0,st[1]?ln[1]/(double)st[1]:0,st[2]?ln[2]/(double)st[2]:0,n1?a1/n1:0,n2?a2/n2:0,nw,ns,dot(X.b.l.x,X.b.l.x)/N,teeth(&X)); fflush(stdout);
            memset(tt,0,sizeof tt); memset(st,0,sizeof st); memset(ln,0,sizeof ln); span=0; a1=a2=0; n1=n2=0; next+=d<1?half:day; d+=d<1?.5:1; } }
    return 0;
}
