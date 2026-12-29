/* long SEED TRICK DAYS WAY [RENEW hours] : a long life in the drawing's own room (4 new, 4 old, 4 unknowable toys, KEEP .0125, H0 152, body one look late, their salt), nothing of the law or of the room changed.
   WAY 0 own hand ; 1 lottery, stays of H0, hand held ; 2 in turn ; 3 lottery among the twelve with the hand free but the toy by lot every H0 (not used)
   RENEW > 0 : every RENEW hours the tune that has been longest on the shelf is taken away and a new one put there.
   printed at 1, 2, 4, 8, 24, 48, 120, 240 h : settled likeness (S in W's place) and present likeness (W) of the four tunes that were new at the start, of the four old ones ; the share of the time since the last reading at new, old, unknowable toys and quiet ; longest hold so far in hours, share of the last period spent in the single longest hold ; level |x|2/N ; teeth */
#define main shelf_main
#include "shelf_theirs.c"
#undef main
static double teeth(const Life*x){ double e=0,z=0; for(int m=0;m<M;m++) for(int t=0;t<LAGS;t++) for(int l=0;l<L;l++){ double b=t==x->W.late?x->W.B[m][l]:0; e+=pow(x->b.D[m][t*L+l]-b,2); z+=b*b; } return sqrt(e/z); }
int main(int argc,char**v)
{
    uint64_t seed=strtoull(v[1],0,10); TRICK=atoi(v[2]); double days=atof(v[3]); int way=atoi(v[4]); double renew=argc>5?atof(v[5]):0; NEW=4; OLD=4; KN=8; K=12; KEEP=.0125; H0=152; THR=.1; k=LAW; w=HAND; seedr(dq,77); static Life X; grow(&X,seed,(seed-2001)%2==0,0,30); limbs(&X.W);
    const long T=(long)(days*86400/.132),R=renew>0?(long)(renew*3600/.132):0; const double at[]={1,2,4,8,24,48,120,240,480}; int na=0; uint64_t rl[4],rz[4]; seedr(rl,seed^0x777^SALT); seedr(rz,seed^0xD0D0^SALT); int on=-1,len=0,n=0,c=0,left=0; double wind=0; long tt[4]={0},span=0,longest=0,cur=0,curmax=0; int age[KM]; for(int i=0;i<KN;i++) age[i]=X.old[i]?i:i+100; int stamp=1000; double after1=0; int nafter=0;
    for(long t=0;t<T;t++){ double u[M]={0};
        if(R&&t&&t%R==0){ int young=0; for(int i=0;i<KN;i++) if(age[i]>age[young]) young=i; if(age[young]>=1000){ after1+=inside(&X.b,&X.box[young],1); nafter++; } int old=0; for(int i=0;i<KN;i++) if(age[i]<age[old]) old=i; X.box[old]=fresh(rz); X.ph[old]=1e4*uni(rz); age[old]=stamp++; if(on==old) on=-1; }
        if(way==0){ if(on>=0) play(&X,on,u); look(&X.b,&k,&w,&X.W,on>=0?u:0,OK,1,h,o,f,a);
            if(on>=0){ double p=0; for(int m=0;m<M;m++) p+=o[m]*u[m]; p/=.25*M; tt[on>=KN?2:X.old[on]?1:0]++; wind+=(p/KEEP-1)/H0; if(wind>1) wind=1; len++; cur++; if(len>longest) longest=len; if(cur>curmax) curmax=cur; if(wind<=0) on=-1; }
            else { tt[3]++; double top=THR; int hit=-1; for(int i=0;i<M;i++) if(fabs(a[limb[i]])>top){ top=fabs(a[limb[i]]); hit=i; } if(hit>=0){ on=lot(X.rl,K); wind=1; len=0; cur=0; } } }
        else { if(left--<=0){ c=way==1?lot(rl,K):n%K; n++; left=H0-1; } play(&X,c,u); look(&X.b,&k,&w,&X.W,u,HELD,1,h,o,f,a); tt[c>=KN?2:X.old[c]?1:0]++; }
        if(t%512==0) even(&X.b.l); span++;
        if(t+1>=(long)(at[na]*3600/.132)||t+1==T){ double nw=0,ns=0,ow=0,os=0; int kn=0; for(int j=0;j<KN;j++){ double p=inside(&X.b,&X.box[j],0),q=inside(&X.b,&X.box[j],1); if(X.old[j]){ ow+=p/OLD; os+=q/OLD; } else { nw+=p/NEW; ns+=q/NEW; } kn+=q>.6; }
            printf("%llu h%.0f_newS %.3f h%.0f_oldS %.3f h%.0f_newW %.3f h%.0f_oldW %.3f h%.0f_known %d h%.0f_tnew %.3f h%.0f_told %.3f h%.0f_thiss %.3f h%.0f_quiet %.3f h%.0f_longestH %.3f h%.0f_onehold %.3f h%.0f_level %.3f h%.0f_teeth %.4f h%.0f_after1 %.3f",(unsigned long long)seed,at[na],ns,at[na],os,at[na],nw,at[na],ow,at[na],kn,at[na],tt[0]/(double)span,at[na],tt[1]/(double)span,at[na],tt[2]/(double)span,at[na],tt[3]/(double)span,at[na],longest*.132/3600,at[na],curmax/(double)span,at[na],dot(X.b.l.x,X.b.l.x)/N,at[na],teeth(&X),at[na],nafter?after1/nafter:0);
            printf("\n"); fflush(stdout); memset(tt,0,sizeof tt); span=0; curmax=0; cur=0; after1=0; nafter=0; na++; if(na>8) break; } }
    return 0;
}
