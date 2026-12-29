/* trap SEED HOURS WANDER NOISES [WAY] : one toy of the shelf never sings quite the same: its three tones slide slowly about (each frequency walks, WANDER = size of the walk per look as a share of the octaves of the band ; it never leaves the band of all tunes).
   Everything else is the drawing's: 4 new tunes, 4 old ones, NOISES white hisses, KEEP .0125, H0 152, body one look late, the drawing's salt.
   By the form a hold ends when the push falls under KEEP ; what the quick wires can follow for a few seconds and the slow ones never take up pushes for ever.
   WAY 0 own, 1 lottery.   printed at 1, 2, 4, 8, 24 h ... : share of the time since the last reading at new, old, sliding, hissing toys, quiet ; longest hold ; how long it has been in the present hold ; settled and present likeness */
#define main shelf_main
#include "shelf_theirs.c"
#undef main
static double fr[3],ph3[3]; static Tune slide; static uint64_t rs[4];
static void slider(double step,double*u){ const double lo=log(1/24.),hi=log(1/5.); for(int j=0;j<3;j++){ fr[j]+=step*(hi-lo)*normal(rs); if(fr[j]<lo) fr[j]=2*lo-fr[j]; if(fr[j]>hi) fr[j]=2*hi-fr[j]; ph3[j]+=TAU*exp(fr[j]); } for(int m=0;m<M;m++){ u[m]=0; for(int j=0;j<3;j++) u[m]+=slide.c[j][m]*cos(ph3[j])+slide.s[j][m]*sin(ph3[j]); } }
int main(int argc,char**v)
{
    uint64_t seed=strtoull(v[1],0,10); double hours=atof(v[2]),step=atof(v[3]); int noises=atoi(v[4]),way=argc>5?atoi(v[5]):0; TRICK=0; NEW=4; OLD=4; KN=8; K=KN+1+noises; KEEP=.0125; H0=152; THR=.1; k=LAW; w=HAND; seedr(dq,77); static Life X; grow(&X,seed,(seed-2001)%2==0,0,30); limbs(&X.W); seedr(rs,seed^0x511D); slide=fresh(rs); for(int j=0;j<3;j++){ fr[j]=log(slide.f[j]/TAU); ph3[j]=TAU*uni(rs); }
    const long T=(long)(hours*3600/.132); const double at[]={1,2,4,8,24,48,120,240}; int na=0,on=-1,c=0; uint64_t rl[4]; seedr(rl,seed^0x777^SALT); double wind=0; long tt[5]={0},span=0,len=0,longest=0;
    for(long t=0;t<T;t++){ double u[M]={0}; if(way){ if(t%H0==0) c=lot(rl,K); on=c; } if(on==KN) slider(step,u); else if(on>=0) play(&X,on,u); look(&X.b,&k,&w,&X.W,on>=0?u:0,way?HELD:OK,1,h,o,f,a); span++;
        if(on>=0){ tt[on==KN?2:on>KN?3:X.old[on]?1:0]++; if(!way){ double p=0; for(int m=0;m<M;m++) p+=o[m]*u[m]; p/=.25*M; wind+=(p/KEEP-1)/H0; if(wind>1) wind=1; len++; if(len>longest) longest=len; if(wind<=0) on=-1; } }
        else { tt[4]++; double top=THR; int hit=-1; for(int i=0;i<M;i++) if(fabs(a[limb[i]])>top){ top=fabs(a[limb[i]]); hit=i; } if(hit>=0){ on=lot(X.rl,K); wind=1; len=0; } }
        if(t%512==0) even(&X.b.l);
        if(t+1>=(long)(at[na]*3600/.132)||t+1==T){ double nw=0,ns=0,ow=0,os=0; int kn=0; for(int j=0;j<KN;j++){ double p=inside(&X.b,&X.box[j],0),q=inside(&X.b,&X.box[j],1); if(X.old[j]){ ow+=p/OLD; os+=q/OLD; } else { nw+=p/NEW; ns+=q/NEW; } kn+=q>.6; }
            printf("%llu way h%.0f new %.4f old %.4f newW %.4f oldW %.4f known %d tnew %.3f told %.3f tslide %.3f thiss %.3f quiet %.3f longesth %.3f nowhold %.3f nowslide %d\n",(unsigned long long)seed,at[na],ns,os,nw,ow,kn,tt[0]/(double)span,tt[1]/(double)span,tt[2]/(double)span,tt[3]/(double)span,tt[4]/(double)span,longest*.132/3600,on>=0?len*.132/3600:0,on==KN); fflush(stdout); memset(tt,0,sizeof tt); span=0; na++; if(na>7) break; } }
    return 0;
}
