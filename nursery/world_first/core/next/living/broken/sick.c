/* sick SEED TRICK MINUTES [name=value ...] : the drawing's room and being, one thing in the world or the body changed for the hour after the nursery ; own hand, lottery, and the hand cut from the world.
     hiss=   a hiss in the ROOM all the time, per ear (a song is .5)
     tick=   a knock every 4 looks (half a second), so many times as loud as a song, all the time, on top of whatever sounds
     bells=1 the being gets other bells at the start of the hour (its table has to be learnt again)
     heavy=  arms that keep this share of their old swing
     uneven= share of the answers that come one look later, by lot
     late=   lateness of the body from the start of the hour (the nursery and the table: one look late)
     loudnew= loudness (size) of the four new tunes against all the rest ; loudhiss= the same for the unknowable toys ; spread= every toy gets its own loudness, exp(spread*normal), the same for all lives
   ways: own ; lottery ; held (hand cut: how much do the wires still change?) ; heldlast = the look at which any wire changed last */
#define main shelf_main
#include "shelf_theirs.c"
#undef main
static double loud[KM]; static double tick=0; static uint64_t rt[4];
static double teeth(const Life*x){ double e=0,z=0; for(int m=0;m<M;m++) for(int t=0;t<LAGS;t++) for(int l=0;l<L;l++){ double b=t==x->W.late?x->W.B[m][l]:0; e+=pow(x->b.D[m][t*L+l]-b,2); z+=b*b; } return sqrt(e/z); }
static void sound(Life*x,int on,long t,double*u,double*v){ for(int m=0;m<M;m++) u[m]=v[m]=0; if(on>=0){ play(x,on,u); for(int m=0;m<M;m++) v[m]=u[m]=u[m]*loud[on]; } if(tick>0&&t%4==0) for(int m=0;m<M;m++) v[m]+=.5*tick*normal(rt); }
int main(int argc,char**v)
{
    uint64_t seed=strtoull(v[1],0,10); TRICK=atoi(v[2]); double minutes=atof(v[3]); NEW=4; OLD=4; KN=8; K=12; KEEP=.0125; H0=152; THR=.1; k=LAW; w=HAND; seedr(dq,77); static Life A0,X; grow(&A0,seed,(seed-2001)%2==0,0,30); const long T=(long)(minutes*60/.132); for(int i=0;i<K;i++) loud[i]=1; double hiss=0; int bell=0;
    for(int i=4;i<argc;i++){ char*e=strchr(v[i],'='); if(!e) continue; double z=atof(e+1); *e=0; if(!strcmp(v[i],"hiss")) hiss=z; else if(!strcmp(v[i],"tick")) tick=z; else if(!strcmp(v[i],"bells")) bell=1; else if(!strcmp(v[i],"heavy")) A0.W.heavy=z; else if(!strcmp(v[i],"uneven")) A0.W.uneven=z; else if(!strcmp(v[i],"late")) A0.W.late=(int)z; else if(!strcmp(v[i],"loudnew")){ for(int j=0;j<KN;j++) if(!A0.old[j]) loud[j]=z; } else if(!strcmp(v[i],"loudhiss")){ for(int j=KN;j<K;j++) loud[j]=z; } else if(!strcmp(v[i],"spread")){ uint64_t r[4]; seedr(r,(2001+((seed-2001)/2)*2)^0x51D); for(int j=0;j<K;j++) loud[j]=exp(z*normal(r)); } else { fprintf(stderr,"? %s\n",v[i]); return 1; } }
    if(bell){ World W; uint64_t r[4]; seedr(r,seed^0xBE77); bells(&W,r); W.late=A0.W.late; W.heavy=A0.W.heavy; W.uneven=A0.W.uneven; A0.W=W; } A0.W.hiss=hiss;
    const char*nm[]={"own","lot","held"}; double held_dW=0,held_dS=0; long lastch=0;
    for(int y=0;y<3;y++){ X=A0; seedr(rt,seed^0x71C); uint64_t rl[4]; seedr(rl,seed^0x777^SALT); limbs(&X.W); int on=-1,c=0,len=0; double wind=0; long tt[4]={0},longest=0; static Being was; long last=0;
        for(long t=0;t<T;t++){ double u[M],s[M]; if(y==1){ if(t%H0==0) c=lot(rl,K); on=c; } sound(&X,on,t,u,s); if(y==2) was=X.b; const int any=on>=0||tick>0; look(&X.b,&k,&w,&X.W,any?s:0,y==0?OK:HELD,1,h,o,f,a); if(y==2&&(memcmp(was.l.W,X.b.l.W,sizeof was.l.W)||memcmp(was.l.S,X.b.l.S,sizeof was.l.S)||memcmp(was.D,X.b.D,sizeof was.D))) last=t+1;
            if(on>=0){ tt[on>=KN?2:X.old[on]?1:0]++; if(y==0){ double p=0; for(int m=0;m<M;m++) p+=o[m]*u[m]; p/=.25*M; wind+=(p/KEEP-1)/H0; if(wind>1) wind=1; if(++len>longest) longest=len; if(wind<=0) on=-1; } }
            else { tt[3]++; if(y==0){ double top=THR; int hit=-1; for(int i=0;i<M;i++) if(fabs(a[limb[i]])>top){ top=fabs(a[limb[i]]); hit=i; } if(hit>=0){ on=lot(X.rl,K); wind=1; len=0; } } }
            if(t%512==0&&y!=2) even(&X.b.l); }
        double nw=0,ns=0,ow=0,os=0; int kn=0; for(int j=0;j<KN;j++){ World q=X.W; double p=inside(&X.b,&X.box[j],0),z=inside(&X.b,&X.box[j],1); (void)q; if(X.old[j]){ ow+=p/OLD; os+=z/OLD; } else { nw+=p/NEW; ns+=z/NEW; } kn+=z>.6; }
        double dS=0,dW=0,d0=0,w0=0; for(int i=0;i<N*N;i++){ dS+=pow(X.b.l.S[0][i]-A0.b.l.S[0][i],2); dW+=pow(X.b.l.W[0][i]-A0.b.l.W[0][i],2); d0+=pow(A0.b.l.S[0][i],2); w0+=pow(A0.b.l.W[0][i],2); }
        printf("%llu way %s new %.4f old %.4f newW %.4f oldW %.4f known %d tnew %.3f told %.3f thiss %.3f quiet %.3f longest %.3f dW %.6f dS %.6f teeth %.4f last %.4f\n",(unsigned long long)seed,nm[y],ns,os,nw,ow,kn,tt[0]/(double)T,tt[1]/(double)T,tt[2]/(double)T,tt[3]/(double)T,longest/(double)T,sqrt(dW/w0),sqrt(dS/d0),teeth(&X),last/(double)T); }
    return 0;
}
