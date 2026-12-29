/* day SEED HOURS NEW OLD HISS KEEP H0 THR RENEW : a long life on a shelf that changes: every RENEW minutes the tune that has been longest on the shelf is taken away and a brand-new one put in its place.
   asked, on copies: how well a tune has settled when it has been on the shelf for exactly one, two, three RENEWs ; share of the time at the newest tune, at the other tunes, at the hissing toys.
   ways: own hand ; own hand resting while others sing (the old ring) is another program ; lottery ; turn ; newest (always the newest tune: told by the experimenter) */
#define main shelf_main
#include "shelf.c"
#undef main
int main(int argc,char**v)
{
    uint64_t seed=strtoull(v[1],0,10); double hours=atof(v[2]); NEW=atoi(v[3]); OLD=atoi(v[4]); int HISS=atoi(v[5]); KN=NEW+OLD; K=KN+HISS; KEEP=atof(v[6]); H0=atoi(v[7]); THR=atof(v[8]); double renew=atof(v[9]); if(argc>10) TRICK=atoi(v[10]); k=LAW; w=HAND; seedr(dq,77);
    const long T=(long)(hours*3600/.132),R=(long)(renew*60/.132); static Life A0,X; grow(&A0,seed,1,0,30);
    const char*ways[]={"own","lottery","turn","newest"}; for(int y=0;y<4;y++){ X=A0; uint64_t rz[4],rl[4]; seedr(rz,seed^0xD0D0^SALT); seedr(rl,seed^0x777^SALT); int age[KM]; for(int i=0;i<KN;i++) age[i]=i; /* age[i] = when it was put there */ int stamp=KN; double one[4]={0}; int n1[4]={0}; double tnew=0,trest=0,this_=0,quiet=0,half1=0,half2=0; int h1=0,h2=0; long stays=0; limbs(&X.W); int on=-1,len=0,c=0,n=0,newest=KN-1; double wind=0; rest_=1; double lastquiet=0;
        for(long t=0;t<T;t++){
            if(t&&t%R==0){ /* ask, then renew */
                for(int g=0;g<4;g++){ int want=stamp-1-g; for(int i=0;i<KN;i++) if(age[i]==want&&want>=KN){ double q=inside(&X.b,&X.box[i],1); one[g]+=q; n1[g]++; if(g==0){ if(t<T/2){ half1+=q; h1++; } else { half2+=q; h2++; } } } }
                int old=0; for(int i=0;i<KN;i++) if(age[i]<age[old]) old=i; X.box[old]=fresh(rz); X.ph[old]=1e4*uni(rz); age[old]=stamp++; newest=old; if(on==old) on=-1; }
            double u[M]={0};
            if(y==0){ if(on>=0) play(&X,on,u); look(&X.b,&k,&w,&X.W,on>=0?u:0,OK,1,h,o,f,a); after(u,f,a); if(on>=0){ double p=0; for(int m=0;m<M;m++) p+=o[m]*u[m]; p/=.25*M; wind+=(p/KEEP-1)/H0; if(wind>1) wind=1; if(on>=KN) this_++; else if(on==newest) tnew++; else trest++; if(wind<=0){ on=-1; stays++; } }
                else { quiet++; if(t>=T*9/10) lastquiet++; double top=THR; int hit=-1; for(int i=0;i<M;i++) if(fabs(a[limb[i]])>top){ top=fabs(a[limb[i]]); hit=i; } if(hit>=0){ on=lot(X.rl,K); wind=1; } } }
            else { if(len--<=0){ c=y==1?lot(rl,K):y==2?n++%K:newest; len=H0-1; stays++; } if(y==3) c=newest; play(&X,c,u); look(&X.b,&k,&w,&X.W,u,HELD,1,h,o,f,a); if(c>=KN) this_++; else if(c==newest) tnew++; else trest++; }
            if(t%512==0) even(&X.b.l); }
        printf("%llu way %s newest %.3f rest %.3f hiss %.3f quiet %.3f lastquiet %.3f stays %ld after1 %.3f after2 %.3f after3 %.3f after4 %.3f firsthalf %.3f secondhalf %.3f\n",(unsigned long long)seed,ways[y],tnew/T,trest/T,this_/T,quiet/T,lastquiet/(T/10.),stays,n1[0]?one[0]/n1[0]:0,n1[1]?one[1]/n1[1]:0,n1[2]?one[2]/n1[2]:0,n1[3]?one[3]/n1[3]:0,h1?half1/h1:0,h2?half2/h2:0); fflush(stdout); }
    return 0;
}
