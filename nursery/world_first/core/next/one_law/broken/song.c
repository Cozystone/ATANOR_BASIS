/* song HOURS SEED [key=value ...] : a newborn in a room where somebody sings all the time (three tones, |s| about 1, a new tune every 3 minutes) and nothing answers a stroke.  Its strokes mean nothing here.  What becomes of its hand ?
   By form : every tick sounds, so the limb wires move at every tick by .1 (stroke - habit), and that is nothing but the tremble : a walk by chance, with no pull back until the cap of 1.5.
   break_=1 : after every tune 3 minutes of silence (the hand goes on from where it stands)
   printed for each eighth of the life : size of the habit (|d| before the cap), hard strokes a minute, and in how many tunes one limb had more than half of the hard strokes */
#include "law.h"
static double key(int n,char**v,const char*name,double d){ size_t z=strlen(name); for(int i=3;i<n;i++) if(!strncmp(v[i],name,z)&&v[i][z]=='=') d=atof(v[i]+z+1); return d; }
int main(int argc,char**v)
{
    static Being b; const double hours=atof(v[1]); const uint64_t seed=strtoull(v[2],0,10); const int br=(int)key(argc,v,"break_",0),off=(int)key(argc,v,"off",0),K=8; born(&b,seed); Rng r=rng(seed,4000); const long END=(long)(hours*3600/.132);
    double om[3]={0},c[3][E],q[3][E],p[PN+16],a[LIMBS],s[E],size[8]={0},hard[8]={0},n[8]={0},mono[8]={0},tunes[8]={0},miss[8]={0},loud[8]={0}; long hit[LIMBS]={0}; const long P=1364;
    for(long t=0;t<END;t++){ const int z=(int)(K*(double)t/END); const long u=t%(br?2*P:P);
        if(u==0){ if(t>0){ long su=0,mx=0; for(int l=0;l<LIMBS;l++){ su+=hit[l]; if(hit[l]>mx) mx=hit[l]; hit[l]=0; } tunes[z]++; mono[z]+=su>50&&mx>.5*su; } double w=0; for(int j=0;j<3;j++){ om[j]=6.283185307179586*exp(log(1/24.)+u01(&r)*(log(1/5.)-log(1/24.))); for(int m=0;m<E;m++){ c[j][m]=gauss(&r); q[j][m]=gauss(&r); w+=c[j][m]*c[j][m]+q[j][m]*q[j][m]; } } w=1/sqrt(w/2); for(int j=0;j<3;j++) for(int m=0;m<E;m++){ c[j][m]*=w; q[j][m]*=w; } }
        for(int m=0;m<E;m++) s[m]=0; if(u<P) for(int j=0;j<3;j++){ const double x=cos(om[j]*t),y=sin(om[j]*t); for(int m=0;m<E;m++) s[m]+=c[j][m]*x+q[j][m]*y; }
        tell(&b,p); act(&b,p,a); double d2=0; int h=-1; double top=.6; for(int l=0;l<LIMBS;l++){ d2+=DRIVE(p,l)*DRIVE(p,l); if(fabs(a[l])>top){ top=fabs(a[l]); h=l; } } size[z]+=sqrt(d2); n[z]++; if(h>=0){ hard[z]++; hit[h]++; }
        for(int m=0;m<E;m++){ miss[z]+=(s[m]-EAR(p,m))*(s[m]-EAR(p,m)); loud[z]+=s[m]*s[m]; }
        live(&b,p,s,a,!off); }
    printf("%llu",(unsigned long long)seed); for(int z=0;z<K;z++) printf(" size%d %.3f",z+1,size[z]/n[z]); for(int z=0;z<K;z++) printf(" hard%d %.0f",z+1,hard[z]/n[z]*60/.132); for(int z=0;z<K;z++) printf(" onelimb%d %.2f",z+1,tunes[z]?mono[z]/tunes[z]:0); printf(" miss1 %.3f miss8 %.3f\n",miss[0]/loud[0],miss[7]/loud[7]); return 0;
}
