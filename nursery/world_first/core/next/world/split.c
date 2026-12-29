/* split HOURS BIRTH : the deciding cut, one day at a time.  Every dawn a twin is made of the being, the same to the last bit ; both hear the same day ; the twin learns nothing that day.
   In the following dark both hands go to work, each in its own copy of the room.  Whom does each of them wake?  The life goes on with the being, the twin is thrown away.
   Also: does every look of learning move what the hand would do next in that very state toward what was heard?  (share = move along (heard - foretold) / (heard - foretold)) */
#define main wakes_main
#include "wakes.c"
#undef main
static void foretold(const Being*b,const double*x,double*y){ static Loop T; memcpy(T.W,b->l.W,sizeof T.W); memcpy(T.x,x,sizeof T.x); double p[N],n; foresee(&T,&k,p,&n); for(int m=0;m<M;m++) y[m]=dot(b->l.C[m],p); }
int main(int argc,char**v)
{
    k=LAW; w=HAND; const uint64_t birth=strtoull(v[2],0,10); const long D=(long)(atof(v[1])*3600/.132)/(DAY+NIGHT); static Being b,tw; body(birth); ring_born(&b,birth,&k); wood(birth); for(int i=0;i<910;i++) hear(&b,0,OK,1); const int P=DAY+NIGHT; int up=-1; World Wt;
    for(int i=0;i<S;i++) wk[i].now=wk[i].kind==2?wk[i].q[wk[i].off]:wk[i].kind?wk[i].q[0]:stranger(i); double ga=0,gt=0,lo=9,sum=0,lt=0,la=0; long n=0,same=0,sa=0,st=0,looks=0; double wt[S]; tw=b; Wt=W0; static int times[S][R]; double by[4]={0},byt[4]={0}; long nb[4]={0};
    for(long d=0;d<D;d++){
        for(int i=0;i<S;i++){ if(!wk[i].kind) wk[i].now=stranger(i); wk[i].work=wt[i]=0; } double Q=0; World Wb=W0;
        for(long t=d*P;t<d*P+NIGHT;t++){ double oa[M],ot[M]; hear(&b,0,OK,1); if(t%512==0) even(&b.l); for(int m=0;m<M;m++){ oa[m]=0; for(int l=0;l<L;l++) oa[m]+=B[m][l]*a[l]; }
            World keep=W0; W0=Wt; hear(&tw,0,OK,0); Wt=W0; W0=keep; for(int m=0;m<M;m++){ ot[m]=0; for(int l=0;l<L;l++) ot[m]+=B[m][l]*a[l]; }
            for(int i=0;i<S;i++){ double s[M]; place(&wk[i].now,t,s); for(int m=0;m<M;m++){ wk[i].work+=oa[m]*s[m]; wt[i]+=ot[m]*s[m]; if(i==up) Q+=s[m]*s[m]; } } }
        const int was=up; if(was>=0&&wk[was].kind==2&&ear[wk[was].hi*(M/2)]){ n++; ga+=wk[was].work/Q; gt+=wt[was]/Q; { const int e=times[was][(wk[was].sung+wk[was].off)%R]++,c=e<1?0:e<3?1:e<7?2:3; by[c]+=wk[was].work/Q; byt[c]+=wt[was]/Q; nb[c]++; } int ia=-1,it=-1; double ta=0,tt=0; for(int i=0;i<S;i++) if(!wk[i].over||i==was){ if(wk[i].work>ta){ ta=wk[i].work; ia=i; } if(wt[i]>tt){ tt=wt[i]; it=i; } } sa+=ia==was; st+=it==was; same+=ia==it; }
        for(int i=0;i<S;i++){ Walker*p=wk+i; if(p->over>0){ if(--p->over==0) p->sung=0; p->work=0; } else if(p->kind&&i==up&&++p->sung>=(p->kind==2?R:1)){ p->over=1; p->work=0; } }
        up=-1; double top=0; for(int i=0;i<S;i++) if(wk[i].work>top){ top=wk[i].work; up=i; } for(int i=0;i<S;i++) if(wk[i].kind) wk[i].now=wk[i].q[wk[i].kind==2?(wk[i].sung+wk[i].off)%R:0];
        tw=b; Wt=W0;
        for(long t=d*P+NIGHT;t<(d+1)*P;t++){ double s[M],x[N],y0[M],y1[M]; if(up>=0) place(&wk[up].now,t,s); World keep=W0; W0=Wt; hear(&tw,up>=0?s:0,OK,0); Wt=W0; W0=keep;
            memcpy(x,b.l.x,sizeof x); const int ask=t%7==0; double W00=b.l.W[3][5]; if(ask) foretold(&b,x,y0); hear(&b,up>=0?s:0,OK,1); if(ask&&up>=0&&b.still>=LAGS&&b.l.W[3][5]!=W00){ foretold(&b,x,y1); double u=0,z=0; for(int m=0;m<M;m++) if(ear[m]){ u+=(y1[m]-y0[m])*(h[m]-y0[m]); z+=(h[m]-y0[m])*(h[m]-y0[m]); } if(z>1e-4){ u/=z; looks++; sum+=u; if(u<lo) lo=u; lt+=u>0; } } if(t%512==0) even(&b.l); }
    }
    printf("%llu nights after a day with one of six verses %ld | share of his way its hand went along: having learnt that day %.3f , the twin that did not %.3f | he is the one worked on most: %.3f , twin %.3f | both wake the same one %.3f | looks of learning asked %ld toward what was heard %.4f of them, share mean %.3f least %.3f\n",(unsigned long long)birth,n,ga/n,gt/n,sa/(double)n,st/(double)n,same/(double)n,looks,lt/looks,sum/looks,lo); printf("BY %llu",(unsigned long long)birth); for(int c=0;c<4;c++) printf(" %ld %.3f %.3f",nb[c],nb[c]?by[c]/nb[c]:-1,nb[c]?byt[c]/nb[c]:-1); puts(""); return 0;
}
