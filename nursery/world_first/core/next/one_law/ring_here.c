/* ring_here HOURS SEED TREMBLE : the present law (gear/ringc.h, untouched) in the same box (same notes, same right limbs, room=1).  Its strokes have no sound of their own here (the toy bells are taken away), the box's note comes one look after the stroke, well inside the eight looks it waits for.
   printed : hard strokes, sounding looks, deepest place, mean depth of its rounds in the four quarters of the life */
#define N 64
#include "../../gear/ringc.h"
#define EARS 4
#define TOP 64
typedef struct { int n,T,right[TOP+1],at,timer; double note[TOP+1][EARS],thr; } Box;
static void unit(double*v,uint64_t*r){ double q=0; for(int m=0;m<EARS;m++){ v[m]=normal(r); q+=v[m]*v[m]; } for(int m=0;m<EARS;m++) v[m]/=sqrt(q); }
static void box_born(Box*w,uint64_t seed,uint64_t salt,int n,int T,double thr){ memset(w,0,sizeof*w); w->n=n; w->T=T; w->thr=thr; uint64_t r[4]; seedr(r,seed^0xB0C5^(salt<<32)); for(int i=0;i<=n;i++){ unit(w->note[i],r); w->right[i]=(int)(uni(r)*L); } }
static int box(Box*w,const double*a,double*s,long*hard){ int h=-1,o=0; double top=w->thr; for(int l=0;l<L;l++) if(fabs(a[l])>top){ top=fabs(a[l]); h=l; } *hard+=h>=0; for(int m=0;m<EARS;m++) s[m]=0;
    if(w->at<w->n&&h==w->right[w->at]){ w->at++; w->timer=0; memcpy(s,w->note[w->at],EARS*sizeof*s); o=1; } else if(w->at>0&&++w->timer>=w->T){ w->at=w->timer=0; memcpy(s,w->note[0],EARS*sizeof*s); o=-1; } return o; }
int main(int argc,char**v)
{
    static Being b; static World W; static Box X; Law k=LAW; Hand h=HAND; uint64_t seed=strtoull(v[2],0,10); h.tremble=atof(v[3]); const int T=argc>4?atoi(v[4]):3; ring_born(&b,seed,&k); W.late=1; seedr(W.r,seed); box_born(&X,seed,1,24,T,.6);
    const long END=(long)(atof(v[1])*3600/.132); long hard=0,sounds=0; int at=0,best=0; double s[EARS]={0},a[L],m1[4]={0},c1[4]={0};
    for(long t=0;t<END;t++){ double o[EARS]; look(&b,&k,&h,&W,s,0,1,0,o,0,a); const int e=box(&X,a,s,&hard); const int q=(int)(4*t/END); if(e){ sounds++; } if(e>0){ at=X.at; if(at>best) best=at; } if(e<0){ m1[q]+=at; c1[q]++; at=0; } }
    printf("%llu hardstrokes %ld soundinglooks %ld deepest %d",(unsigned long long)seed,hard,sounds,best); for(int i=0;i<4;i++) printf(" d%d %.2f",i+1,c1[i]?m1[i]/c1[i]:0); printf("\n"); return 0;
}
