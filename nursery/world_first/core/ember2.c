/* ember, second law: the living loop as a quiet program behind everything else.  (First law: ember.c.  A life begun under the first law is carried over: see carry.)
   ember run          live on (one look every 132 ms, resting in between)
   ember stop         save and go to sleep
   ember look         how it is, read from its files
   ember twin FILE    a twin that was never switched off: born the same, hears the same (FILE: everything heard), sleeps when the other was off
   What keeps it: two copies of itself written in turn, and what it heard since the last copy.  Killed at any moment, it comes back to exactly where it was,
   lives through the time it missed with its ear shut (as in sleep), then opens the ear again.
   What it hears: how hard this computer is working (four numbers).  No file, no key, no sound, no network.  Nothing leaves the machine.
   gcc -O3 -march=x86-64-v3 -fassociative-math -fno-signed-zeros -fno-trapping-math -freciprocal-math -DM=4 -DG=1 -DORGANS="{0,0,0,0}" ember2.c -o ember2.exe */
#define _WIN32_WINNT 0x0A00
#include <windows.h>
#include <stdio.h>
#include <stdlib.h>
#include <stddef.h>
#include "loop6.h"
typedef struct { char magic[8]; uint32_t n,m; int64_t birth; uint64_t look,heard,wakes,mends; double mean[M],dev[M],last[M],wrong,same,none; Loop L; uint64_t sum; } Soul;
typedef struct { char magic[8]; uint32_t n,m; int64_t birth; uint64_t look,heard,wakes,mends; double mean[M],dev[M],last[M],wrong,same,none; struct { double W[N][N],P[N][N],C[M][N],x[N]; uint64_t r[4]; } L; uint64_t sum; } Old;   /* a life under the first law */
typedef struct { uint64_t look; double v[M]; uint64_t sum; } Word;                                     /* one moment of hearing */
static Soul S,T; static char dir[600]="life"; static int ms=132,fake=0,deaf=0,keep=0,every=0; static HANDLE J[2],A=INVALID_HANDLE_VALUE; static int at=0;
static uint64_t mix(const void*p,size_t n){ const uint64_t*q=p; uint64_t h=0x9E3779B97F4A7C15ull; for(size_t i=0;i<n/8;i++){ h^=q[i]; h*=0xD6E8FEB86659FD93ull; h^=h>>32; } return h; }
static char*path(const char*f){ static char b[4][700]; static int k; k=(k+1)&3; snprintf(b[k],700,"%s\\%s",dir,f); return b[k]; }
static int64_t now(void){ FILETIME f; GetSystemTimePreciseAsFileTime(&f); return (int64_t)((((uint64_t)f.dwHighDateTime<<32)|f.dwLowDateTime)/10000-11644473600000ull); }
static HANDLE file(const char*f,int fresh){ return CreateFileA(path(f),GENERIC_READ|GENERIC_WRITE,FILE_SHARE_READ|FILE_SHARE_WRITE,0,fresh?CREATE_ALWAYS:OPEN_ALWAYS,FILE_ATTRIBUTE_NORMAL,0); }
/* ---- one look, awake or asleep: the only two things that ever change it ---- */
static void tend(void){ S.look++; if(S.look%1024==0) even(&S.L); }
static void asleep(void){ double a[N],n,g=foresee(&S.L,&LAW,a,&n); take(&S.L,&LAW,a,g,n,0,0,1); tend(); }
static void awake(const double*v)
{   double s[M],said[M],w=0,u=0,z=0,t=S.heard<4096?1./(S.heard+1):1/4096.;
    for(int m=0;m<M;m++){ S.mean[m]+=(v[m]-S.mean[m])*t; double d=v[m]-S.mean[m]; S.dev[m]+=(fabs(d)-S.dev[m])*t; s[m]=.5*tanh(.8*d/(S.dev[m]+1e-6)); }   /* a sense gets used to what is always there */
    double a[N],n,g=foresee(&S.L,&LAW,a,&n); for(int m=0;m<M;m++) said[m]=dot(S.L.C[m],a); take(&S.L,&LAW,a,g,n,s,(1u<<M)-1,1); for(int m=0;m<M;m++){ w+=(s[m]-said[m])*(s[m]-said[m]); u+=(s[m]-S.last[m])*(s[m]-S.last[m]); z+=s[m]*s[m]; S.last[m]=s[m]; }
    t=S.heard<27000?1./(S.heard+1):1/27000.; S.wrong+=(w-S.wrong)*t; S.same+=(u-S.same)*t; S.none+=(z-S.none)*t; S.heard++; tend();
}
/* ---- keeping ---- */
static void save(void)
{   int o=1-at; S.sum=mix(&S,offsetof(Soul,sum)); HANDLE f=file(o?"soul_b":"soul_a",0); DWORD n; SetFilePointer(f,0,0,FILE_BEGIN); WriteFile(f,&S,sizeof S,&n,0); FlushFileBuffers(f); CloseHandle(f);
    SetFilePointer(J[o],0,0,FILE_BEGIN); SetEndOfFile(J[o]); at=o;                                     /* only now does the other set of notes begin anew */
}
static int get(const char*f,Soul*s){ HANDLE h=CreateFileA(path(f),GENERIC_READ,FILE_SHARE_READ|FILE_SHARE_WRITE,0,OPEN_EXISTING,0,0); if(h==INVALID_HANDLE_VALUE) return 0; DWORD n=0; ReadFile(h,s,sizeof*s,&n,0); CloseHandle(h);
    return n==sizeof*s&&!memcmp(s->magic,"ember-2",8)&&s->n==N&&s->m==M&&s->sum==mix(s,offsetof(Soul,sum)); }
/* a life begun under the first law goes on: its wires become the slow part, the quick part starts empty; what it was sure of, its state and its age stay */
static int carry(const char*f,Soul*s){ static Old o; HANDLE h=CreateFileA(path(f),GENERIC_READ,FILE_SHARE_READ|FILE_SHARE_WRITE,0,OPEN_EXISTING,0,0); if(h==INVALID_HANDLE_VALUE) return 0; DWORD n=0; ReadFile(h,&o,sizeof o,&n,0); CloseHandle(h);
    if(n!=sizeof o||memcmp(o.magic,"ember-1",8)||o.n!=N||o.m!=M||o.sum!=mix(&o,offsetof(Old,sum))) return 0;
    memset(s,0,sizeof*s); memcpy(s,&o,offsetof(Soul,L)); memcpy(s->magic,"ember-2",8); memcpy(s->L.W,o.L.W,sizeof o.L.W); memcpy(s->L.S,o.L.W,sizeof o.L.W); memcpy(s->L.P[0],o.L.P,sizeof o.L.P); memcpy(s->L.C,o.L.C,sizeof o.L.C); memcpy(s->L.x,o.L.x,sizeof o.L.x); memcpy(s->L.r,o.L.r,sizeof o.L.r); s->L.n=o.look; return 1; }
static int by(const void*a,const void*b){ uint64_t x=((Word*)a)->look,y=((Word*)b)->look; return x<y?-1:x>y; }
static Word*words(const char*f,size_t*n,Word*w){ HANDLE h=CreateFileA(path(f),GENERIC_READ,FILE_SHARE_READ|FILE_SHARE_WRITE,0,OPEN_EXISTING,0,0); if(h==INVALID_HANDLE_VALUE) return w; DWORD z=GetFileSize(h,0),g=0; w=realloc(w,(*n)*sizeof(Word)+z+64); ReadFile(h,w+*n,z,&g,0); CloseHandle(h);
    size_t k=*n,e=k+g/sizeof(Word); for(size_t i=k;i<e;i++) if(w[i].sum==mix(&w[i],offsetof(Word,sum))) w[k++]=w[i]; *n=k; return w; }
static uint64_t replay(Word*w,size_t n){ uint64_t k=0; qsort(w,n,sizeof(Word),by); for(size_t i=0;i<n;i++) if(w[i].look>=S.look){ while(S.look<w[i].look) asleep(); awake(w[i].v); k++; } return k; }
static int load(void)
{   int a=get("soul_a",&S),b=get("soul_b",&T); if(!a&&!b){ a=carry("soul_a",&S); b=carry("soul_b",&T); if(!a&&!b) return 0; } at=0; if(b&&(!a||T.look>S.look)){ S=T; at=1; }
    size_t n=0; Word*w=words("heard_a",&n,0); w=words("heard_b",&n,w); replay(w,n); free(w); return 1; }
static uint64_t state(void){ return mix(&S.L,sizeof S.L); }
static void birth(uint64_t seed){ memset(&S,0,sizeof S); memcpy(S.magic,"ember-2",8); S.n=N; S.m=M; born(&S.L,seed,&LAW); S.birth=now(); }
/* ---- what it hears ---- */
typedef LONG (WINAPI*NTQ)(ULONG,PVOID,ULONG,PULONG); static NTQ ntq;
static void feel(double*v)
{   static uint64_t pi,pk,pu,pio; static ULONG pf; FILETIME i,k,u; GetSystemTimes(&i,&k,&u);
    #define Q(f) (((uint64_t)f.dwHighDateTime<<32)|f.dwLowDateTime)
    uint64_t di=Q(i)-pi,dk=Q(k)-pk,du=Q(u)-pu; pi+=di; pk+=dk; pu+=du; double all=(double)(dk+du)+1; v[0]=du/all; v[1]=(double)(dk-di)/all;
    unsigned char b[1024] __attribute__((aligned(16))); ULONG n=0; v[2]=v[3]=0; if(ntq&&ntq(2,b,sizeof b,&n)==0){ uint64_t io=*(uint64_t*)(b+8)+*(uint64_t*)(b+16); ULONG f=*(ULONG*)(b+60); v[2]=log2(1+(double)(io-pio)/4096); v[3]=log2(1+(double)(ULONG)(f-pf)); pio=io; pf=f; }
}
static void pretend(uint64_t t,double*v){ for(int m=0;m<M;m++) v[m]=sin(.7*t/(1+m)+m)+.3*sin(.31*t*(1+m)); }
static int fine(void){ double b=0,p=0; for(int i=0;i<N*N;i++){ double w=fabs(S.L.W[0][i]),u=fabs(S.L.P[0][0][i]); if(!(w<1e9)||!(u<1e9)) return 0; if(w>b) b=w; if(u>p) p=u; } double l=level(&S.L); return l<1e6&&b>0; }
static void say(const char*t){ FILE*f=fopen(path("diary.txt"),"a"); if(!f) return; SYSTEMTIME s; GetLocalTime(&s); fprintf(f,"%04d-%02d-%02d %02d:%02d:%02d  %s\n",s.wYear,s.wMonth,s.wDay,s.wHour,s.wMinute,s.wSecond,t); fclose(f); }
static void tell(void)
{   double y=S.look*(double)ms/1000; printf("age %.0f s = %.2f days, %llu looks, of which heard %llu | woken %llu times, mended %llu | level %.3f (set %.2f) | wrong about what it hears %.3f, against 'as just now' %.3f and 'nothing' %.3f | state %016llx\n",y,y/86400,(unsigned long long)S.look,(unsigned long long)S.heard,(unsigned long long)S.wakes,(unsigned long long)S.mends,level(&S.L),LAW.e,S.wrong,S.same,S.none,(unsigned long long)state()); }
int main(int c,char**v)
{   char*e; if((e=getenv("EMBER_DIR"))) snprintf(dir,sizeof dir,"%s",e); if((e=getenv("EMBER_MS"))) ms=atoi(e); if((e=getenv("EMBER_FAKE"))) fake=atoi(e); if((e=getenv("EMBER_DEAF"))) deaf=atoi(e); if((e=getenv("EMBER_KEEP"))) keep=atoi(e); every=60000/ms; if((e=getenv("EMBER_SAVE"))) every=atoi(e);
    uint64_t seed=(e=getenv("EMBER_SEED"))?strtoull(e,0,10):20261229; const char*cmd=c>1?v[1]:"look"; char name[64]; snprintf(name,64,"Local\\ember_%016llx",(unsigned long long)mix(dir,sizeof dir));
    if(!strcmp(cmd,"stop")){ HANDLE h=OpenEventA(EVENT_MODIFY_STATE,0,name); if(!h){ puts("not running"); return 1; } SetEvent(h); puts("told it to sleep"); return 0; }
    if(!strcmp(cmd,"look")){ if(!load()){ puts("nobody here yet"); return 1; } tell(); return 0; }
    if(!strcmp(cmd,"twin")){ if(!load()) return 1; uint64_t end=S.look; birth(seed); size_t n=0; Word*w=words("everything",&n,0); size_t k=0; for(size_t i=0;i<n;i++) if(w[i].look<end) w[k++]=w[i]; replay(w,k); while(S.look<end) asleep(); tell(); return 0; }
    if(strcmp(cmd,"run")) return 2;
    CreateDirectoryA(dir,0); HANDLE stop=CreateEventA(0,1,0,name); if(GetLastError()==ERROR_ALREADY_EXISTS){ puts("already running"); return 1; }
    if(ms==132){ SetPriorityClass(GetCurrentProcess(),IDLE_PRIORITY_CLASS); PROCESS_POWER_THROTTLING_STATE q={1,1,1}; SetProcessInformation(GetCurrentProcess(),ProcessPowerThrottling,&q,sizeof q); }
    ntq=(NTQ)(void*)GetProcAddress(GetModuleHandleA("ntdll.dll"),"NtQuerySystemInformation"); LARGE_INTEGER hz,q0,q1; QueryPerformanceFrequency(&hz);
    int known=load(); if(!known){ int a=GetFileAttributesA(path("soul_a"))!=INVALID_FILE_ATTRIBUTES,b=GetFileAttributesA(path("soul_b"))!=INVALID_FILE_ATTRIBUTES; if(a||b){ char z[40]; snprintf(z,40,"broken_%lld_a",(long long)now()); MoveFileA(path("soul_a"),path(z)); z[strlen(z)-1]='b'; MoveFileA(path("soul_b"),path(z)); say("both copies unreadable; put aside, a new one is born"); } birth(seed); if((e=getenv("EMBER_AGO"))) S.birth-=(int64_t)(atof(e)*1000); say("born"); }
    J[0]=file("heard_a",0); J[1]=file("heard_b",0); if(keep){ size_t n=0,j=0; Word*w=words("everything",&n,0); uint64_t top=n?w[n-1].look+1:0; free(w); A=file("everything",0); SetFilePointer(A,0,0,FILE_END);                       /* tests only: a full record, made whole again if a kill fell between two writes */
        w=words("heard_a",&j,0); w=words("heard_b",&j,w); qsort(w,j,sizeof(Word),by); for(size_t i=0;i<j;i++) if(w[i].look>=top){ DWORD g; WriteFile(A,&w[i],sizeof(Word),&g,0); top=w[i].look+1; } free(w); } SetFilePointer(J[at],0,0,FILE_END); S.wakes++; if(!known){ at=1; save(); }
    int64_t t=now(); uint64_t due=t>S.birth?(uint64_t)((t-S.birth)/ms):0; if(due+60000/ms<S.look) S.birth=t-(int64_t)S.look*ms;                               /* the clock was set back: go on from here */
    uint64_t gap=due>S.look?due-S.look:0; QueryPerformanceCounter(&q0); int behind=gap>1; if(behind&&known){ char z[120]; snprintf(z,120,"woken after %.1f s away (%llu looks to live through)",gap*(double)ms/1000,(unsigned long long)gap); say(z); }
    double x[M]; feel(x); save(); save(); uint64_t kept=S.look;                                      /* both copies fresh on waking, so that losing one again right away costs nothing */ int64_t flush=now();
    for(;;){
        t=now(); due=t>S.birth?(uint64_t)((t-S.birth)/ms):0;
        if(due>S.look){
            LARGE_INTEGER a,b; QueryPerformanceCounter(&a);
            while(S.look+1<due){ asleep(); if(S.look%256==0){ QueryPerformanceCounter(&b); if((b.QuadPart-a.QuadPart)*1000/hz.QuadPart>=25) break; } }          /* missed: live through it, but never take more than a quarter of one core */
            if(S.look+1>=due){
                if(behind){ behind=0; QueryPerformanceCounter(&q1); char z[120]; snprintf(z,120,"caught up in %.3f s",(double)(q1.QuadPart-q0.QuadPart)/hz.QuadPart); say(z); feel(x); }
                if(deaf) asleep(); else { Word w={S.look}; if(fake) pretend(S.look,w.v); else feel(w.v); w.sum=mix(&w,offsetof(Word,sum)); DWORD n; WriteFile(J[at],&w,sizeof w,&n,0); if(keep) WriteFile(A,&w,sizeof w,&n,0); awake(w.v); }
            } else { behind=behind?behind:0; if(WaitForSingleObject(stop,75)==WAIT_OBJECT_0) break; continue; }
        }
        if(t-flush>10000){ FlushFileBuffers(J[at]); flush=t; }
        if(S.look>=kept+(uint64_t)every){                                               /* once a minute */
            if(fine()) save(); else { uint64_t m=S.mends+1; get(at?"soul_b":"soul_a",&T); S=T; S.mends=m; say("something broke inside; went back to the last sound copy"); }
            kept=S.look; }
        t=now(); int64_t next=S.birth+(int64_t)(S.look+1)*ms-t; if(WaitForSingleObject(stop,next>0?(DWORD)(next<1000?next:1000):0)==WAIT_OBJECT_0) break;
    }
    save(); say("asked to sleep; saved"); return 0;
}
