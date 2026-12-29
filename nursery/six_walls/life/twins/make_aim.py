# a copy of ga's cradle4.c that also notes what the hand SETS OUT for (the toy most of the foretold liking comes from, at its first wish), not only what first answered
import sys
s = open(sys.argv[1], encoding='utf-8').read()
def r(a, b):
    global s
    assert s.count(a) == 1, (s.count(a), a); s = s.replace(a, b)
r('int got[NC], first, looks, shove; } Life;', 'int got[NC], first, looks, shove, aimed; } Life;')
r('L->first=-1; if(L->toys)', 'L->first=-1; L->aimed=-1; if(L->toys)')
r('wants=v>.05f; if(wants) memcpy(goal,w,sizeof goal); }', 'wants=v>.05f; if(wants) memcpy(goal,w,sizeof goal); if(wants&&L->aimed<0){ foretell(b,a,&m,goal,h,f); float top=-9; for(int c=0;c<3;c++) if(awake[c]){ float pp[TB],x=0; bumps(h[0]-toy[c][0],h[1]-toy[c][1],pp); for(int i=0;i<TB;i++) x+=pp[i]*m.t[c][i]; if(x>top){ top=x; L->aimed=kd[c]; } } } }')
r('char ln[4096]; int o=0; int cnt[NC]={0},hung[NC]={0};', 'char ln[4096],la[4096]; int o=0,oa=0; int cnt[NC]={0},hung[NC]={0},ca[NC]={0};')
r('if(D2.first>=0) cnt[D2.first]++;', 'if(D2.first>=0) cnt[D2.first]++; if(D2.aimed>=0) ca[D2.aimed]++;')
r('sprintf(ln+o,"\\n"); fputs(ln,stdout);', 'sprintf(ln+o,"\\n"); oa=sprintf(la,"A %d %llu %d %d %d %d",J,seed,c,dd,s,half); for(int k=0;k<NC;k++) oa+=sprintf(la+oa," %d",ca[k]); for(int k=0;k<NC;k++) oa+=sprintf(la+oa," %d",hung[k]); for(int k=0;k<NC;k++) oa+=sprintf(la+oa," %d",0); sprintf(la+oa,"\\n"); fputs(ln,stdout); fputs(la,stdout);')
open(sys.argv[2], 'w', encoding='utf-8', newline='\n').write(s); print('written')
