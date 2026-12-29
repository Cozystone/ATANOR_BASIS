# gear6.h = gear3.h, and the cut to .98 is no longer "in its own turn" but always: whatever part of a step no sound has renewed is at most .98 as large as the inside was, whoever sounds
src=open('gear3.h',encoding='utf-8').read()
def rep(a,b,cnt=1):
    global src
    assert src.count(a)==cnt,(a,src.count(a)); src=src.replace(a,b)
rep('const double c=mine&&z0>RHO*RHO*y0?','const double c=z0>RHO*RHO*y0?')
rep('#define LIMIT(y,ss,ff) (took<0?(y):(myturn?RHO*RHO*(y):N*(k.soft+k.e))+took)','#define LIMIT(y,ss,ff) (took<0?(y):RHO*RHO*(y)+took)')
open('gear6.h','w',encoding='utf-8',newline='\n').write(src)
