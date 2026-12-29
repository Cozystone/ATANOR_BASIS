"""The doubter's own tests (core/doubt/howl, theirs) put to the new form.  Run in howl/breaker.  Copies only, theirs are not touched."""
s=open('../howl3.h',encoding='utf-8').read()
def sub(a,b,n=1):
    global s
    assert s.count(a)==n,(a,s.count(a)); s=s.replace(a,b)
sub('#include "../loop5.h"','#include "../../loop5.h"\nstatic int RANDF=0,NOCUT=0,GONE=0; static double cutc=1,want=0;   /* RANDF = the hand plays chance sounds, the inside is not asked ; NOCUT = the line that cuts the inside down (c) is left out ; cutc = the last c ; want = how many times its own size the inside would have had without the cut */')
sub('if(z>RHO*RHO*y) c=RHO*sqrt(y/z);','want=sqrt(z/(y+1e-300)); if(!NOCUT&&z>RHO*RHO*y) c=RHO*sqrt(y/z); cutc=c;')
sub('const double part=b->mineness*b->mineness;','const double part=b->mineness*b->mineness; if(RANDF) for(int m=0;m<M;m++) h[m]=.35*normal(b->r);')
open('e_howl.h','w',encoding='utf-8',newline='\n').write(s)
for f,src in (('prove','../prove.c'),('ring2','../../gear/ring2.c'),('illness','../../gear/illness.c')):
    c=open(src,encoding='utf-8').read(); c=c.replace('#define RING "howl.h"','#define RING "e_howl.h"').replace('#define RING "ring.h"','#define RING "e_howl.h"')
    i=c.index('int main('); j=c.index('k=LAW;',i); c=c[:j]+'if(getenv("RANDF")) RANDF=1; if(getenv("NOCUT")) NOCUT=1; '+c[j:]; open('e_'+f+'.c','w',encoding='utf-8',newline='\n').write(c)
for f in('held','wake','more','pace'): open(f+'.c','w',encoding='utf-8',newline='\n').write(open('../../doubt/howl/'+f+'.c',encoding='utf-8').read())
