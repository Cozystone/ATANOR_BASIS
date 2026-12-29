# builds gear.h out of ringc.h : only the lines named here differ
src=open('ringc_copy.h',encoding='utf-8').read()
def rep(a,b,cnt=1):
    global src
    assert src.count(a)==cnt,(a,src.count(a)); src=src.replace(a,b)
rep('#include "../loop5.h"','#include "../../loop5.h"')
# what moves the hand while somebody else sings : quick wires less slow ones (excitation less the inhibition that has settled).  In its own turn as before.
rep('    if(b->mine&&b->wait<0){ b->wait=b->still=0;',
'''    double y[M]; { double Sx[N]; mul(b->l.S,b->l.x,Sx); for(int m=0;m<M;m++) y[m]=b->mine?f[m]:HANDGETS(f[m],g*dot(b->l.C[m],Sx)); }
    if(b->mine?b->wait<0:GEAR){ if(b->mine) b->wait=b->still=0;''')
rep('A[i][M]=f[i]-tail; } solveM(A);','A[i][M]=y[i]-(b->mine?tail:0); } solveM(A);')
rep('xi[l]=mine?w->tremble*normal(b->r):0; a[l]+=xi[l];','if(mine){ xi[l]=w->tremble*normal(b->r); a[l]+=xi[l]; } else xi[l]=a[l];')
rep('#define STAND 1.','''#define STAND 1.
#ifndef GEAR
#define GEAR 1                                                                                    /* 0 = the ring with the cut, as it was: the hand rests while others sing */
#endif
#ifndef HANDGETS
#define HANDGETS(whole,settled) ((whole)-(settled))
#endif''')
rep('else back=ss>=w->theta*(ff<Me?ff:Me);','else { double hh=0; for(int m=0;m<M;m++) hh+=h[m]*h[m]; back=hh>=w->theta*(ff<Me?ff:Me); }')
open('gear.h','w',encoding='utf-8',newline='\n').write(src)
