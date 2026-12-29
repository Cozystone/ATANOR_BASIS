# gear3.h = ringc.h with these lines changed and no other.
#  - "strike when it is my turn and no answer is awaited" -> "strike when no answer is awaited"  (the line "somebody else sounds: the hand rests" is gone)
#  - what is struck: in its own turn all that the inside foretells, as before ; in somebody else's turn what the quick wires foretell less what the slow wires foretell already
#  - a stroke made in somebody else's turn is subtracted whole from what the inside hears, as the fidget always was
#  - only its own answer ends the waiting (before, any loud sound of others did ; it did not matter then, the hand was resting)
src=open('ringc_copy.h',encoding='utf-8').read()
def rep(a,b,cnt=1):
    global src
    assert src.count(a)==cnt,(a,src.count(a)); src=src.replace(a,b)
rep('#include "../loop5.h"','#include "../../loop5.h"')
rep('#define STAND 1.','''#define STAND 1.
#ifndef HANDGETS
#define HANDGETS(whole,settled) ((whole)-(settled))
#endif
#ifndef GEAR
#define GEAR 1                                                                                    /* 0 = the old ring: the hand rests while others sing */
#endif''')
rep('    if(b->mine&&b->wait<0){ b->wait=b->still=0;',
'''    double y[M]; { double Sx[N]; mul(b->l.S,b->l.x,Sx); for(int m=0;m<M;m++) y[m]=b->mine?f[m]:HANDGETS(f[m],g*dot(b->l.C[m],Sx)); }
    if(b->wait<0&&(GEAR||b->mine)){ b->wait=0; if(b->mine) b->still=0;''')
rep('A[i][M]=f[i]-tail; } solveM(A);','A[i][M]=y[i]-tail; } solveM(A);')
rep('xi[l]=mine?w->tremble*normal(b->r):0; a[l]+=xi[l];','if(mine){ xi[l]=w->tremble*normal(b->r); a[l]+=xi[l]; } else xi[l]=a[l];')
rep('int back=0; if(mine){','int back=0,tooth=0; if(mine){')
rep('back=ss>0&&rr>2*miss; }','back=tooth=ss>0&&rr>2*miss; }')
rep('if(back) b->wait=-1;','if(tooth||!GEAR&&back) b->wait=-1;')
rep('else back=ss>=w->theta*(ff<Me?ff:Me);','else { double hh=0; for(int m=0;m<M;m++) hh+=h[m]*h[m]; back=hh>=w->theta*(ff<Me?ff:Me); }')
open('gear3.h','w',encoding='utf-8',newline='\n').write(src)
