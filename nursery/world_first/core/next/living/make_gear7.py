# gear7.h = gear6.h, but what is taken off the hand is not what the trusted slow wires S foretell ; it is V, a third set that simply follows W, slowly, whatever W has learnt (inhibition follows excitation).  One set of wires more, one constant more (HALFV).
src=open('gear6.h',encoding='utf-8').read()
def rep(a,b,cnt=1):
    global src
    assert src.count(a)==cnt,(a,src.count(a)); src=src.replace(a,b)
rep('typedef struct { Loop l; double D[M][LT]','typedef struct { Loop l; double V[N][N]; double D[M][LT]')
rep('mul(b->l.S,b->l.x,Sx);','mul(b->V,b->l.x,Sx);')
rep('b->mine=1; b->wait=-1; }','b->mine=1; b->wait=-1; memcpy(b->V,b->l.W,sizeof b->V); }')
rep('    if(cut&MEMORY) memset(b->l.W,0,sizeof b->l.W);','    if(cut&MEMORY) memset(b->l.W,0,sizeof b->l.W);\n    if(learn&&++b->follow%64==0){ const double z=1-pow(.5,64/HALFV); double*V0=b->V[0]; const double*W0=b->l.W[0]; for(int i=0;i<N*N;i++) V0[i]+=z*(W0[i]-V0[i]); }')
rep('int mine,wait,still;','int mine,wait,still; unsigned follow;')
rep('#define STAND 1.','#define STAND 1.\n#ifndef HALFV\n#define HALFV 1000.\n#endif')
open('gear7.h','w',encoding='utf-8',newline='\n').write(src)
