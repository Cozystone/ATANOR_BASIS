# gear4.h = gear3.h with the stillness line taken out too: the inside learns whenever somebody else is heard, from what is left when ALL its own strokes are subtracted ; no clock of stillness
src=open('gear3.h',encoding='utf-8').read()
def rep(a,b,cnt=1):
    global src
    assert src.count(a)==cnt,(a,src.count(a)); src=src.replace(a,b)
rep('    if(b->still<LAGS) b->still++; if(b->wait>=0','    if(b->wait>=0')
rep('{ b->wait=0; if(b->mine) b->still=0;','{ b->wait=0;')
rep('h[m]=s[m]-v; oo+=q[m]*q[m];','h[m]=mine?s[m]-v:q[m]; oo+=q[m]*q[m];')
rep('    const int world=b->still>=LAGS;\n','')
rep('if(!back&&!world){ took=-1; return 0; }','if(!back&&mine){ took=-1; return 0; }')
rep('const int other=back&&world;','const int other=back&&!mine;')
rep('int mine,wait,still;','int mine,wait;')
open('gear4.h','w',encoding='utf-8',newline='\n').write(src)
# gear5.h = gear3.h, but no "in somebody else's turn" in what the hand gets: the settled part is taken off in proportion to how much of what is heard is not its own (O, the running mean that judges the turn, against the same whisper)
src=open('gear3.h',encoding='utf-8').read()
rep('y[m]=b->mine?f[m]:HANDGETS(f[m],g*dot(b->l.C[m],Sx)); }','y[m]=f[m]-lam*g*dot(b->l.C[m],Sx); }')
rep('double y[M]; { double Sx[N];','double y[M]; { const double lam=b->O<w->theta*Me?b->O/(w->theta*Me):1; double Sx[N];')
open('gear5.h','w',encoding='utf-8',newline='\n').write(src)
