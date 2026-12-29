# gear2.h = gear.h with one more line taken out: "only when the hand has been still for 8 looks does the inside learn" (and the clock that counted those looks).
# In somebody else's turn the inside takes in what is left when ALL its own strokes are subtracted, so it need not wait for the hand to be still.
src=open('gear.h',encoding='utf-8').read()
def rep(a,b,cnt=1):
    global src
    assert src.count(a)==cnt,(a,src.count(a)); src=src.replace(a,b)
rep('    if(b->still<LAGS) b->still++; if(b->wait>=0','    if(b->wait>=0')
rep('if(b->mine) b->wait=b->still=0;','if(b->mine) b->wait=0;')
rep('h[m]=s[m]-v; oo+=q[m]*q[m];','h[m]=mine?s[m]-v:q[m]; oo+=q[m]*q[m];')
rep('    const int world=b->still>=LAGS;\n','')
rep('if(!back&&!world){ took=-1; return 0; }','if(!back&&mine){ took=-1; return 0; }')
rep('const int other=back&&world;','const int other=back&&!mine;')
rep('int mine,wait,still;','int mine,wait;')
open('gear2.h','w',encoding='utf-8',newline='\n').write(src)
