# gear6n.h : the drawing with its two silent changes of the stillness line taken back: ANY stroke counts as movement again (as in the ring of the year), and the hand strikes again after PAUSE looks (one number, both turns)
s = open('gear6.h', encoding='utf8').read()
def rep(a, b):
    global s
    assert s.count(a) == 1, (s.count(a), a); s = s.replace(a, b)
rep('#define LT (L*LAGS)', '#ifndef PAUSE\n#define PAUSE 16\n#endif\n#define LT (L*LAGS)')
rep('++b->wait>=LAGS) b->wait=-1;', '++b->wait>=PAUSE) b->wait=-1;')
rep('if(b->mine) b->still=0;', 'b->still=0;')
rep('int back=0,tooth=0; if(mine){ double c[L]', 'int back=0,tooth=0; if(mine){ if(b->wait<LAGS){ double c[L]')
rep('back=tooth=ss>0&&rr>2*miss; }', 'back=tooth=ss>0&&rr>2*miss; } }')
open('gear6n.h', 'w', encoding='utf8').write(s)
