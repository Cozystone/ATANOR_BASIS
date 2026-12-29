# gear6p.h : gear6n.h, and the words "somebody else's turn" moved from the stillness line (where the drawing put them unsaid) to the place where the inside goes on without an answer
s = open('gear6n.h', encoding='utf8').read(); a = 'const int world=b->still>=LAGS;'; assert s.count(a) == 1
open('gear6p.h', 'w', encoding='utf8').write(s.replace(a, 'const int world=!mine&&b->still>=LAGS;'))
