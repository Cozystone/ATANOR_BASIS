"""Writes only the cell of speech on the shared board (three lines), read and replaced in one stroke."""
import sys, os
B = 'D:/ATANOR-experiments/world-first/core/next/papers/walls/board.md'; new = open(sys.argv[1], encoding='utf-8').read().strip().splitlines(); assert 1 <= len(new) <= 3, len(new)
t = open(B, encoding='utf-8', newline='').read(); nl = '\r\n' if '\r\n' in t else '\n'; L = t.split(nl); a = next(i for i, l in enumerate(L) if l.startswith('## 5 ')); b = next(i for i in range(a + 1, len(L)) if L[i].startswith('## ')); L[a + 1:b] = new + ['']
open(B + '.speech', 'w', encoding='utf-8', newline='').write(nl.join(L)); os.replace(B + '.speech', B); print(nl.join(L[a:a + 5]))
