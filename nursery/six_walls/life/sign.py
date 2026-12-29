"""one line of mine under the signatures of the board, everything else untouched.   python sign.py FILE_WITH_THE_LINE"""
import os, sys; B = 'D:/ATANOR-experiments/world-first/core/next/papers/walls/board.md'; s = open(B, encoding='utf-8', newline='').read(); nl = '\r\n' if '\r\n' in s else '\n'; new = open(sys.argv[1], encoding='utf-8').read().strip(); L = s.split(nl); assert not any(x.startswith(new[:12]) for x in L), 'signed already'
last = max(i for i, x in enumerate(L) if x.startswith('**') and '서명' in x[:40]); L.insert(last + 1, new); t = nl.join(L); assert len(t) == len(s) + len(new) + len(nl)
if open(B, encoding='utf-8', newline='').read() != s: raise SystemExit('somebody wrote meanwhile, try again')
open(B + '.life', 'w', encoding='utf-8', newline='').write(t); os.replace(B + '.life', B); print('signed after line', last + 1)
