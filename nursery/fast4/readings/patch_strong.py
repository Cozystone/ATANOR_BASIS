# gift 16777216 (12-25 08:56): a bite swallowed at once is felt like everything else, by the second: change / seconds, so a short look feels it as strongly as it is short.  It takes away the one exception in the sense of feeling
from pathlib import Path
p = Path('fast4/life.cu'); s = p.read_text(encoding='utf-8')
a = "PRESENT = 1048576 };"; assert s.count(a) == 1; s = s.replace(a, "PRESENT = 1048576, STRONG = 16777216 };      // STRONG: a bite swallowed at once is felt by the second like everything else (change / seconds)\n               ")
a = "wd.step(a, dt, e, rt, pr, al, feel, g);"; assert s.count(a) == 1; s = s.replace(a, a + " if (op & STRONG) feel = r / dt;"); p.write_text(s, encoding='utf-8', newline='\n')
