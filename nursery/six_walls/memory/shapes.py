import sys, os; os.chdir('WORK/nursery'); sys.dont_write_bytecode = True; sys.path[:0] = ['fast9', '.', 'gates', 'body', 'tmp']; sys.argv = ['x', '-']
import torch, anyroom as Y
E = Y.E; P = max(b for a, b, s in E.OFF.values()); row, col, part = (torch.zeros(P, dtype=torch.long) for _ in range(3)); r0 = c0 = 0; names = []
for i, (k, (a, b, s)) in enumerate(E.OFF.items()): z = torch.arange(b - a); w = s[-1] if len(s) > 1 else 1; row[a:b] = r0 + z // w; col[a:b] = c0 + z % w; part[a:b] = i; r0 += (b - a + w - 1) // w; c0 += w; names.append((k, a, b, tuple(s)))
torch.save(dict(row=row, col=col, part=part, names=names), '../memory_seat/shapes.pt'); print(P, r0, c0)
