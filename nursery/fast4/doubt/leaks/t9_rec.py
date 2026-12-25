# does anything the infant can see (things, sound, lamp; not the belly, not what it felt) tell the right answer without any experience?  Also: do the exam's sets share anything with the lived ones?
from kit import *
import numpy as np
th, op = brains([4271]); out = {}
for tag, fl in (('exam', HID), ('lived', 0)):
    for r in 'ADGHKNPR':
        n = 24000 if r == 'G' else 6000; z = livex(th, rooms([{r: n}]), 700 + ord(r), flags=fl | ANSWER | RECORD, opts=op, gap=1., T=64); X, a, mk = z['X'][0], z['a'][0], z['mk'][0]; pr = ((mk & 4) > 0) & ((mk & 1) > 0); i = pr.nonzero(); g = torch.randperm(len(i), generator=torch.Generator().manual_seed(1))[:60000].to(DEV); i = i[g]; out[tag, r] = (X[i[:, 0], i[:, 1], :34].cpu(), a[i[:, 0], i[:, 1]].long().cpu(), i[:, 1].cpu())
        f = X[0]; best = a[0].long(); out[tag, r + '0'] = (f[:, :34].cpu(), best.cpu(), torch.arange(n)); del z
torch.save(out, MINE / 't9.pt')
ti, tn = TI.cpu().numpy(), TN.cpu().numpy(); print('table sizes', tn.tolist())
q0, q1 = ti[:tn[6]].reshape(-1, 4)[:tn[0]], ti[tn[6]:tn[6] + 4 * tn[1]].reshape(-1, 4); d0, d1 = ti[tn[8]:tn[8] + tn[2]], ti[tn[9]:tn[9] + tn[3]]; w0, w1 = ti[tn[10]:tn[10] + tn[4]], ti[tn[11]:tn[11] + tn[5]]
said = lambda q: {(a, b) for a, b, *_ in q.tolist()}; others = lambda q: {(x, b) for a, b, x, y in q.tolist()} | {(a, y) for a, b, x, y in q.tolist()} | {(x, y) for a, b, x, y in q.tolist()}
print('H: pairs said, lived', sorted(said(q0)), 'exam', sorted(said(q1)), 'in both', sorted(said(q0) & said(q1))); print('   exam pairs shown beside the right one in the lived room:', sorted(said(q1) & others(q0)))
print('P: directions lived', d0.tolist(), 'exam', d1.tolist(), 'in both', sorted(set(d0.tolist()) & set(d1.tolist()))); print('D: wirings lived', w0.tolist(), 'exam', w1.tolist(), 'in both', sorted(set(w0.tolist()) & set(w1.tolist())))
D_ = TF.cpu().numpy()[144:].reshape(-1, 8); c = D_ @ D_.T; print('P: largest likeness (cosine) of each exam direction with a lived one', [round(float(max(c[i, j] for j in d0)), 2) for i in d1], ' among lived ones', [round(float(max(c[i, j] for j in d0 if j != i)), 2) for i in d0][:8])
