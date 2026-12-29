# seat na, 12-30: why does the naming room (9) lose under the new trust?  Which sheets know what a call means, and who is listened to at a call, old trust and new.   python why9.py N BRAIN..
import sys, os, time, math; ARG = sys.argv[1:]; sys.path[:0] = ['fast9', '.', 'gates', 'body', '../na_check']; sys.argv = ['x', '-']
import gift; import torch, plain_5 as J, anyroom as Y, infant2 as I; torch.set_num_threads(6); N, FILES = int(ARG[0]), ARG[1:]; OFF, ON = 1901858568, gift.OP; f = lambda x: ' '.join('%.2f' % float(v) for v in x); real = torch.einsum; TR = []
def spy(eq, *a):
    if eq == 'mng,mngqc,mnkgc->mnkq': TR.append(a[0][0].clone())
    return real(eq, *a)
@torch.no_grad()
def seen(p, op):      # trust at calls and at other looks
    TR.clear(); torch.einsum = spy; cl = []
    class Q(I.WORLDS['9']):
        def sense(s): super().sense(); cl.append(s.probe.clone())
    I.WORLDS['~'] = Q; r = Y.lives(p, [('~', N)], op, 881, True, floors=(.2,))['~'][0]; torch.einsum = real; c, t = torch.stack(cl), torch.stack(TR); return float(r[0]), t[c].mean(0), t[8:][~c[8:]].mean(0)
for F_ in FILES:
    q = J.load([F_]); on = {**q, 'bank.trust': q['bank.trust'].clone()}; on['bank.trust'][:, 0] = math.log(.3); one = J.load([F_] * 16)
    for g in range(16): one['bank.trust'][g, 1 + g] += 60.
    with torch.no_grad(): alone = Y.lives(one, [('9', N)], OFF, 881, True, floors=(.2,))['9'][0]
    a, b = seen(q, OFF), seen(on, ON); e = q['bank.ear'][0].sigmoid(); print(time.strftime('%H:%M:%S'), F_.split('/')[-1][:40], 'right at a call: old %.2f new %.2f' % (a[0], b[0])); [print('   ear', x, '              ', f(e[j])) for j, x in enumerate(('look ', 'place', 'lamp ', 'sound', 'past '))]
    print('   right at a call, that sheet alone', f(alone)); print('   listened to at a call:    old   ', f(a[1])); print('                             new   ', f(b[1])); print('   listened to at other looks: new ', f(b[2])); co = lambda x: float(torch.corrcoef(torch.stack([x, alone]))[0, 1]); print('   does who is heard at a call go with who knows it? old %.2f new %.2f' % (co(a[1]), co(b[1])), '| mean knowledge of who is heard: old %.3f new %.3f' % (float((a[1] * alone).sum()), float((b[1] * alone).sum())), flush=True)
