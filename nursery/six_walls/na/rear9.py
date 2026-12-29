# seat na, 12-30: is the loss in rooms 9 and I only a reading tuned to the old mixture?  The same brains live a little on in the rooms of childhood, once with the old trust and once with the new; same dice, same lives.   python rear9.py TAG MINUTES UPS LIVES LR DICE BRAIN..
import sys, os, time, math; ARG = sys.argv[1:]; sys.path[:0] = ['fast9', '.', 'gates', 'body', '../na_check']; sys.argv = ['x', '-']
import gift; import torch, plain_5 as J, engine as E, anyroom as Y, infant2 as I, roomLot as RL; DEV = I.DEV; torch.cuda.set_per_process_memory_fraction(3 / (torch.cuda.get_device_properties(0).total_memory / 2 ** 30))
TAG, MIN, UPS, B, LR, DICE, FILES = ARG[0], float(ARG[1]), int(ARG[2]), int(ARG[3]), float(ARG[4]), int(ARG[5]), ARG[6:]; CHILD = 'yIL892ADGHKNPRJm'; OFF, ON = 1901858568, gift.OP; M = len(FILES); f = lambda x: ' '.join('%.2f' % float(v) for v in x); t0 = time.time(); W = {}
for nm, op in (('old', OFF), ('new', ON)):
    th = E.load(FILES); a = E.OFF['bank.trust'][0]
    if op < 0: th[:, a] = math.log(.3)
    W[nm] = dict(th=th, opt=E.Adam(th), op=op, opts=torch.full((M,), op, dtype=torch.int32, device=DEV), g=torch.Generator(device=DEV).manual_seed(DICE))
@torch.no_grad()
def look(u):
    for nm, w in W.items():
        p = E.named(w['th']); x = Y.lives(p, [(k, 200 if k in '9I' else 60) for k in CHILD], w['op'], 515002, True, floors=(.2,)); keep = []
        class Q(RL.Lot):
            def start(s): super().start(); keep.append(s)
        I.WORLDS['~'] = Q; Y.lives(p, [('~', 300)], w['op'], 731555, True, floors=(.2,)); r = torch.stack(keep[0].right).float().view(64, M, 300).mean(2)[32:].mean(0)
        print(time.strftime('%H:%M:%S'), TAG, u, nm, 'trust | childhood', f(torch.stack([x[k][0] for k in CHILD]).mean(0)), '| room 9', f(x['9'][0]), '| room I', f(x['I'][0]), '| room 2', f(x['2'][0]), '| never lived pairs', f(r), '| sharp', f(w['th'][:, E.OFF['bank.trust'][0]].exp()), flush=True)
print(time.strftime('%F %H:%M:%S'), 'START', ARG, flush=True); look(0); u = 0
while u < UPS and time.time() - t0 < MIN * 60:
    u += 1
    for nm, w in W.items():
        with torch.no_grad(): torch.manual_seed(DICE * 1000 + u); _, Z = Y.lives(E.named(w['th']), [(k, B // 16) for k in CHILD], w['op'], DICE * 100000 + u, act=True, floors=(0., .2), rec=True)
        E.learn(w['th'], w['opt'], Z, w['g'], opts=w['opts'], gam=.95, lr=LR); del Z
    if u % 10 == 0: look(u)
print(f'{u / (time.time() - t0) * 60:.1f} updates a minute each'); [torch.save({k: v[m].clone().cpu() for k, v in E.named(w['th']).items()}, f'../na_check/{TAG}_{nm}_{m}.pt') for nm, w in W.items() for m in range(M)]; print(time.strftime('%H:%M:%S'), 'END', TAG, flush=True)
