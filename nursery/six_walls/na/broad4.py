# seat na, 12-30: broad3.py's rooms only, eight kinds at once: childhood and the rooms nobody lived in, by the first way of counting (resting = wrong), and the share of rests beside it.      PAIRS=1 GIFTDIR=pair_gift SHEETS=16 [OLDTRUST=1] python broad4.py N TAG BRAIN..
import sys, os, math, time, json; ARG = sys.argv[1:]; sys.path[:0] = ['fast9', '.', 'gates', 'body', '../na_check']; sys.argv = ['x', '-']
import gift; import torch, plain_5 as J, anyroom as Y, roomLot as RL, infant2 as I, drawrooms, roomsX, roomO; N, TAG, FILES = int(ARG[0]), ARG[1], ARG[2:]; M = len(FILES); CHILD = 'yIL892ADGHKNPRJm'; f = lambda x: ' '.join('%.3f' % float(v) for v in x); UN = [k for k in I.WORLDS if k not in CHILD + '~' and ord(k) < 0x2000 and k not in 'zl']; torch.set_num_threads(int(os.environ.get('TH', 6)))
if I.DEV != 'cpu' and torch.cuda.is_available(): torch.cuda.set_per_process_memory_fraction(3 / (torch.cuda.get_device_properties(0).total_memory / 2 ** 30))
OLD = bool(os.environ.get('OLDTRUST')); ON = 1901858568 if OLD else gift.OP; p = J.load(FILES); OLD or p['bank.trust'][:, 0].fill_(math.log(.3)); print(time.strftime('%H:%M:%S'), TAG, 'old trust' if OLD else 'food', 'sheets', J.GB, 'patches', getattr(J, 'PAT', None), 'whole', J.WHOLE, 'lives', N, 'never lived', len(UN), flush=True); R = {}; ks = list(CHILD) + UN; G = int(os.environ.get('GROUP', 8))
for i in range(0, len(ks), G):
    with torch.no_grad(): r = Y.lives(p, [(k, N) for k in ks[i:i + G]], ON, 515002 + i, True, floors=(.2,))
    R.update({k: r[k][0].cpu() for k in ks[i:i + G]}); print('   ', time.strftime('%H:%M:%S'), i + G, 'rooms', end='\r')
print()
for nm, q in (('childhood', list(CHILD)), ('never lived', UN)): print(f'  {nm} {len(q)} rooms', f(torch.stack([R[k] for k in q]).mean(0)), time.strftime('%H:%M:%S'), flush=True)
json.dump({'rooms': {k: v.tolist() for k, v in R.items()}}, open(f'../na_check/whole/{TAG}.json', 'w')); o = os.environ.get('AGAINST')
if o:
    o = json.load(open(f'../na_check/whole/{o}.json'))['rooms']
    for nm, q in (('childhood', CHILD), ('never lived', UN)): d = {k: R[k] - torch.tensor(o[k]) for k in q if k in o}; z = torch.stack(list(d.values())); av = sorted((float(v.mean()), k) for k, v in d.items()); print(f'  against the old self, {nm}: mean', ' '.join('%+.3f' % float(v) for v in z.mean(0)), '| worst single', ' '.join('%s %+.2f' % (ascii(list(d)[int(z[:, m].argmin())]), float(z[:, m].min())) for m in range(M)), '| below -.05:', int((z < -.05).sum()), 'of', z.numel(), '| above +.05:', int((z > .05).sum()), '| worst on the mean of brains', ' '.join('%s %+.2f' % (ascii(k), v) for v, k in av[:5]), '| best', ' '.join('%s %+.2f' % (ascii(k), v) for v, k in av[-5:]), flush=True)
print(time.strftime('%H:%M:%S'), 'END', flush=True)
