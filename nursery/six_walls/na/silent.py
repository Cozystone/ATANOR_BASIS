"""Do meaningless sounds stand in the way of what she has learnt in silent rooms? (12-30 09:40, seat na)   k p r w have no sound at all, in the stairs somebody always sounds.  The same rooms with a sound that means nothing, and the stairs ㊁ (shape colour place: the sound means nothing there) without it.  Birth beside the copies that lived w (door1/d32: 0 4 lived, 1 5 with the wiped day).
   python ../na_check/silent.py LIVES SHEET BRAIN..      (from nursery)"""
import sys, os, math, time; ARG = sys.argv[1:]; sys.path[:0] = ['fast9', '.', 'gates', 'body', 'night/strict', 'night/live', '../na_check']; sys.argv = ['x', '-']; os.environ['FOOD'] = '1'; import torch, own_cpu, two_counts as T2, same_lives as SL; own_cpu.mend(T2); torch.set_num_threads(int(os.environ.get('TH', 8))); [__import__(x) for x in os.environ.get('ROOMFILES', '').split(',') if x]; t0 = time.time(); I, DEV = T2.I, T2.DEV; import roomLot as RL
if str(DEV) != 'cpu': torch.cuda.set_per_process_memory_fraction(3 / (torch.cuda.get_device_properties(0).total_memory / 2 ** 30))
def sounding(k):      # the same room, only somebody says one of three things at every look and it means nothing
    B = I.WORLDS[k]
    class Loud(B):
        def start(s): super().start(); s.din = 1.2 * RL.frame(s, 3, 8) if not hasattr(s, 'codes') or not torch.is_tensor(s.codes) else s.codes
        def sense(s): super().sense(); s.sound = s.din[s.i, s.ri(3, s.n)]
    return Loud
def still(k):
    class Still(I.WORLDS[k]):
        def sense(s): super().sense(); s.sound = torch.zeros_like(s.sound)
    return Still
NEW = dict(zip('ⓚⓟⓡⓦ', 'kprw'))
for a, b in NEW.items(): I.WORLDS[a] = sounding(b); I.FLOOR[a] = I.FLOOR.get(b, 1 / 3)
I.WORLDS['ⓢ'] = still('㊁'); I.FLOOR['ⓢ'] = I.FLOOR.get('㊁', 1 / 3)
def brain(x): p = x.rsplit(':', 1); z = torch.load(p[0] if len(p) == 2 and p[1][0].isdigit() else x, map_location='cpu', weights_only=False); z = T2.flat(z) if isinstance(z, list) else T2.E.load([p[0]]); return z[[int(j) for j in p[1].split(',')]] if len(p) == 2 and p[1][0].isdigit() else z[:1]
th = torch.cat([brain(x) for x in ARG[2:]]).to(DEV); th[:, T2.E.OFF['bank.trust'][0]] = math.log(.3); n = int(ARG[0]); p = T2.E.named(th); f = lambda y, s='%.3f': ' '.join(s % float(q) for q in y); print(f'{len(th)} brains, the first is birth | {n} lives, sheet {ARG[1]} | had to take one | gain over birth', flush=True)
for a, b, what in [(b, a, 'silent ; with a meaningless sound') for a, b in NEW.items()] + [('㊁', 'ⓢ', 'with its meaningless sound ; silent')]:
    x, y = (SL.count(T2, p, [(k, n)], int(ARG[1]), together=max(1, 6000 // n))[k][1] for k in (a, b)); print(f'{a} {what}: {f(x)} ; {f(y)} | {f(x[1:] - x[0], "%+.3f")} ; {f(y[1:] - y[0], "%+.3f")}   ({time.time() - t0:.0f} s)', flush=True)
