"""old_side.py SHEET LIVES KINDS FILE[:copies] ..   (seat 기억, 12-30 11:20)  night/strict/two_counts.py's own count (the childhood), copies side by side instead of one after the other.  CARD=1: on the card.  Prints knows, the mean over the kinds, over the first brain named, and the kind that lost most."""
import sys, os, time; ARG = sys.argv[1:]; S = 'WORK/'; os.environ.get('CARD') == '1' or os.environ.update(CPU='1', CUDA_VISIBLE_DEVICES='-1'); [os.environ.setdefault(k, v) for k, v in dict(FOOD='1', GIFTDIR='pair_three', PAIRS='1', SHEETS='16', MET='1', AWAKE='0', LETNUM='1.33,.23,.836', ROOMFILES='roomLot,roomTie,three_clues').items()]; os.chdir(S + 'nursery'); sys.path[:0] = ['fast9', '.', 'gates', 'body', 'night/live', 'night/strict']; sys.path.append('../na_check'); sys.argv = ['x', '-']
sys.stdout.reconfigure(encoding='utf-8'); sys.path.append('../memory_seat')
from same_lives import same
import gift, torch, numpy as np, plain_5 as J, own_cpu, two_counts as T2; own_cpu.mend(T2)
for x in os.environ['ROOMFILES'].split(','): x and __import__(x)
torch.set_num_threads(int(os.environ.get('TH', 6))); torch.set_grad_enabled(False); SHEET, N, KINDS = int(ARG[0]), int(ARG[1]), ARG[2]; assert not set(KINDS) & set('CESlc7jnqv㉦㉧㉨㉩㉪㉫㉬㉭㉮㉯㉰㉱㉲㊆㊇㊈㊉㊊㊋㊌㊍㊎㊏㊐㊑㊒'); BY = int(os.environ.get('BY', 12)); base = None; t0 = time.time()
def asked(z, k):
    with same(len(z), N): return T2.count(T2.E.named(z), [(k, N)], SHEET)[k]
torch.cuda.is_available() and torch.cuda.set_per_process_memory_fraction(2.5 / (torch.cuda.get_device_properties(0).total_memory / 2 ** 30))
for f_ in ARG[3:]:
    f, *c = f_.split(':'); z = torch.load(f, map_location='cpu', weights_only=False); th = T2.flat(z) if isinstance(z, list) else T2.E.load([f]); c = [int(x) for x in c[0].split(',')] if c else list(range(len(th))); th = th[c]; th[:, T2.E.OFF['bank.trust'][0]] = float(np.log(.3)); K = torch.zeros(len(th), len(KINDS)); R = torch.zeros(len(th), len(KINDS))
    for j, k in enumerate(KINDS):
        for i in range(0, len(th), BY): q = asked(th[i:i + BY], k); K[i:i + BY, j] = q[1].cpu(); R[i:i + BY, j] = q[2].cpu()
    base = K[0].clone() if base is None else base; print('==', '/'.join(f.replace('\\', '/').split('/')[-2:]), f'({time.time() - t0:.0f} s)')
    for m in range(len(th)): d = K[m] - base; j = int(d.argmin()); print(f'copy {c[m]:2d} | ' + ' '.join(f'{k}{x:.2f}' for k, x in zip(KINDS, K[m])) + f' | mean knows {K[m].mean():.3f} over the first {d.mean():+.4f}, most lost {KINDS[j]} {d[j]:+.3f}', flush=True)
print('END')
