"""First reading of how2 (12-30 10:25, seat na, written before the brains are there).  Lines: night/calm/how_lines.txt as the lead has written them down at 10:21.
   Births and the taught copies through the two groups of guided_paid.py (what worked, against what failed), every count with its noise ; then 1 HANDS IT ON, 3 KEEPS IT ('at once' is read after the same eight rounds that come before the 24 looks), and besides led less unled.
   python -B ../na_check/how2_judge.py SHEET LIVES TAUGHT.pt [UNLED copies] [LED copies]      copies in the order of the births 4286 4283 4284 4285"""
import sys, os, math; ARG = sys.argv[1:]; sys.path[:0] = ['fast9', '.', 'gates', 'body', 'night/live']; sys.path.append('../na_check'); sys.argv = ['x', '-']; os.environ['FOOD'] = '1'
import torch, gift, anyroom as Y, how_rooms as H; I, E, J, DEV = Y.I, Y.E, Y.J, Y.DEV; OP = gift.OP; SHEET, N = int(ARG[0]), int(ARG[1]); torch.set_grad_enabled(False); COVERS, GAPS = 8, (8, 24)
if str(DEV) != 'cpu': torch.cuda.set_per_process_memory_fraction(1.6 / (torch.cuda.get_device_properties(0).total_memory / 2 ** 30))
t_ = open('../na_check/guided_paid.py', encoding='utf-8').read(); a, b = t_.index('def flat(z):'), t_.index('def count(first, cell):'); exec(t_[a:b]); a, b = t_.index('def paid('), t_.index("if '-minds' in ARG:"); exec(t_[a:b])
BIRTH = ['4286', '4283', '4284', '4285']; Z = torch.load(ARG[2], map_location='cpu', weights_only=False); GR = {'unled': [int(x) for x in ARG[3].split(',')], 'led': [int(x) for x in ARG[4].split(',')]} if len(ARG) > 4 else {'taught': list(range(min(4, len(Z))))}; SEEDS = (0, 1000, 5000, 7000)
def read(th):
    th[:, E.OFF['bank.trust'][0]] = math.log(.3); q = E.named(th); A = [paid(q, s) for s in SEEDS[:2]] ; B = [paid(q, s, True) for s in SEEDS[2:]]; m = lambda P, k: (sum(x[k] for x in P) / len(P))
    return dict(fed=m(A, ('fed', 4)), failed=m(A, ('failed', 4)), one=min(m(A, ('fed', 1)), m(A, ('failed', 1))), eight=min(m(A, ('fed', 8)), m(A, ('failed', 8))), free8=m(A, ('later', 8)), free24=m(A, ('later', 24)), led8=m(B, ('later', 8)), led24=m(B, ('later', 24)))
R = {(b, 'birth'): read(E.load([f'out/snap/one5_yIL892ADGHKNPRJm_{b}_u300.pt'])) for b in BIRTH}
for g, cs in GR.items():
    for b, c in zip(BIRTH, cs): R[b, g] = read(flat(Z[c:c + 1]))
se = (2 * .25 / N / len(SEEDS[:2])) ** .5; print(f"{N} lives a group, two sheets, sheet {SHEET} | noise of every count at most {se:.3f}\nbirth, arm      | just after the meal, just after the failure (4 rounds) : the smaller | the smaller after 1 , 8 rounds | after 8 , 24 looks with the hand led by lot | after 8 , 24 looks of her own"); [print(f"{b} {g:8s}   | {r['fed']:+.2f} {r['failed']:+.2f} : {min(r['fed'], r['failed']):+.2f} | {r['one']:+.2f} {r['eight']:+.2f} | {r['led8']:+.2f} {r['led24']:+.2f} | {r['free8']:+.2f} {r['free24']:+.2f}") for (b, g), r in R.items()]
for g in GR:
    L1 = [min(R[b, g]['fed'], R[b, g]['failed']) >= .40 and R[b, g]['fed'] - R[b, 'birth']['fed'] >= .20 and R[b, g]['failed'] - R[b, 'birth']['failed'] >= .20 for b in BIRTH]; L3 = [R[b, g]['led24'] >= .20 and R[b, g]['led24'] >= .5 * R[b, g]['eight'] for b in BIRTH]
    print(f"{g}: LINE 1 hands it on to the next cover {'YES' if sum(L1) >= 3 else 'no'} ({''.join('+' if x else '-' for x in L1)}) ; LINE 3 keeps it {'YES' if sum(L3) >= 3 else 'no'} ({''.join('+' if x else '-' for x in L3)})")
if 'led' in GR: d = [R[b, 'led']['led24'] - R[b, 'unled']['led24'] for b in BIRTH]; print(f"led less unled, after 24 looks: {' '.join(f'{x:+.2f}' for x in d)} , mean {sum(d) / 4:+.2f} (line +.15)")
