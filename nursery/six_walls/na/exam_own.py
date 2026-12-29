"""The exam as it is (an empty mind, one room, 64 looks), with and without the two laws of putting down (12-30 08:25, seat na): do they hurt what she has?   python ../na_check/exam_own.py KINDS LIVES SHEET ARMS BRAIN..        prints, for every room, had she to take one / by the hand, mean over the brains, and brain by brain where a law moves a room by more than .02"""
import sys, os, math, time; ARG = sys.argv[1:]; sys.path[:0] = ['fast9', '.', 'gates', 'body', 'night/strict', 'night/live', '../na_check']; sys.argv = ['x', '-']; os.environ['FOOD'] = '1'; import own_cpu, two_counts as T2, torch, organs; own_cpu.mend(T2); [__import__(x) for x in os.environ.get('ROOMFILES', '').split(',') if x]; torch.set_num_threads(int(os.environ.get('TH', 8))); t0 = time.time()
if str(T2.DEV) != 'cpu': torch.cuda.set_per_process_memory_fraction(3 / (torch.cuda.get_device_properties(0).total_memory / 2 ** 30))
KINDS, N, SHEET, ARMS, FILES = ARG[0], int(ARG[1]), int(ARG[2]), ARG[3].split(','), ARG[4:]; import same_lives as SL; assert not set(KINDS) & set('CESl7cjnqv㉦㉧㉨㉩㉪㉫㉬㉭㉮㉯㉰㉱㉲㊆㊇㊈㊉㊊㊋㊌㊍㊎㊏㊐㊑㊒')
th = torch.cat([T2.E.load([x]) for x in FILES]); th[:, T2.E.OFF['bank.trust'][0]] = math.log(.3); p = T2.E.named(th); out = {}; f = lambda x: '%.3f' % float(x)
for a in ARMS:
    organs.wear(T2.J, a)
    for k in KINDS: out[a, k] = SL.count(T2, p, [(k, N)], SHEET, together=max(1, min(len(th), 8000 // N)))[k].cpu()
    print(f'{a:9s} read, {time.time() - t0:.0f} s | a door noticed, a look: {T2.J.worn["sum"] / max(1, T2.J.worn["n"]):.4f}', flush=True)
print('had she to take one (by the hand) | ' + ' | '.join(ARMS))
for k in KINDS: print(k, ' | '.join(f'{f(out[a, k][1].mean())} ({f(out[a, k][0].mean())})' for a in ARMS), ' ; brain by brain: ' + ' '.join(f'{a}[' + ' '.join('%+.02f' % float(x) for x in out[a, k][1] - out[ARMS[0], k][1]) + ']' for a in ARMS[1:]) if any(abs(float((out[a, k][1] - out[ARMS[0], k][1]).mean())) > .02 for a in ARMS[1:]) else '')
for i, nm in ((1, 'had she to take one'), (0, 'by the hand')): print(f'mean of {len(KINDS)} rooms, {nm}: ' + ' | '.join(f(torch.stack([out[a, k][i].mean() for k in KINDS]).mean()) for a in ARMS) + ' ; brain by brain ' + ' | '.join(' '.join(f(x) for x in torch.stack([out[a, k][i] for k in KINDS]).mean(0)) for a in ARMS))
print(time.strftime('%X'), 'END')
