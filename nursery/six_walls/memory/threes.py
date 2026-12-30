"""threes.py LIVES   (seat 기억, 12-30 09:50)   numpy, no brain, rooms of share_error.py: what if the memory also had voices that hear THREE clues at once?  All of them from the start, or one made only when the pairs keep missing."""
import sys, itertools, numpy as np; MINE = int(sys.argv[1]) if len(sys.argv) > 1 else 500; sys.argv = ['x', '1']; exec(open('WORK/memory_seat/lumps.py', encoding='utf-8').read().split("if __name__ == '__main__'")[0].split('"""', 2)[2].replace("N = int(A_[0]) if A_ else 1500", "N = 1")); N = MINE
TRI = [t((''.join('SCPLNB'[i] for i in z), 1.)) for z in itertools.combinations(range(6), 3) if not set(z) <= {3, 4, 5}]
HERS3 = [t(('SCP', 1.)), t(('SPN', .5), ('CPN', .5)), t(('SPL', .5), ('CPL', .5)), t(('SPB', .5), ('CPB', .5)), t(('SCN', 1.)), t(('SCL', 1.)), t(('SCB', 1.)), t(('SLN', .5), ('CLN', .5)), t(('PLN', 1.)), t(('SNB', .5), ('CNB', .5)), t(('PNB', 1.))]
R = {k: rooms(three, N, np.random.default_rng(5)) for k, three in NAMES.items()}; print('lives', N, flush=True)
def row(name, **z): v = [live3(*R[k], g=np.random.default_rng(1), **z) for k in NAMES]; print(f'{name:66s}', ' '.join('%.3f' % x for x in v), '| mean %.3f' % (sum(v) / 6), flush=True)
right = lambda k: [t((NAMES[k] if False else ''.join(sorted(NAMES[k], key='SCPLNB'.index)), 1.))]
for lr, c_, say in ((.4, 0., 'writes .4'), (.4, 2., 'counts')):
    row(f'her ten voices, {say}', V_=HERS, lr=lr, count=c_)
    row(f'her ten and eleven that hear three, {say}', V_=HERS + HERS3, lr=lr, count=c_)
    row(f'only the eleven that hear three, {say}', V_=HERS3, lr=lr, count=c_)
    row(f'twelve pairs and nineteen threes apart, {say}', V_=SPLIT + TRI, lr=lr, count=c_)
    row(f'her ten and eleven that hear three, {say}, sharp 60', V_=HERS + HERS3, lr=lr, count=c_, sharp=60.)
    row(f'her ten and eleven that hear three, {say}, sharp 15', V_=HERS + HERS3, lr=lr, count=c_, sharp=15.)
v = [live3(*R[k], g=np.random.default_rng(1), V_=right(k), lr=.4, count=2.) for k in NAMES]; print(f'{"only the right three, told, counts":66s}', ' '.join('%.3f' % x for x in v), '| mean %.3f' % (sum(v) / 6)); v = [live3(*R[k], g=np.random.default_rng(1), V_=right(k), lr=.8) for k in NAMES]; print(f'{"only the right three, told, writes .8":66s}', ' '.join('%.3f' % x for x in v), '| mean %.3f' % (sum(v) / 6))
