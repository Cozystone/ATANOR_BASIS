# grown brains, exam scores: fast exam, plain judge, and what the old exam wrote down
import sys, time; sys.path.insert(0, 'fast'); sys.argv = ['x', 'chk']
from pathlib import Path
Path('fast/runs/chk.txt').write_text('ups=1\nfullplain 101 ADGHKNPR\nfullplain 102 ADGHKNPR\n')
import rear as RR, plain as PL, torch, json
from engine import load, KINDS
fs = ['out/inffullplain-corr_ADGHKNPR_101.pt', 'out/inffullplain-corr_ADGHKNPR_102.pt']; t = time.time(); x = RR.exam(load(fs), 4096, 5); torch.cuda.synchronize(); print('fast exam', round(time.time() - t, 2), 's'); t = time.time(); y = PL.exam(PL.load(fs), 'ADGHKNPR', 1024, 7, 0); print('plain exam', round(time.time() - t, 1), 's')
for m, s in enumerate((101, 102)):
    old = json.load(open(f'out/inffullplain-corr_ADGHKNPR_{s}.json'))[-1]
    for k in 'ADGHKNPR': o = (old['hidden_fed'][k], old['hidden_fed_wiped'][k]) if k != 'H' else (old['hidden']['H'], max(old['hidden_silent']['H'], old['hidden_swapped']['H'])); print(s, k, 'old %.3f/%.3f' % o, '| fast %.3f/%.3f' % tuple(x[k][m, :2]), '| plain %.3f/%.3f' % (y[k][0][m], y[k][1][m]))
    print(s, 'misled: fast %.3f plain %.3f' % (x['G'][m, 4], y['misled'][m]))
