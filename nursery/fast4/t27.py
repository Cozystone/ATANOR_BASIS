# at one look a second the new nursery (fast4) and the old one (fast3) live the same lives, number for number.  python fast4/t27.py save (run it with fast3's engine first)
import sys, os; which = sys.argv[1]; sys.argv = sys.argv[:1]; sys.path.insert(0, os.path.abspath('fast3' if which == 'old' else 'fast4'))
import torch, engine as E
from engine import *
B = [1291, 1289, 3, 11, 267, 779]; M = len(B); th = E.born(range(1, M + 1)); g = torch.Generator(device=DEV).manual_seed(4); z_ = OFF['bind.weight'][0] if 'bind.weight' in OFF else th.shape[1]; q_ = th[:, :z_]; th[:, :z_] = q_ + .15 * torch.randn(q_.shape, generator=g, device=DEV) * q_.abs().mean();      # the same shaking for both layouts: the wires added later stand at the end
opts = torch.tensor(B, dtype=torch.int32, device=DEV); out = {}
if which == 'new': opts = opts | 2048 | int(os.environ.get('MORE', 0))      # time runs in the new ones; at one look a second it must change nothing
form = torch.tensor([[0 | 8 << 8 | 4 << 16 | 0 << 24, 0, 8 | 50 << 8, 10 | 0 << 8 | 10 << 16]] * M, dtype=torch.int32, device=DEV)
for tag, fl, fm, fo in (('reared', RECORD, 0., form), ('reared plain', RECORD, 0., None), ('exam held', RECORD | HID | GREEDY, .2, None), ('exam alone', RECORD | HID | GREEDY, 0., None), ('answer', RECORD | HID | ANSWER, .2, None), ('dice', RECORD | HID | DICE, 0., None)):
    Z = live(th, rooms([{k: 64 for k in KINDS}] * M), 17, flags=fl, opts=opts, floor=fm, form=fo); out[tag] = [z.cpu() for z in Z[:8]]
if which == 'old': torch.save(out, 'tmp/t27.pt')
else:
    old = torch.load('tmp/t27.pt')
    for tag in out: print(tag, '| ' + ' '.join('%s %.1e' % (nm, float((a.float() - b.float()).abs().max())) for nm, a, b in zip(('X', 'act', 'chance', 'worth', 'gain', 'marks', 'end', 'hand'), out[tag], old[tag])), '| right by room', [round(float(x), 3) for x in (out[tag][6].view(-1, 9, 64, 8)[..., 0].sum((0, 2)) / out[tag][6].view(-1, 9, 64, 8)[..., 1].sum((0, 2)).clamp(min=1))])
