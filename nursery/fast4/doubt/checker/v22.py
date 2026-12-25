# the twin whose own memory (core, both sheets) is emptied before every look while the given notebooks stay, once more with the independent judge (slow5), processor, all sixteen practice infants, one look a second
import os, sys
os.environ['CUDA_VISIBLE_DEVICES'] = '-1'; sys.dont_write_bytecode = True
NUR = 'D:/claude-tmp/claude/s/395610002517/scratchpad/nursery'; sys.path[:0] = [NUR + '/tmp', NUR + '/tmp/g3sec/judge']; sys.argv = sys.argv[:1]
import torch, g3sec_by_second as B, slow5 as S
torch.set_num_threads(6); os.chdir(NUR); Pl = S.Pl; old = Pl.beat; KEEP = [True]
def beat(p, look, store, lamp, sound, felt, st, opts, el=None): return old(p, look, store, lamp, sound, felt, st if KEEP[0] else (torch.zeros_like(st[0]), torch.zeros_like(st[1]), st[2], st[3]), opts, el)
Pl.beat = beat
for r, line in (('D', .754), ('A', .883), ('P', .6175), ('R', .841)):
    out = {}
    for nm, k, wipe in (('as it is', True, False), ('own memory emptied, notebooks stay', False, False), ("the record's wiped twin", True, True)):
        KEEP[0] = k; q = []
        for b0, op in ((4271, 18352385), (4275, 18353409), (4279, 18353417), (4283, 18615561)): p = Pl.load([f'out/snap/tp_ADGHKNPR_{b}_u600.pt' for b in range(b0, b0 + 4)]); hit, ask, w = S.judge(p, r, 500, 1055, op, 1., wipe=wipe); q += [S.share(hit[m], ask[m])[0] for m in range(4)]
        v = torch.tensor(q); print(f'room {r}, {nm:36s} mean {float(v.mean()):.3f} (se {float(v.std() / 4):.3f}), at or over the line {line}: {int((v >= line).sum())} of 16 |', ' '.join(f'{x:.2f}' for x in q), flush=True)
