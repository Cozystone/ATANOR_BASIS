"""(lead, 12-30 11:27)  HOW MANY PARTS, AND WHAT IS EACH WORTH?   For the founder's question («부품이 창발의 방식이라고 하기 좋나? 지금 부품이 몇개정도지? 부품수 제한은 있나»).  The home child's body (OP 1901858568), four births.
Working parts of the brain: the core (176 cells) ; the choosing head ; first sheet ; second sheet ; the joined sheets (sixteen, one part) ; the map of where an act leads ; the forecast of what is to come (used in learning only).
Dead wires: groups that stand in the file but that no switch lets speak: after, gain, back, ask, past, bind, beat, gate2.  Shown dead by filling them with noise: nothing she does may change.
Cuts (the part is made deaf to the choosing head, nothing else is touched): S1 S2 BANK MAP CORE(its direct word to the head ; it goes on writing the sheets) and NOISE in all dead wires.
Writes night/calm/cut/parts.pt : births 4286 4283 4284 4285, each: whole, NOISE, S1, S2, BANK, MAP, CORE, S1+S2, S1+S2+BANK.
Fence (na): what hurts when silenced says 'this brain grew leaning on it', no more ; what does not hurt says 'not used in these rooms when silenced alone', no more ; 'needed' and 'not needed' only a twin born and reared without it can say."""
import sys, os, math; sys.path[:0] = ['fast9', '.', 'gates', 'body', 'night/live']; sys.argv = ['x', '-']; import torch, anyroom as Y; E = Y.E
DEAD = 'after.weight gain.weight back.weight ask.weight past.weight bind.weight beat.weight beat.bias gate2.weight gate2.bias'.split(); out, names = [], []
def put(d): return {k: v.detach().cpu().clone() for k, v in d.items()}
for b in (4286, 4283, 4284, 4285):
    th = E.load([f'out/snap/one5_yIL892ADGHKNPRJm_{b}_u300.pt']); base = {k: th[0, a:z].view(s).cpu() for k, (a, z, s) in E.OFF.items()}
    for c in ('whole', 'NOISE', 'S1', 'S2', 'BANK', 'MAP', 'CORE', 'S1+S2', 'S1+S2+BANK'):      # na, 11:27: cut one by one, two that stand in for each other are missed ; so the old two together, and all three memories
        d = put(base)
        if c == 'NOISE':
            for k in DEAD: d[k] = torch.randn_like(d[k]) * 3
        if 'S1' in c.split('+'): d['read.weight'] *= 0
        if 'S2' in c.split('+'): d['read2.weight'] *= 0
        if 'BANK' in c.split('+'): d['bank.read'] *= 0
        if c == 'MAP': d['hand.prior'] = torch.eye(4) * 30; d['hand.pace'] = torch.tensor([-30., 0.]).view_as(d['hand.pace'])
        if c == 'CORE': d['ctx.weight'][:, :176] = 0; d['act.0.weight'] *= 0
        out.append(d); names.append(f'{b} {c}')
torch.save(out, 'night/calm/cut/parts.pt'); n = sum(math.prod(s) for k, (a, z, s) in E.OFF.items()); dead = sum(math.prod(E.OFF[k][2]) for k in DEAD); zero = [k for k in E.OFF if k in ('bank.mind', 'bank.mear')]
print(len(out), 'links in the file', n, 'dead', dead, 'and the sixth ear', sum(math.prod(E.OFF[k][2]) for k in zero)); print(' | '.join(names))
